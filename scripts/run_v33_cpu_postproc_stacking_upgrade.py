"""v3.3 Local CPU Post-Processing, Chiral CIP Stacking, Calibration & Mondrian Conformal Upgrade.

No neural-network retraining required! Uses our trained 5-ensemble Dual-Stream D-MPNN
(`outputs/stage3_v3_19axis/dual_stream_v3_19axis_split_scaffold_m0..m4.pt`) to:
  1. Extract 192-dim fused graph+physchem latent embeddings & 5-ensemble epistemic variance.
  2. Compute 12 explicit CIP stereochemistry (R/S, E/Z) & 3D shape descriptors + chiral Morgan FP.
  3. Train zero-leakage Feature-Level Stacking (HistGradientBoosting + L2-Meta) on unseen Murcko scaffolds.
  4. Apply Temperature Scaling & Isotonic Regression probability calibration (reporting ECE & Brier).
  5. Compute Dual-Gate AD (Tanimoto >= 0.30 + Latent Mahalanobis Distance) & Tanimoto-Stratified
     Mondrian Conformal Prediction (verifying ~90% coverage inside strict OOD T < 0.30).

Outputs saved to `outputs/v33_cpu_upgrade/` and `publication_package/Supplementary_Tables/`:
  - TableS17a_Stacking_Chiral_Calibration_Benchmark.csv
  - TableS17b_Mondrian_Conformal_DualAD.csv
  - v33_cpu_upgrade_summary.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage3_modeling.chiral_3d_features import compute_chiral_cip_features, compute_chiral_morgan_fp
from src.stage3_modeling.featurizers import compute_global_physchem
from src.stage3_modeling.train_dual_stream_gnn import (
    CardiotoxGraphDataset,
    DualStreamCardiotoxNet,
    collate_mol_graphs,
)

OUT_DIR = REPO_ROOT / "outputs" / "v33_cpu_upgrade"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUPP_DIR = REPO_ROOT / "publication_package" / "Supplementary_Tables"
SUPP_DIR.mkdir(parents=True, exist_ok=True)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def fit_temperature_scaling(y_val: np.ndarray, p_val: np.ndarray) -> float:
    eps = 1e-6
    z = logit(np.clip(p_val, eps, 1.0 - eps))

    def _nll(temp: float) -> float:
        p = expit(z / temp)
        return float(log_loss(y_val, np.clip(p, eps, 1.0 - eps), labels=[0, 1]))

    res = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


@torch.no_grad()
def extract_gnn_embeddings_and_ensemble(
    smiles_list: List[str],
    ckpt_dir: Path,
    batch_size: int = 512,
) -> Dict[str, Any]:
    """Run eval forward pass on 5-ensemble D-MPNN to extract 192-d latent embeddings & predictions."""
    if "numpy._core" not in sys.modules:
        sys.modules["numpy._core"] = np.core
        sys.modules["numpy._core.multiarray"] = np.core.multiarray

    ckpt_paths = sorted(ckpt_dir.glob("dual_stream_v3_19axis_split_scaffold_m*.pt"))
    ck0 = torch.load(ckpt_paths[0], map_location="cpu")
    reg_cols = list(ck0["reg_cols"])
    cls_cols = list(ck0["cls_cols"])
    mean = np.asarray(ck0["scaler_mean"], dtype=np.float32)
    scale = np.asarray(ck0["scaler_scale"], dtype=np.float32)

    phys_raw = compute_global_physchem(smiles_list)
    phys_std = np.nan_to_num((phys_raw - mean) / np.where(scale == 0, 1.0, scale), nan=0.0, posinf=0.0, neginf=0.0)
    ds = CardiotoxGraphDataset(smiles_list, phys_std)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_mol_graphs)

    n = len(smiles_list)
    emb_sum = np.zeros((n, 192), dtype=np.float32)
    cls_probs_all = np.zeros((len(ckpt_paths), n, len(cls_cols)), dtype=np.float32)
    reg_preds_all = np.zeros((len(ckpt_paths), n, len(reg_cols)), dtype=np.float32)

    for mi, cp in enumerate(ckpt_paths):
        ck = torch.load(cp, map_location="cpu")
        model = DualStreamCardiotoxNet(
            reg_cols=ck["reg_cols"],
            cls_cols=ck["cls_cols"],
            layer_taxonomy=ck["layer_taxonomy"],
            physchem_dim=len(mean),
            graph_hidden=ck.get("graph_hidden", 256),
            depth=ck.get("depth", 3),
        )
        model.load_state_dict(ck["state_dict"])
        model.eval()

        captured = []
        hook = model.shared_trunk.register_forward_hook(lambda _m, _inp, out: captured.append(out.detach()))
        offset = 0
        for batch in loader:
            bs = int(batch["batch_size"])
            captured.clear()
            reg_out, cls_logits, _ = model(batch)
            emb_sum[offset : offset + bs] += captured[0].numpy()
            reg_preds_all[mi, offset : offset + bs] = reg_out.numpy()
            cls_probs_all[mi, offset : offset + bs] = torch.sigmoid(cls_logits).numpy()
            offset += bs
        hook.remove()
        print(f"  Extracted embeddings & preds from ensemble member {mi+1}/{len(ckpt_paths)}", flush=True)

    return {
        "reg_cols": reg_cols,
        "cls_cols": cls_cols,
        "emb_192": emb_sum / len(ckpt_paths),
        "cls_prob_mean": cls_probs_all.mean(axis=0),
        "cls_prob_std": cls_probs_all.std(axis=0),
        "reg_pred_mean": reg_preds_all.mean(axis=0),
        "reg_pred_std": reg_preds_all.std(axis=0),
    }


def main() -> None:
    t0 = time.time()
    print("=== [v3.3] Local CPU Post-Processing, Chiral CIP Stacking, Calibration & Mondrian Conformal ===", flush=True)
    sp = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_v3_19axis_splits.csv", low_memory=False)
    val_df = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v3_19axis" / "v3_val_preds_split_scaffold.csv")
    test_df = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v3_19axis" / "v3_test_preds_split_scaffold.csv")
    bench_df = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v3_19axis" / "v3_hybrid_19axis_benchmark.csv")

    smiles = sp["canonical_smiles"].astype(str).tolist()
    is_tr = (sp["split_scaffold"] == "train").values
    is_va = (sp["split_scaffold"] == "val").values
    is_te = (sp["split_scaffold"] == "test").values

    # 1. Extract 192-d GNN embeddings & 5-ensemble std
    gnn = extract_gnn_embeddings_and_ensemble(smiles, REPO_ROOT / "outputs" / "stage3_v3_19axis")
    emb_192 = gnn["emb_192"]
    cls_cols = gnn["cls_cols"]
    reg_cols = gnn["reg_cols"]

    # 2. Compute 12 explicit CIP stereochemistry features + 256-bit chiral Morgan FP
    print("  Computing 12 CIP chiral descriptors + 256-bit chiral Morgan fingerprints...", flush=True)
    chiral_12 = compute_chiral_cip_features(smiles)
    chiral_fp = compute_chiral_morgan_fp(smiles, n_bits=256)
    chiral_count = int((chiral_12[:, 0] > 0).sum())
    print(f"  Molecules with >=1 chiral center: {chiral_count} / {len(smiles)} ({100*chiral_count/len(smiles):.1f}%)", flush=True)

    # Compact 32-d PCA of 192-d embedding + 12 CIP + 32-d PCA of chiral FP -> fast, zero-overfit CPU stacking features
    pca_emb = PCA(n_components=32, random_state=42).fit(emb_192[is_tr])
    emb_32 = pca_emb.transform(emb_192).astype(np.float32)
    pca_fp = PCA(n_components=32, random_state=42).fit(chiral_fp[is_tr])
    fp_32 = pca_fp.transform(chiral_fp).astype(np.float32)
    X_stack_base = np.hstack([emb_32, chiral_12, fp_32])  # 76 dense features

    # 3. Mahalanobis Distance in 32-d latent embedding space (fit strictly on train!)
    mu_tr = emb_32[is_tr].mean(axis=0)
    cov_tr = np.cov(emb_32[is_tr], rowvar=False) + 1e-3 * np.eye(32)
    inv_cov = np.linalg.inv(cov_tr)
    diff = emb_32 - mu_tr
    mahal_dist = np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))
    mahal_p95_tr = float(np.percentile(mahal_dist[is_tr], 95))
    print(f"  Latent Mahalanobis Distance: train P95={mahal_p95_tr:.2f} | test median={np.median(mahal_dist[is_te]):.2f}", flush=True)

    # Map val/test XGBoost predictions onto sp indices
    val_map = val_df.set_index("inchikey14")
    test_map = test_df.set_index("inchikey14")
    w_map = dict(zip(bench_df["axis"], bench_df["w_gnn"]))

    # 4. Per-axis Feature-Level Stacking (HistGradientBoosting + Chiral CIP) + Temperature Scaling & Isotonic Calibration
    print("  Running 19-axis Feature-Level Stacking & Probability Calibration (Temperature Scaling / Isotonic)...", flush=True)
    stack_rows = []
    for ci, ccol in enumerate(cls_cols):
        ax = ccol.replace("_class", "")
        y_all = sp[ccol].values
        valid_tr = is_tr & np.isfinite(y_all)
        valid_va = is_va & np.isfinite(y_all)
        valid_te = is_te & np.isfinite(y_all)

        y_tr = y_all[valid_tr].astype(int)
        y_va = y_all[valid_va].astype(int)
        y_te = y_all[valid_te].astype(int)

        # Retrieve v3 Hybrid probabilities on val & test
        iks_va = sp.loc[valid_va, "inchikey14"].values
        iks_te = sp.loc[valid_te, "inchikey14"].values
        g_va = gnn["cls_prob_mean"][valid_va, ci]
        g_te = gnn["cls_prob_mean"][valid_te, ci]
        xcol = f"{ccol}_xgb"
        if xcol in val_map.columns and xcol in test_map.columns:
            x_va = np.array([float(val_map.loc[ik, xcol]) if ik in val_map.index else float(g) for ik, g in zip(iks_va, g_va)])
            x_te = np.array([float(test_map.loc[ik, xcol]) if ik in test_map.index else float(g) for ik, g in zip(iks_te, g_te)])
        else:
            x_va, x_te = g_va, g_te

        w_g = float(w_map.get(ax, 0.5))
        hyb_va = w_g * g_va + (1.0 - w_g) * x_va
        hyb_te = w_g * g_te + (1.0 - w_g) * x_te
        hyb_auc = float(roc_auc_score(y_te, hyb_te))

        # Train HistGradientBoostingClassifier on [32-d GNN emb + 12 CIP chiral + 32-d chiral FP] on train ONLY
        hgb = HistGradientBoostingClassifier(
            max_iter=120, max_depth=5, learning_rate=0.06, min_samples_leaf=20,
            l2_regularization=1.0, random_state=42,
        )
        hgb.fit(X_stack_base[valid_tr], y_tr)
        hgb_va = hgb.predict_proba(X_stack_base[valid_va])[:, 1]
        hgb_te = hgb.predict_proba(X_stack_base[valid_te])[:, 1]

        # Meta-stacker (L2-Logistic) fit strictly on validation set combining [logit(GNN), logit(XGB), logit(HGB-Chiral), ens_std]
        eps = 1e-5
        Z_va = np.column_stack([
            logit(np.clip(g_va, eps, 1 - eps)),
            logit(np.clip(x_va, eps, 1 - eps)),
            logit(np.clip(hgb_va, eps, 1 - eps)),
            gnn["cls_prob_std"][valid_va, ci],
        ])
        Z_te = np.column_stack([
            logit(np.clip(g_te, eps, 1 - eps)),
            logit(np.clip(x_te, eps, 1 - eps)),
            logit(np.clip(hgb_te, eps, 1 - eps)),
            gnn["cls_prob_std"][valid_te, ci],
        ])
        meta = LogisticRegression(C=0.5, max_iter=500)
        meta.fit(Z_va, y_va)
        stk_va = meta.predict_proba(Z_va)[:, 1]
        stk_te = meta.predict_proba(Z_te)[:, 1]
        stk_auc = float(roc_auc_score(y_te, stk_te))

        # Probability Calibration on Hybrid probabilities: Temperature Scaling & Isotonic Regression
        ece_raw = expected_calibration_error(y_te, hyb_te)
        brier_raw = float(brier_score_loss(y_te, hyb_te))

        t_opt = fit_temperature_scaling(y_va, hyb_va)
        p_temp_te = expit(logit(np.clip(hyb_te, eps, 1 - eps)) / t_opt)
        ece_temp = expected_calibration_error(y_te, p_temp_te)
        brier_temp = float(brier_score_loss(y_te, p_temp_te))

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(hyb_va, y_va)
        p_iso_te = iso.transform(hyb_te)
        ece_iso = expected_calibration_error(y_te, p_iso_te)
        brier_iso = float(brier_score_loss(y_te, p_iso_te))

        stack_rows.append({
            "axis": ax,
            "test_n": int(len(y_te)),
            "hybrid_v3_auroc": round(hyb_auc, 4),
            "chiral_hgb_only_auroc": round(float(roc_auc_score(y_te, hgb_te)), 4),
            "meta_stack_auroc": round(stk_auc, 4),
            "delta_stack_vs_hybrid": round(stk_auc - hyb_auc, 4),
            "opt_temperature": round(t_opt, 3),
            "ece_raw_hybrid": round(ece_raw, 4),
            "ece_temp_scaled": round(ece_temp, 4),
            "ece_isotonic": round(ece_iso, 4),
            "brier_raw_hybrid": round(brier_raw, 4),
            "brier_temp_scaled": round(brier_temp, 4),
            "brier_isotonic": round(brier_iso, 4),
        })

    stack_df = pd.DataFrame(stack_rows)
    stack_df.to_csv(OUT_DIR / "TableS17a_Stacking_Chiral_Calibration_Benchmark.csv", index=False)
    stack_df.to_csv(SUPP_DIR / "TableS17a_Stacking_Chiral_Calibration_Benchmark.csv", index=False)
    print(
        f"  19-Axis Mean AUROC: Hybrid v3={stack_df['hybrid_v3_auroc'].mean():.4f} -> Meta-Stack={stack_df['meta_stack_auroc'].mean():.4f} "
        f"| Mean ECE: Raw={stack_df['ece_raw_hybrid'].mean():.4f} -> Temp={stack_df['ece_temp_scaled'].mean():.4f} / Iso={stack_df['ece_isotonic'].mean():.4f} "
        f"| Mean Brier: Raw={stack_df['brier_raw_hybrid'].mean():.4f} -> Temp={stack_df['brier_temp_scaled'].mean():.4f}",
        flush=True,
    )

    # 5. Mondrian Conformal Prediction (stratified by Tanimoto AD bins: <0.30, 0.30-0.50, >=0.50) + Dual-Gate AD
    print("  Computing Tanimoto-Stratified Mondrian Conformal Prediction & Dual-Gate AD...", flush=True)
    # Precompute 2048-bit Morgan FPs for all molecules once
    all_fps = [
        AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048) if Chem.MolFromSmiles(s) else None
        for s in smiles
    ]
    tr_fps_all = [all_fps[i] for i in np.where(is_tr)[0] if all_fps[i] is not None]

    # Compute max Tanimoto to training set for val & test molecules
    max_tan = np.zeros(len(smiles), dtype=np.float32)
    for idx in np.where(is_va | is_te)[0]:
        fp = all_fps[idx]
        if fp is not None:
            max_tan[idx] = float(max(DataStructs.BulkTanimotoSimilarity(fp, tr_fps_all)))

    # Pool active-only regression residuals across all 18 quantitative axes on val & test
    va_res_list, te_res_list = [], []
    for ri, rcol in enumerate(reg_cols):
        y_r = sp[rcol].values
        pred_r = gnn["reg_pred_mean"][:, ri]
        std_r = np.maximum(gnn["reg_pred_std"][:, ri], 0.05)

        m_va = is_va & np.isfinite(y_r)
        m_te = is_te & np.isfinite(y_r)
        for idx in np.where(m_va)[0]:
            va_res_list.append((abs(float(y_r[idx] - pred_r[idx])), float(max_tan[idx]), float(mahal_dist[idx]), float(std_r[idx])))
        for idx in np.where(m_te)[0]:
            te_res_list.append((abs(float(y_r[idx] - pred_r[idx])), float(max_tan[idx]), float(mahal_dist[idx]), float(std_r[idx])))

    va_arr = np.array(va_res_list, dtype=float)
    te_arr = np.array(te_res_list, dtype=float)

    # Global 90% split conformal quantile
    alpha = 0.10
    q_global = float(np.quantile(va_arr[:, 0], 1.0 - alpha))

    mondrian_rows = []
    strata = [
        ("<0.30 (Strict OOD)", lambda t: t < 0.30),
        ("0.30-0.50 (Moderate AD)", lambda t: (t >= 0.30) & (t < 0.50)),
        (">=0.50 (Close In-Domain)", lambda t: t >= 0.50),
    ]
    for lbl, fn in strata:
        mv = fn(va_arr[:, 1])
        mt = fn(te_arr[:, 1])
        q_mond = float(np.quantile(va_arr[mv, 0], 1.0 - alpha)) if mv.sum() >= 10 else q_global
        cov_global = float((te_arr[mt, 0] <= q_global).mean()) if mt.sum() else np.nan
        cov_mond = float((te_arr[mt, 0] <= q_mond).mean()) if mt.sum() else np.nan
        # Dual-Gate AD: Tanimoto >= 0.30 AND Mahalanobis <= train P95
        dual_in = (te_arr[mt, 1] >= 0.30) & (te_arr[mt, 2] <= mahal_p95_tr)
        mondrian_rows.append({
            "tanimoto_stratum": lbl,
            "n_val_active_pairs": int(mv.sum()),
            "n_test_active_pairs": int(mt.sum()),
            "global_q90_log10": round(q_global, 3),
            "mondrian_q90_log10": round(q_mond, 3),
            "global_conformal_coverage": round(cov_global, 4),
            "mondrian_conformal_coverage": round(cov_mond, 4),
            "mean_test_abs_err": round(float(te_arr[mt, 0].mean()), 3),
            "mean_ens_std": round(float(te_arr[mt, 3].mean()), 3),
            "dual_ad_pass_pct": round(100.0 * float(dual_in.mean()), 1) if mt.sum() else 0.0,
        })
        print(
            f"    {lbl:26s}: n_te={mt.sum():4d} | Global q90={q_global:.3f} (cov={cov_global:.3f}) -> "
            f"Mondrian q90={q_mond:.3f} (cov={cov_mond:.3f}) | MAE={te_arr[mt,0].mean():.3f}",
            flush=True,
        )

    mond_df = pd.DataFrame(mondrian_rows)
    mond_df.to_csv(OUT_DIR / "TableS17b_Mondrian_Conformal_DualAD.csv", index=False)
    mond_df.to_csv(SUPP_DIR / "TableS17b_Mondrian_Conformal_DualAD.csv", index=False)

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_chiral_molecules": chiral_count,
        "mean_hybrid_v3_auroc": round(float(stack_df["hybrid_v3_auroc"].mean()), 4),
        "mean_meta_stack_auroc": round(float(stack_df["meta_stack_auroc"].mean()), 4),
        "mean_ece_raw": round(float(stack_df["ece_raw_hybrid"].mean()), 4),
        "mean_ece_temp_scaled": round(float(stack_df["ece_temp_scaled"].mean()), 4),
        "mean_ece_isotonic": round(float(stack_df["ece_isotonic"].mean()), 4),
        "mean_brier_raw": round(float(stack_df["brier_raw_hybrid"].mean()), 4),
        "mean_brier_temp_scaled": round(float(stack_df["brier_temp_scaled"].mean()), 4),
        "mahalanobis_train_p95": round(mahal_p95_tr, 3),
        "mondrian_strata": mondrian_rows,
    }
    (OUT_DIR / "v33_cpu_upgrade_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (SUPP_DIR / "TableS17_CPU_PostProc_Stacking_Summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== v3.3 CPU Post-Processing & Stacking Upgrade COMPLETE in {time.time()-t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
