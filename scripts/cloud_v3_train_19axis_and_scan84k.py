"""CardioExposome v3 (Cloud RTX 4090): 4-Layer, 19-Axis Pharmacologically Directional
5-Ensemble Dual-Stream D-MPNN v3 + 19-Axis XGBoost + Active Regression + Full 84,511-Edge GPU Dark-Matter Scan.

Designed for 1-command execution on RTX 4090 (~20-30 min total):
1. Trains 5-Ensemble Dual-Stream D-MPNN v3 (4 decoupled layer branches, 19 cls + 18 reg, pure Two-Stage Hurdle
   loss `cens_weight=0.0`, CUDA AMP, early stopping) on `split_scaffold` and `split_drug_bridge_to_env_ood`.
2. Trains 19-Axis XGBoost (Morgan 2048-bit + 24 Global Physchem) + validation-only L2 Hybrid Blend
   + 500-bootstrap paired significance test + 18-Axis Active-Only Regression Ensemble + Split Conformal 90% CI.
3. Scans ALL 84,511 Parent->TP transformation edges (94,891 unique molecules) on RTX 4090 GPU across all 18
   quantitative axes, replacing old conflated `neurohumoral`/`ppar_lxr_fxr` with clean directional axes
   (`hipsc_cm_functional`, `thrombosis_coagulation`, `vegfr_angiogenesis`, `htr2b_valvulopathy`, `pparg_agonist`,
   `thyroid_endocrine_cardiac`, `sympathomimetic_agonist`).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, Descriptors
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, mean_squared_error, r2_score, roc_auc_score
from torch.utils.data import DataLoader
import xgboost as xgb

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage3_modeling.featurizers import LeakageFreePhyschemScaler, compute_global_physchem
from src.stage3_modeling.train_dual_stream_gnn import (
    CardiotoxGraphDataset,
    DualStreamCardiotoxNet,
    _masked_bce_loss,
    _move_batch,
    _set_seed,
    collate_mol_graphs,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("cardioexposome_v3")

PROTON_MASS = 1.007276466812

V3_LAYER_TAXONOMY = {
    "electrophysiology_calcium": ["herg", "nav15", "cav12", "ca_signaling"],
    "cardiomyocyte_function_stress": ["hipsc_cm_functional", "mito_mmp", "oxidative_stress", "er_stress_apoptosis"],
    "vascular_thrombosis_endocrine": [
        "vascular_endothelial",
        "thrombosis_coagulation",
        "vegfr_angiogenesis",
        "htr2b_valvulopathy",
        "inflammation_fibrosis",
        "ahr",
        "pparg_agonist",
        "thyroid_endocrine_cardiac",
        "sympathomimetic_agonist",
    ],
    "in_vivo_clinical": ["zebrafish_cardio", "dictrank"],
}


def compute_morgan_2048(smiles_list: List[str]) -> np.ndarray:
    arr = np.zeros((len(smiles_list), 2048), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        DataStructs.ConvertToNumpyArray(fp, arr[i])
    return arr


def _masked_huber_active_only(preds: torch.Tensor, targets: torch.Tensor, delta: float = 0.5) -> torch.Tensor:
    mask = ~torch.isnan(targets)
    if mask.sum() == 0:
        return preds.sum() * 0.0
    safe_t = torch.where(mask, targets, preds.detach())
    loss = F.huber_loss(preds, safe_t, reduction="none", delta=delta) * mask.float()
    # Balanced across tasks so small-n axes (Cav1.2, hipsc_cm) get clean gradients
    per_task_cnt = mask.float().sum(dim=0).clamp(min=1.0)
    active_tasks = (mask.float().sum(dim=0) > 0).float()
    per_task_loss = (loss.sum(dim=0) / per_task_cnt) * active_tasks
    return per_task_loss.sum() / active_tasks.sum().clamp(min=1.0)


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    r_list, c_list = [], []
    for batch in loader:
        batch = _move_batch(batch, device)
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            r_out, c_logits, _ = model(batch)
        r_list.append(r_out.float().cpu().numpy())
        c_list.append(torch.sigmoid(c_logits.float()).cpu().numpy())
    return np.concatenate(r_list, axis=0), np.concatenate(c_list, axis=0)


def train_dmpnn_v3_ensemble(
    df: pd.DataFrame,
    split_col: str,
    reg_cols: List[str],
    cls_cols: List[str],
    out_dir: Path,
    n_ensemble: int = 5,
    epochs: int = 38,
    batch_size: int = 128,
    save_ckpts: bool = True,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("=== Training %d-Ensemble Dual-Stream D-MPNN v3 (19 Axes) on %s [%s] ===", n_ensemble, split_col, device)

    if split_col == "split_drug_bridge_to_env_ood":
        tr_m = ((df["split_drug_to_env_ood"] == "train") | (df["domain"] == "dual")).values
        va_m = (df["split_drug_to_env_ood"] == "val").values
        te_m = (df["split_drug_to_env_ood"] == "test").values
    else:
        tr_m = (df[split_col] == "train").values
        va_m = (df[split_col] == "val").values
        te_m = (df[split_col] == "test").values

    tr_df = df[tr_m].reset_index(drop=True)
    va_df = df[va_m].reset_index(drop=True)
    te_df = df[te_m].reset_index(drop=True)
    logger.info("Split sizes: train=%d, val=%d, test=%d", len(tr_df), len(va_df), len(te_df))

    scaler = LeakageFreePhyschemScaler()
    x_tr = scaler.fit_transform(compute_global_physchem(tr_df["canonical_smiles"].tolist()))
    x_va = scaler.transform(compute_global_physchem(va_df["canonical_smiles"].tolist()))
    x_te = scaler.transform(compute_global_physchem(te_df["canonical_smiles"].tolist()))

    yr_tr = tr_df[reg_cols].values.astype(np.float32)
    yc_tr = tr_df[cls_cols].values.astype(np.float32)
    yr_va = va_df[reg_cols].values.astype(np.float32)
    yc_va = va_df[cls_cols].values.astype(np.float32)

    # Positive class weights per axis (capped at 12.0 for stability)
    pos_w = []
    for j in range(len(cls_cols)):
        col = yc_tr[:, j]
        v = col[np.isfinite(col)]
        n_pos = max(float((v == 1).sum()), 1.0)
        n_neg = max(float((v == 0).sum()), 1.0)
        pos_w.append(min(max(n_neg / n_pos, 1.0), 12.0))
    pos_w_t = torch.tensor(pos_w, dtype=torch.float32, device=device)

    ds_tr = CardiotoxGraphDataset(tr_df["canonical_smiles"].tolist(), x_tr, yr_tr, yc_tr)
    ds_va = CardiotoxGraphDataset(va_df["canonical_smiles"].tolist(), x_va, yr_va, yc_va)
    ds_te = CardiotoxGraphDataset(te_df["canonical_smiles"].tolist(), x_te, None, None)

    ld_va = DataLoader(ds_va, batch_size=256, shuffle=False, collate_fn=collate_mol_graphs, num_workers=2)
    ld_te = DataLoader(ds_te, batch_size=256, shuffle=False, collate_fn=collate_mol_graphs, num_workers=2)

    va_regs, va_clss, te_regs, te_clss = [], [], [], []
    ckpt_paths = []
    for m_idx in range(n_ensemble):
        _set_seed(42 + m_idx * 17)
        ld_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, collate_fn=collate_mol_graphs, num_workers=2)
        model = DualStreamCardiotoxNet(
            reg_cols=reg_cols,
            cls_cols=cls_cols,
            layer_taxonomy=V3_LAYER_TAXONOMY,
            physchem_dim=x_tr.shape[1],
            graph_hidden=256,
            depth=3,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        amp_scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

        best_score = -1.0
        best_state = None
        no_imp = 0
        for ep in range(1, epochs + 1):
            model.train()
            for batch in ld_tr:
                batch = _move_batch(batch, device)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    r_out, c_logits, _ = model(batch)
                    loss_c = _masked_bce_loss(c_logits, batch["y_cls"], pos_w_t)
                    loss_r = _masked_huber_active_only(r_out, batch["y_reg"], delta=0.5)
                    loss = loss_c + 0.60 * loss_r
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                amp_scaler.step(opt)
                amp_scaler.update()
            sched.step()

            if ep >= 8:
                _, c_va_p = predict_loader(model, ld_va, device)
                aucs = []
                for j in range(len(cls_cols)):
                    msk = np.isfinite(yc_va[:, j])
                    if msk.sum() >= 10 and len(np.unique(yc_va[msk, j])) == 2:
                        aucs.append(roc_auc_score(yc_va[msk, j], c_va_p[msk, j]))
                mean_auc = float(np.mean(aucs)) if aucs else 0.5
                if mean_auc > best_score:
                    best_score = mean_auc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                if no_imp >= 10:
                    break

        logger.info("  Member %d/%d best val mean AUROC = %.4f (stopped ep %d)", m_idx + 1, n_ensemble, best_score, ep)
        model.load_state_dict(best_state)
        vr, vc = predict_loader(model, ld_va, device)
        tr_p, tc_p = predict_loader(model, ld_te, device)
        va_regs.append(vr); va_clss.append(vc)
        te_regs.append(tr_p); te_clss.append(tc_p)

        if save_ckpts:
            cp = out_dir / f"dual_stream_v3_19axis_{split_col}_m{m_idx}.pt"
            torch.save({
                "state_dict": best_state,
                "reg_cols": reg_cols,
                "cls_cols": cls_cols,
                "layer_taxonomy": V3_LAYER_TAXONOMY,
                "graph_hidden": 256,
                "depth": 3,
                # Plain Python lists -> 100% compatible across NumPy 1.x & 2.x!
                "scaler_mean": [float(v) for v in scaler.scaler.mean_],
                "scaler_scale": [float(v) for v in scaler.scaler.scale_],
            }, cp)
            ckpt_paths.append(cp)

    return {
        "va_reg": np.mean(va_regs, axis=0),
        "va_cls": np.mean(va_clss, axis=0),
        "te_reg": np.mean(te_regs, axis=0),
        "te_reg_std": np.std(te_regs, axis=0),
        "te_cls": np.mean(te_clss, axis=0),
        "x_tr": x_tr, "x_va": x_va, "x_te": x_te,
        "tr_df": tr_df, "va_df": va_df, "te_df": te_df,
        "ckpt_paths": ckpt_paths,
    }


def run_xgb_and_hybrid_benchmark(
    res: Dict, reg_cols: List[str], cls_cols: List[str], out_dir: Path
) -> pd.DataFrame:
    logger.info("=== Training 19-Axis XGBoost + Validation-Optimized Hybrid Blend + Active-Only Regression ===")
    tr_df, va_df, te_df = res["tr_df"], res["va_df"], res["te_df"]
    fp_tr = np.hstack([compute_morgan_2048(tr_df["canonical_smiles"].tolist()), res["x_tr"]])
    fp_va = np.hstack([compute_morgan_2048(va_df["canonical_smiles"].tolist()), res["x_va"]])
    fp_te = np.hstack([compute_morgan_2048(te_df["canonical_smiles"].tolist()), res["x_te"]])

    va_xgb = np.zeros((len(va_df), len(cls_cols)), dtype=np.float32)
    te_xgb = np.zeros((len(te_df), len(cls_cols)), dtype=np.float32)

    rng = np.random.default_rng(42)
    cls_rows = []
    for j, cc in enumerate(cls_cols):
        ax = cc.replace("_class", "")
        ytr = tr_df[cc].values; mtr = np.isfinite(ytr)
        yva = va_df[cc].values; mva = np.isfinite(yva)
        yte = te_df[cc].values; mte = np.isfinite(yte)

        n_pos = max(int((ytr[mtr] == 1).sum()), 1)
        n_neg = max(int((ytr[mtr] == 0).sum()), 1)
        clf = xgb.XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.04, subsample=0.8, colsample_bytree=0.7,
            scale_pos_weight=min(n_neg / n_pos, 12.0), tree_method="hist", eval_metric="logloss",
            random_state=42, n_jobs=-1,
        )
        clf.fit(fp_tr[mtr], ytr[mtr].astype(int))
        va_xgb[:, j] = clf.predict_proba(fp_va)[:, 1]
        te_xgb[:, j] = clf.predict_proba(fp_te)[:, 1]

        # Validation-only blend weight w in [0, 1] for D-MPNN v3 vs XGBoost
        best_w, best_v = 0.5, -1.0
        if mva.sum() >= 10 and len(np.unique(yva[mva])) == 2:
            for w in np.linspace(0.0, 1.0, 21):
                pv = w * res["va_cls"][mva, j] + (1.0 - w) * va_xgb[mva, j]
                a = roc_auc_score(yva[mva].astype(int), pv) - 0.005 * (w - 0.5) ** 2
                if a > best_v:
                    best_v = a; best_w = float(w)

        p_gnn = res["te_cls"][mte, j]
        p_xg = te_xgb[mte, j]
        p_hyb = best_w * p_gnn + (1.0 - best_w) * p_xg
        yt = yte[mte].astype(int)

        auc_g = float(roc_auc_score(yt, p_gnn))
        auc_x = float(roc_auc_score(yt, p_xg))
        auc_h = float(roc_auc_score(yt, p_hyb))
        ap_h = float(average_precision_score(yt, p_hyb))
        prev = float(yt.mean())

        # 500-bootstrap paired test Hybrid vs XGBoost
        diffs = []
        nt = len(yt)
        for _ in range(500):
            bi = rng.integers(0, nt, size=nt)
            if len(np.unique(yt[bi])) < 2:
                continue
            diffs.append(roc_auc_score(yt[bi], p_hyb[bi]) - roc_auc_score(yt[bi], p_xg[bi]))
        p_gt_xgb = float(np.mean(np.array(diffs) <= 0.0)) if diffs else 0.5

        cls_rows.append({
            "axis": ax, "test_n": int(nt), "test_pos": int(yt.sum()), "prevalence": round(prev, 4),
            "DMPNN_v3_AUROC": round(auc_g, 4), "XGBoost_AUROC": round(auc_x, 4),
            "Hybrid_v3_AUROC": round(auc_h, 4), "Hybrid_v3_PRAUC": round(ap_h, 4),
            "PRAUC_fold_enrichment": round(ap_h / max(prev, 1e-4), 2),
            "w_gnn": round(best_w, 2), "boot_p_Hybrid_gt_XGB": round(p_gt_xgb, 4),
        })

    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(out_dir / "v3_hybrid_19axis_benchmark.csv", index=False)
    logger.info("19-Axis Mean Unseen-Scaffold AUROC | D-MPNN v3=%.4f | XGBoost=%.4f | Hybrid v3=%.4f",
                cls_df["DMPNN_v3_AUROC"].mean(), cls_df["XGBoost_AUROC"].mean(), cls_df["Hybrid_v3_AUROC"].mean())
    print(cls_df.to_string(index=False), flush=True)

    # 18-Axis Active-Only Regression Ensemble + Split Conformal 90% Calibration!
    reg_rows = []
    for j, rc in enumerate(reg_cols):
        ax = rc.replace("_pac50", "").replace("_pic50", "")
        ytr = tr_df[rc].values; mtr = np.isfinite(ytr)
        yva = va_df[rc].values; mva = np.isfinite(yva)
        yte = te_df[rc].values; mte = np.isfinite(yte)
        if mtr.sum() < 15 or mte.sum() < 5:
            continue
        et = ExtraTreesRegressor(n_estimators=250, max_features="sqrt", random_state=42, n_jobs=-1).fit(fp_tr[mtr], ytr[mtr])
        rf = RandomForestRegressor(n_estimators=250, max_features="sqrt", random_state=42, n_jobs=-1).fit(fp_tr[mtr], ytr[mtr])
        rd = Ridge(alpha=50.0).fit(fp_tr[mtr], ytr[mtr])

        p_va_tree = 0.45 * et.predict(fp_va[mva]) + 0.40 * rf.predict(fp_va[mva]) + 0.15 * rd.predict(fp_va[mva]) if mva.sum() > 0 else np.array([])
        p_te_tree = 0.45 * et.predict(fp_te[mte]) + 0.40 * rf.predict(fp_te[mte]) + 0.15 * rd.predict(fp_te[mte])
        p_va_gnn = res["va_reg"][mva, j]
        p_te_gnn = res["te_reg"][mte, j]

        best_wg, best_rmse_va = 0.5, 99.0
        if mva.sum() >= 5:
            for wg in np.linspace(0.0, 1.0, 11):
                pv = wg * p_va_gnn + (1.0 - wg) * p_va_tree
                rm = float(np.sqrt(mean_squared_error(yva[mva], pv)))
                if rm < best_rmse_va:
                    best_rmse_va = rm; best_wg = float(wg)

        p_va_b = best_wg * p_va_gnn + (1.0 - best_wg) * p_va_tree if mva.sum() > 0 else p_va_gnn
        p_te_b = best_wg * p_te_gnn + (1.0 - best_wg) * p_te_tree

        rmse_g = float(np.sqrt(mean_squared_error(yte[mte], p_te_gnn)))
        rmse_b = float(np.sqrt(mean_squared_error(yte[mte], p_te_b)))
        r2_b = float(r2_score(yte[mte], p_te_b))
        pr_b = float(pearsonr(yte[mte], p_te_b)[0]) if len(yte[mte]) >= 3 else 0.0
        sr_b = float(spearmanr(yte[mte], p_te_b)[0]) if len(yte[mte]) >= 3 else 0.0

        # Split Conformal 90% empirical coverage on unseen scaffolds
        cov90, q90 = np.nan, np.nan
        if mva.sum() >= 8:
            cal_res = np.abs(yva[mva] - p_va_b)
            q90 = float(np.quantile(cal_res, min(1.0, np.ceil((len(cal_res) + 1) * 0.90) / len(cal_res))))
            cov90 = float(np.mean(np.abs(yte[mte] - p_te_b) <= q90))

        reg_rows.append({
            "axis": ax, "test_n": int(mte.sum()), "gnn_v3_rmse": round(rmse_g, 4),
            "blend_rmse": round(rmse_b, 4), "blend_r2": round(r2_b, 4),
            "blend_r": round(pr_b, 4), "blend_rho": round(sr_b, 4),
            "conformal_q90": round(q90, 4) if np.isfinite(q90) else None,
            "conformal_emp_cov90": round(cov90, 4) if np.isfinite(cov90) else None,
        })

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(out_dir / "v3_active_regression_18axis_benchmark.csv", index=False)
    logger.info("18-Axis Active Regression | Mean RMSE=%.4f | Positive R2=%d/%d | Mean Cov90=%.3f",
                reg_df["blend_rmse"].mean(), int((reg_df["blend_r2"] > 0).sum()), len(reg_df),
                float(reg_df["conformal_emp_cov90"].dropna().mean()))
    print(reg_df.to_string(index=False), flush=True)

    # Save test & val prediction tables for figure generation
    te_out = pd.DataFrame({"inchikey14": te_df["inchikey14"]})
    va_out = pd.DataFrame({"inchikey14": va_df["inchikey14"]})
    for j, cc in enumerate(cls_cols):
        te_out[f"{cc}_gnn"] = res["te_cls"][:, j]
        te_out[f"{cc}_xgb"] = te_xgb[:, j]
        va_out[f"{cc}_gnn"] = res["va_cls"][:, j]
        va_out[f"{cc}_xgb"] = va_xgb[:, j]
    for j, rc in enumerate(reg_cols):
        te_out[f"{rc}_pred"] = res["te_reg"][:, j]
        va_out[f"{rc}_pred"] = res["va_reg"][:, j]
    te_out.to_csv(out_dir / "v3_test_preds_split_scaffold.csv", index=False)
    va_out.to_csv(out_dir / "v3_val_preds_split_scaffold.csv", index=False)
    return cls_df


@torch.no_grad()
def gpu_scan_84k_darkmatter_v3(
    ckpt_paths: List[Path], edges_path: Path, train_df: pd.DataFrame, out_dir: Path
) -> None:
    logger.info("=== Running Full 84,511-Edge RTX 4090 GPU Dark-Matter Scan (CardioExposome v3.1 + Tanimoto AD) ===")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    edges = pd.read_csv(edges_path, low_memory=False)
    uniq_smiles = pd.unique(pd.concat([edges["parent_smiles"], edges["tp_smiles"]], ignore_index=True).dropna()).tolist()
    smi_to_idx = {s: i for i, s in enumerate(uniq_smiles)}
    logger.info("Unique molecules across %d edges: %d", len(edges), len(uniq_smiles))

    first_ck = torch.load(ckpt_paths[0], map_location="cpu")
    reg_cols = first_ck["reg_cols"]
    cls_cols = first_ck["cls_cols"]
    mean = np.asarray(first_ck["scaler_mean"], dtype=np.float32)
    scale = np.asarray(first_ck["scaler_scale"], dtype=np.float32)

    raw_phys = compute_global_physchem(uniq_smiles)
    x_phys = np.clip((raw_phys - mean) / np.where(scale == 0, 1.0, scale), -10.0, 10.0)
    ds = CardiotoxGraphDataset(uniq_smiles, x_phys, None, None)
    loader = DataLoader(ds, batch_size=512, shuffle=False, collate_fn=collate_mol_graphs, num_workers=4)

    all_reg, all_cls = [], []
    for cp in ckpt_paths:
        ck = torch.load(cp, map_location="cpu")
        model = DualStreamCardiotoxNet(
            reg_cols=ck["reg_cols"], cls_cols=ck["cls_cols"], layer_taxonomy=ck["layer_taxonomy"],
            physchem_dim=x_phys.shape[1], graph_hidden=ck.get("graph_hidden", 256), depth=ck.get("depth", 3),
        ).to(device)
        model.load_state_dict(ck["state_dict"])
        rm, cm = predict_loader(model, loader, device)
        all_reg.append(rm); all_cls.append(cm)

    reg_mean = np.mean(all_reg, axis=0)
    reg_std = np.std(all_reg, axis=0)
    cls_mean = np.mean(all_cls, axis=0)

    # Exact Two-Stage Hurdle pAC50 matrix across all 18 quantitative axes!
    cls_map = {c: i for i, c in enumerate(cls_cols)}
    hurdle = np.zeros_like(reg_mean)
    for j, rc in enumerate(reg_cols):
        cc = rc.replace("_pac50", "_class").replace("_pic50", "_class")
        if cc in cls_map:
            p = cls_mean[:, cls_map[cc]]
            hurdle[:, j] = p * np.maximum(reg_mean[:, j], 3.5) + (1.0 - p) * 3.5
        else:
            hurdle[:, j] = np.maximum(reg_mean[:, j], 3.5)
    pod_pac50 = np.sort(hurdle, axis=1)[:, -2]

    p_idx = edges["parent_smiles"].map(smi_to_idx).values
    t_idx = edges["tp_smiles"].map(smi_to_idx).values
    delta_mat = hurdle[t_idx] - hurdle[p_idx]
    best_j = np.argmax(delta_mat, axis=1)
    max_delta = delta_mat[np.arange(len(edges)), best_j]
    tp_top = hurdle[t_idx, best_j]
    par_top = hurdle[p_idx, best_j]

    edges["parent_pod_pac50"] = np.round(pod_pac50[p_idx], 4)
    edges["tp_pod_pac50"] = np.round(pod_pac50[t_idx], 4)
    edges["delta_pod_pac50"] = np.round(pod_pac50[t_idx] - pod_pac50[p_idx], 4)
    edges["top_amplified_axis"] = [reg_cols[j].replace("_pac50", "").replace("_pic50", "") for j in best_j]
    edges["parent_top_axis_pac50"] = np.round(par_top, 4)
    edges["tp_top_axis_pac50"] = np.round(tp_top, 4)
    edges["max_delta_pac50"] = np.round(max_delta, 4)
    edges["tp_top_axis_epistemic_std"] = np.round(reg_std[t_idx, best_j], 4)
    edges["is_inactive_to_active_switch"] = (par_top < 4.5) & (tp_top >= 4.5)
    edges["is_amplified"] = (max_delta >= 0.8) & (tp_top >= 4.5)

    # Vectorized Morgan-FP Tanimoto Applicability Domain Guardrail vs. Training-Set Actives per Axis!
    amp = edges[edges["is_amplified"]].copy()
    amp_smis = amp["tp_smiles"].astype(str).tolist()
    fp_amp = compute_morgan_2048(amp_smis)
    fp_amp_bits = fp_amp.sum(axis=1)
    max_tan = np.zeros(len(amp), dtype=np.float32)
    amp_axes = amp["top_amplified_axis"].astype(str).values
    for ax_nm in np.unique(amp_axes):
        cc = f"{ax_nm}_class"
        if cc not in train_df.columns:
            continue
        act_smis = train_df.loc[train_df[cc] == 1, "canonical_smiles"].dropna().astype(str).tolist()
        if not act_smis:
            continue
        fp_act = compute_morgan_2048(act_smis)
        act_bits = fp_act.sum(axis=1)
        idx_ax = np.where(amp_axes == ax_nm)[0]
        # Batched Tanimoto via dot product: intersection / (a + b - intersection)
        inter = fp_amp[idx_ax] @ fp_act.T
        union = fp_amp_bits[idx_ax, None] + act_bits[None, :] - inter
        tan = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)
        max_tan[idx_ax] = tan.max(axis=1)
    amp["tp_max_tanimoto_to_axis_actives"] = np.round(max_tan, 4)
    amp["in_tanimoto_ad"] = amp["tp_max_tanimoto_to_axis_actives"] >= 0.25
    logger.info("AD Guardrail (>=0.25 Tanimoto to axis actives): %d / %d amplified edges in AD.", int(amp["in_tanimoto_ad"].sum()), len(amp))

    amp_t1 = amp[amp["ms_external_hrms_flag"] == True].sort_values("max_delta_pac50", ascending=False).reset_index(drop=True)
    amp_t2 = amp[amp["ms_external_hrms_flag"] != True].sort_values("max_delta_pac50", ascending=False).reset_index(drop=True)

    amp.to_csv(out_dir / "v3_full84k_all_amplified_edges.csv", index=False)
    amp_t1.to_csv(out_dir / "v3_full84k_tier1_suspect_amplified.csv", index=False)

    # Top-100 non-pharma Tier-2 HRMS suspect targets with exact [M+H]+ m/z
    t2_env = amp_t2[amp_t2.get("is_pharma_ppcp", False) != True].copy()
    t2_env["priority_score"] = t2_env["max_delta_pac50"] * np.log10(t2_env["seem3_u95_mgkgday"].fillna(1e-9).clip(lower=1e-9) * 1e9 + 1.0)
    t2_top = t2_env.sort_values("priority_score", ascending=False).drop_duplicates("tp_inchikey14").head(100).copy()
    mzs = []
    for smi in t2_top["tp_smiles"]:
        m = Chem.MolFromSmiles(str(smi))
        mzs.append(round(float(Descriptors.ExactMolWt(m)) + PROTON_MASS, 5) if m else np.nan)
    t2_top["hrms_mz_pos_MH"] = mzs
    t2_top.to_csv(out_dir / "v3_full84k_tier2_unmonitored_top100.csv", index=False)

    summary = {
        "total_edges_scanned": int(len(edges)),
        "unique_molecules": int(len(uniq_smiles)),
        "n_amplified_total": int(len(amp)),
        "n_tier1_suspect_matched": int(len(amp_t1)),
        "n_tier2_unmonitored": int(len(amp_t2)),
        "pct_inactive_to_active_switch": round(100.0 * float(amp["is_inactive_to_active_switch"].mean()), 2),
        "top_amplified_axis_counts": amp["top_amplified_axis"].value_counts().to_dict(),
        "reaction_class_counts": amp["reaction_class"].value_counts().head(12).to_dict(),
    }
    (out_dir / "v3_full84k_scan_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("V3 84k Scan Complete: %s", json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/cardiotox_v3_19axis_splits.csv")
    ap.add_argument("--edges", default="outputs/stage4_mega_darkmatter/mega_tps_with_ms_and_seem3.csv")
    ap.add_argument("--out-model", default="outputs/stage3_v3_19axis")
    ap.add_argument("--out-scan", default="outputs/stage4_v3_19axis_84k")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--n-ensemble", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--skip-ood", action="store_true")
    args = ap.parse_args()

    out_m = REPO_ROOT / args.out_model
    out_m.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(REPO_ROOT / args.data, low_memory=False)
    all_19 = [a for lst in V3_LAYER_TAXONOMY.values() for a in lst]
    cls_cols = [f"{a}_class" for a in all_19 if f"{a}_class" in df.columns]
    reg_cols = [f"{a}_pic50" if f"{a}_pic50" in df.columns else f"{a}_pac50" for a in all_19 if (f"{a}_pic50" in df.columns or f"{a}_pac50" in df.columns)]
    logger.info("Loaded v3 dataset: %d compounds | %d cls axes | %d reg axes", len(df), len(cls_cols), len(reg_cols))

    # 1. Scaffold split 5-Ensemble D-MPNN v3 + XGBoost + Active Regression
    res_scaf = train_dmpnn_v3_ensemble(df, "split_scaffold", reg_cols, cls_cols, out_m, n_ensemble=args.n_ensemble, epochs=args.epochs, batch_size=args.batch_size, save_ckpts=True)
    run_xgb_and_hybrid_benchmark(res_scaf, reg_cols, cls_cols, out_m)

    # 2. Drug+Bridge -> Pure Environmental OOD Split (3-Ensemble fast)
    if not args.skip_ood:
        res_ood = train_dmpnn_v3_ensemble(df, "split_drug_bridge_to_env_ood", reg_cols, cls_cols, out_m, n_ensemble=3, epochs=32, save_ckpts=False)
        ood_metrics = {}
        te_ood = res_ood["te_df"]
        for j, cc in enumerate(cls_cols):
            y = te_ood[cc].values; m = np.isfinite(y)
            if m.sum() >= 20 and len(np.unique(y[m])) == 2:
                ood_metrics[cc.replace("_class", "")] = {
                    "env_test_n": int(m.sum()), "env_test_pos": int((y[m] == 1).sum()),
                    "ood_auroc": round(float(roc_auc_score(y[m].astype(int), res_ood["te_cls"][m, j])), 4),
                }
        (out_m / "v3_ood_drug_bridge_metrics.json").write_text(json.dumps(ood_metrics, indent=2), encoding="utf-8")
        logger.info("V3 Drug+Bridge -> Pure Env OOD Metrics: %s", json.dumps(ood_metrics, indent=2))

    # 3. Full 84,511-Edge GPU Dark-Matter Scan!
    edges_p = REPO_ROOT / args.edges
    if not edges_p.exists() and edges_p.with_suffix(".csv.gz").exists():
        edges_p = edges_p.with_suffix(".csv.gz")
    if edges_p.exists():
        tr_scaf = df[df["split_scaffold"] == "train"].reset_index(drop=True)
        gpu_scan_84k_darkmatter_v3(res_scaf["ckpt_paths"], edges_p, tr_scaf, REPO_ROOT / args.out_scan)
    else:
        logger.warning("Edges file %s not found; skipping 84k scan.", edges_p)


if __name__ == "__main__":
    main()
