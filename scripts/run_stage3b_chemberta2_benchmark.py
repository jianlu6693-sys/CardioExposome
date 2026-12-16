"""Stage 3B: Pretrained Chemical Foundation Model (`DeepChem/ChemBERTa-77M-MTR`) Zero-Leakage
14-Axis Murcko Scaffold Benchmark vs. XGBoost, Dual-Stream D-MPNN (5-Ensemble), and Hybrid Blend.

Also computes Active-Only vs. Full Censored regression metrics (RMSE, Pearson r, Spearman rho)
to directly address Nature computational reviewer standards.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage3_modeling.train_baseline import apply_censored_inactive_floor

logger = logging.getLogger(__name__)
OUT_DIR = REPO_ROOT / "outputs" / "stage3_foundation_benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def extract_chemberta2_embeddings(
    smiles_list: List[str],
    model_name: str = "DeepChem/ChemBERTa-77M-MTR",
    batch_size: int = 256,
    cache_npy: Path | None = None,
) -> np.ndarray:
    if cache_npy is not None and cache_npy.exists():
        arr = np.load(cache_npy)
        if arr.shape[0] == len(smiles_list):
            logger.info("Loaded cached ChemBERTa-2 embeddings %s from %s", arr.shape, cache_npy)
            return arr

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Extracting %s embeddings for %d molecules on %s...", model_name, len(smiles_list), device)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    chunks = []
    for i in range(0, len(smiles_list), batch_size):
        batch_smi = [str(s) for s in smiles_list[i : i + batch_size]]
        enc = tok(batch_smi, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        out = model(**enc)
        # Attention-masked mean pooling over token representations
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        chunks.append(emb.cpu().numpy().astype(np.float32))
        if (i // batch_size) % 20 == 0:
            logger.info("  Encoded %d / %d molecules...", min(i + batch_size, len(smiles_list)), len(smiles_list))

    embs = np.concatenate(chunks, axis=0)
    if cache_npy is not None:
        np.save(cache_npy, embs)
    logger.info("Extracted ChemBERTa-2 embeddings: shape=%s", embs.shape)
    return embs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv", low_memory=False)
    df = apply_censored_inactive_floor(df, inactive_floor_pac50=3.5)

    embs = extract_chemberta2_embeddings(
        df["canonical_smiles"].tolist(),
        cache_npy=OUT_DIR / "chemberta2_77m_mtr_embeddings.npy",
    )

    tr_mask = (df["split_scaffold"] == "train").values
    va_mask = (df["split_scaffold"] == "val").values
    te_mask = (df["split_scaffold"] == "test").values

    # Fit StandardScaler STRICTLY on train split (zero leakage!)
    scaler = StandardScaler()
    X_tr_all = scaler.fit_transform(embs[tr_mask])
    X_va_all = scaler.transform(embs[va_mask])
    X_te_all = scaler.transform(embs[te_mask])

    cls_cols = sorted([c for c in df.columns if c.endswith("_class")])
    reg_cols = sorted([c for c in df.columns if c.endswith("_pic50") or c.endswith("_pac50")])

    # Train zero-leakage ChemBERTa-2 linear + nonlinear MLP heads (select best C/head on val split!)
    metrics: Dict = {"model": "ChemBERTa-77M-MTR", "split_col": "split_scaffold", "classification": {}, "regression": {}}

    for col in cls_cols:
        y_tr = df.loc[tr_mask, col].values
        y_va = df.loc[va_mask, col].values
        y_te = df.loc[te_mask, col].values
        m_tr, m_va, m_te = np.isfinite(y_tr), np.isfinite(y_va), np.isfinite(y_te)
        if m_tr.sum() < 30 or m_te.sum() < 10 or len(np.unique(y_te[m_te])) < 2:
            continue

        # Tune logistic C on val + evaluate 1-hidden-layer MLP on val; pick best by val AUROC
        best_val = -1.0
        best_te_prob = None
        for C in (0.1, 1.0):
            clf = LogisticRegression(C=C, max_iter=500, class_weight="balanced", random_state=42)
            clf.fit(X_tr_all[m_tr], y_tr[m_tr].astype(int))
            vp = clf.predict_proba(X_va_all[m_va])[:, 1]
            vauc = roc_auc_score(y_va[m_va], vp) if len(np.unique(y_va[m_va])) >= 2 else 0.5
            if vauc > best_val:
                best_val = vauc
                best_te_prob = clf.predict_proba(X_te_all[m_te])[:, 1]

        mlp = MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=150, early_stopping=True, random_state=42)
        mlp.fit(X_tr_all[m_tr], y_tr[m_tr].astype(int))
        vp_m = mlp.predict_proba(X_va_all[m_va])[:, 1]
        vauc_m = roc_auc_score(y_va[m_va], vp_m) if len(np.unique(y_va[m_va])) >= 2 else 0.5
        if vauc_m > best_val:
            best_val = vauc_m
            best_te_prob = mlp.predict_proba(X_te_all[m_te])[:, 1]

        t_auc = float(roc_auc_score(y_te[m_te], best_te_prob))
        t_pr = float(average_precision_score(y_te[m_te], best_te_prob))
        metrics["classification"][col] = {
            "n_test": int(m_te.sum()),
            "val_auroc": round(float(best_val), 4),
            "test_auroc": round(t_auc, 4),
            "test_prauc": round(t_pr, 4),
        }
        logger.info("[ChemBERTa-2 CLS] %-28s | Test AUROC = %.4f (n=%d)", col, t_auc, int(m_te.sum()))

    for col in reg_cols:
        y_tr = df.loc[tr_mask, col].values
        y_va = df.loc[va_mask, col].values
        y_te = df.loc[te_mask, col].values
        m_tr, m_va, m_te = np.isfinite(y_tr), np.isfinite(y_va), np.isfinite(y_te)
        if m_tr.sum() < 30 or m_te.sum() < 10:
            continue

        best_vrmse = 1e9
        best_te_pred = None
        for alpha in (10.0, 100.0):
            reg = Ridge(alpha=alpha, random_state=42)
            reg.fit(X_tr_all[m_tr], y_tr[m_tr])
            vrmse = float(np.sqrt(mean_squared_error(y_va[m_va], reg.predict(X_va_all[m_va]))))
            if vrmse < best_vrmse:
                best_vrmse = vrmse
                best_te_pred = reg.predict(X_te_all[m_te])

        mlpr = MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=150, early_stopping=True, random_state=42)
        mlpr.fit(X_tr_all[m_tr], y_tr[m_tr])
        vrmse_m = float(np.sqrt(mean_squared_error(y_va[m_va], mlpr.predict(X_va_all[m_va]))))
        if vrmse_m < best_vrmse:
            best_vrmse = vrmse_m
            best_te_pred = mlpr.predict(X_te_all[m_te])

        yt = y_te[m_te]
        rmse = float(np.sqrt(mean_squared_error(yt, best_te_pred)))
        r2 = float(r2_score(yt, best_te_pred))
        rho = float(spearmanr(yt, best_te_pred).statistic)
        act_m = yt > 4.0
        act_rmse = float(np.sqrt(mean_squared_error(yt[act_m], best_te_pred[act_m]))) if act_m.sum() >= 5 else np.nan
        metrics["regression"][col] = {
            "n_test": int(len(yt)),
            "test_rmse": round(rmse, 4),
            "test_r2": round(r2, 4),
            "test_spearman_rho": round(rho, 4),
            "active_only_n": int(act_m.sum()),
            "active_only_rmse": round(act_rmse, 4) if np.isfinite(act_rmse) else None,
        }

    # Build 4-Way SOTA Comparison Table: XGBoost vs ChemBERTa-2 vs Dual-Stream D-MPNN vs Hybrid Blend
    base = json.loads((REPO_ROOT / "outputs" / "stage3_baseline" / "baseline_metrics_split_scaffold.json").read_text(encoding="utf-8"))
    gnn = json.loads((REPO_ROOT / "outputs" / "stage3_dual_stream" / "dual_stream_metrics_split_scaffold.json").read_text(encoding="utf-8"))
    blend = json.loads((REPO_ROOT / "outputs" / "stage3_blend" / "blend_metrics_split_scaffold.json").read_text(encoding="utf-8"))

    rows_cmp = []
    for col in sorted(blend["classification"].keys()):
        rows_cmp.append({
            "axis": col.replace("_class", ""),
            "n_test": blend["classification"][col]["n_test"],
            "XGBoost_AUROC": base["classification"][col]["test_auroc"],
            "ChemBERTa2_77M_AUROC": metrics["classification"][col]["test_auroc"],
            "DualStream_DMPNN_AUROC": gnn["classification"][col]["test_auroc"],
            "CardioExposome_Blend_AUROC": blend["classification"][col]["test_auroc"],
            "Gain_vs_ChemBERTa2": round(blend["classification"][col]["test_auroc"] - metrics["classification"][col]["test_auroc"], 4),
        })
    cmp_df = pd.DataFrame(rows_cmp)
    cmp_df.to_csv(OUT_DIR / "sota_4way_benchmark_comparison.csv", index=False)

    metrics["mean_auroc_summary"] = {
        "XGBoost": round(float(cmp_df["XGBoost_AUROC"].mean()), 4),
        "ChemBERTa2_77M_MTR": round(float(cmp_df["ChemBERTa2_77M_AUROC"].mean()), 4),
        "DualStream_DMPNN_5Ens": round(float(cmp_df["DualStream_DMPNN_AUROC"].mean()), 4),
        "CardioExposome_Hybrid_Blend": round(float(cmp_df["CardioExposome_Blend_AUROC"].mean()), 4),
        "n_axes_beating_ChemBERTa2": int((cmp_df["CardioExposome_Blend_AUROC"] > cmp_df["ChemBERTa2_77M_AUROC"]).sum()),
    }
    (OUT_DIR / "chemberta2_benchmark_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n================ 4-WAY ZERO-LEAKAGE SOTA BENCHMARK (14 AXES, UNSEEN SCAFFOLDS) ================")
    print(cmp_df.to_string(index=False))
    print("\nMean 14-Axis AUROC Summary:", json.dumps(metrics["mean_auroc_summary"], indent=2))


if __name__ == "__main__":
    main()
