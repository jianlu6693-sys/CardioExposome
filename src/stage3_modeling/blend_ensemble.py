"""Validation-tuned Hybrid Deep (Dual-Stream D-MPNN) + Tree (XGBoost) Ensemble with Split Conformal.

For each endpoint:
- Tunes blend weight w in [0.0, 1.0] strictly on the `val` split (minimizing RMSE for regression,
  maximizing AUROC for classification) with zero test-set peeking.
- Calibrates Locally-Weighted Split Conformal Prediction (using D-MPNN epistemic std + tree/deep
  disagreement) on `val` and evaluates on `test`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from src.stage3_modeling.conformal import MondrianConformalClassifier, SplitConformalRegressor
from src.stage3_modeling.train_baseline import apply_censored_inactive_floor, detect_endpoint_columns
from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)


def _load_any_table(stem_path: Path) -> pd.DataFrame:
    for ext in [".parquet", ".csv"]:
        p = stem_path.with_suffix(ext)
        if p.exists():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(f"Could not find {stem_path}.parquet or .csv")


def run_deep_tree_blend(
    splits_df: pd.DataFrame,
    split_col: str,
    baseline_dir: Path,
    gnn_dir: Path,
    output_dir: Path,
    alpha: float = 0.10,
    use_censored_floor: bool = True,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    work_df = apply_censored_inactive_floor(splits_df) if use_censored_floor else splits_df.copy()
    reg_cols, cls_cols = detect_endpoint_columns(work_df)

    val_df = work_df[work_df[split_col] == "val"].reset_index(drop=True)
    test_df = work_df[work_df[split_col] == "test"].reset_index(drop=True)

    b_val = _load_any_table(baseline_dir / f"baseline_val_preds_{split_col}")
    b_test = _load_any_table(baseline_dir / f"baseline_test_preds_{split_col}")
    g_val = _load_any_table(gnn_dir / f"dual_stream_val_preds_{split_col}")
    g_test = _load_any_table(gnn_dir / f"dual_stream_test_preds_{split_col}")

    blend_weights = {"regression": {}, "classification": {}}
    metrics = {"split_col": split_col, "regression": {}, "classification": {}}
    test_out = test_df[["inchikey14", "canonical_smiles", "domain"]].copy()

    grid = np.linspace(0.0, 1.0, 21)

    for col in reg_cols:
        pcol = f"{col}_pred"
        if pcol not in b_val.columns or pcol not in g_val.columns:
            continue
        va_m = val_df[col].notna().values
        te_m = test_df[col].notna().values
        if va_m.sum() < 10 or te_m.sum() < 5:
            continue

        yv = val_df.loc[va_m, col].astype(float).values
        bv = b_val.loc[va_m, pcol].astype(float).values
        gv = g_val.loc[va_m, pcol].astype(float).values

        best_w, best_rmse = 0.5, float("inf")
        for w in grid:
            pred = w * gv + (1.0 - w) * bv
            rmse = float(np.sqrt(mean_squared_error(yv, pred)))
            if rmse < best_rmse:
                best_rmse, best_w = rmse, float(w)

        va_blend = best_w * gv + (1.0 - best_w) * bv
        # Combined epistemic uncertainty: D-MPNN ensemble std + deep-vs-tree disagreement
        scol = f"{col}_std"
        g_va_std = g_val.loc[va_m, scol].values if scol in g_val.columns else np.zeros_like(gv)
        va_sigma = np.sqrt(g_va_std ** 2 + (0.5 * (gv - bv)) ** 2)

        cp = SplitConformalRegressor(alpha=alpha, max_ad_width_log10=2.0)
        cp.calibrate(yv, va_blend, sigma_calib=va_sigma)

        bt = b_test[pcol].astype(float).values
        gt = g_test[pcol].astype(float).values
        te_blend_all = best_w * gt + (1.0 - best_w) * bt
        g_te_std = g_test[scol].values if scol in g_test.columns else np.zeros_like(gt)
        te_sigma_all = np.sqrt(g_te_std ** 2 + (0.5 * (gt - bt)) ** 2)

        yt = test_df.loc[te_m, col].astype(float).values
        yp = te_blend_all[te_m]
        sp = te_sigma_all[te_m]

        ep_m = {
            "w_gnn": round(best_w, 2),
            "w_tree": round(1.0 - best_w, 2),
            "n_test": int(te_m.sum()),
            "test_rmse": round(float(np.sqrt(mean_squared_error(yt, yp))), 4),
            "test_mae": round(float(mean_absolute_error(yt, yp)), 4),
            "test_r2": round(float(r2_score(yt, yp)), 4),
            "test_pearson_r": round(float(pearsonr(yt, yp)[0]), 4) if np.std(yt) > 1e-8 and np.std(yp) > 1e-8 else None,
            "test_spearman_rho": round(float(spearmanr(yt, yp)[0]), 4) if np.std(yt) > 1e-8 and np.std(yp) > 1e-8 else None,
            "conformal_test": cp.evaluate(yt, yp, sigma=sp),
        }
        metrics["regression"][col] = ep_m
        blend_weights["regression"][col] = {"w_gnn": best_w, "q_hat": cp.q_hat, "eps": cp.eps}

        cp_all = cp.predict(te_blend_all, sigma=te_sigma_all)
        test_out[f"{col}_pred"] = te_blend_all
        test_out[f"{col}_lower"] = cp_all.lower
        test_out[f"{col}_upper"] = cp_all.upper
        test_out[f"{col}_in_ad"] = cp_all.in_applicability_domain

    for col in cls_cols:
        pcol = f"{col}_prob"
        if pcol not in b_val.columns or pcol not in g_val.columns:
            continue
        va_m = val_df[col].notna().values
        te_m = test_df[col].notna().values
        if va_m.sum() < 10 or te_m.sum() < 5:
            continue
        yv = val_df.loc[va_m, col].astype(int).values
        yt = test_df.loc[te_m, col].astype(int).values
        if len(np.unique(yv)) < 2 or len(np.unique(yt)) < 2:
            continue

        bv = b_val.loc[va_m, pcol].astype(float).values
        gv = g_val.loc[va_m, pcol].astype(float).values
        best_w, best_auc = 0.5, -1.0
        for w in grid:
            pred = w * gv + (1.0 - w) * bv
            auc = float(roc_auc_score(yv, pred))
            if auc > best_auc:
                best_auc, best_w = auc, float(w)

        va_blend = best_w * gv + (1.0 - best_w) * bv
        mcp = MondrianConformalClassifier(alpha=alpha)
        mcp.calibrate(yv, va_blend)

        bt = b_test[pcol].astype(float).values
        gt = g_test[pcol].astype(float).values
        te_blend_all = best_w * gt + (1.0 - best_w) * bt
        yp = te_blend_all[te_m]

        ep_m = {
            "w_gnn": round(best_w, 2),
            "w_tree": round(1.0 - best_w, 2),
            "n_test": int(te_m.sum()),
            "test_auroc": round(float(roc_auc_score(yt, yp)), 4),
            "test_prauc": round(float(average_precision_score(yt, yp)), 4),
            "conformal_test": mcp.evaluate(yt, yp),
        }
        metrics["classification"][col] = ep_m
        blend_weights["classification"][col] = {"w_gnn": best_w, "q_neg": mcp.q_neg, "q_pos": mcp.q_pos}
        test_out[f"{col}_prob"] = te_blend_all

    (output_dir / f"blend_metrics_{split_col}.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / f"blend_weights_{split_col}.json").write_text(
        json.dumps(blend_weights, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_table(test_out, output_dir, f"blend_test_preds_{split_col}")
    logger.info("Saved Deep+Tree Hybrid Ensemble metrics for %s.", split_col)
    return metrics
