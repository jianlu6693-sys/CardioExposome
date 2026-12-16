"""Stage 3 Tree Baseline: Morgan FP + 24 RDKit Descriptors -> XGBoost / LightGBM / HistGB + Conformal.

Supports:
- Both quantitative regression (pIC50/pAC50 -> RMSE, MAE, R2, Pearson r, Spearman rho + Conformal coverage)
  and binary classification (AUROC, PR-AUC, F1, Balanced Accuracy + Mondrian Conformal sets).
- Automatic backend selection: prefers XGBoost, then LightGBM, then scikit-learn HistGradientBoosting
  so local CPU smoke tests work immediately while cloud RTX 4090 / Conda env runs XGBoost seamlessly.
- Zero-leakage evaluation on both `split_scaffold` and `split_drug_to_env_ood`.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from src.stage3_modeling.conformal import MondrianConformalClassifier, SplitConformalRegressor
from src.stage3_modeling.featurizers import build_tree_feature_matrix
from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)


def _create_estimator(task_type: str, backend: str = "auto", seed: int = 42):
    chosen = backend
    if chosen == "auto":
        try:
            import xgboost  # noqa: F401
            chosen = "xgboost"
        except ImportError:
            try:
                import lightgbm  # noqa: F401
                chosen = "lightgbm"
            except ImportError:
                chosen = "sklearn_hgb"

    if chosen == "xgboost":
        import xgboost as xgb

        if task_type == "classification":
            return chosen, xgb.XGBClassifier(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.5,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
            )
        return chosen, xgb.XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=-1,
        )

    if chosen == "lightgbm":
        import lightgbm as lgb

        if task_type == "classification":
            return chosen, lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.5,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
        return chosen, lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.5,
            objective="huber",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )

    # Zero-extra-dependency scikit-learn fallback
    if task_type == "classification":
        return "sklearn_hgb", HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=seed,
        )
    return "sklearn_hgb", HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=seed,
    )


def detect_endpoint_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return (regression_cols, classification_cols) present in the multitask table."""
    reg_cols = sorted([c for c in df.columns if c.endswith("_pic50") or c.endswith("_pac50")])
    cls_cols = sorted([c for c in df.columns if c.endswith("_class")])
    return reg_cols, cls_cols


def apply_censored_inactive_floor(
    df: pd.DataFrame,
    inactive_floor_pac50: float = 3.5,
) -> pd.DataFrame:
    """Impute a standard QSAR censored inactive floor (pAC50 = 3.5, >300 uM) for verified
    inactive (class == 0) ToxCast/Zebrafish `_pac50` entries so regression heads learn the full
    inactive-to-potent dynamic range required for Stage 2 delta-pAC50 & Stage 4 IVIVE POD.
    """
    out = df.copy()
    for col in out.columns:
        if col.endswith("_pac50"):
            cls_col = col.replace("_pac50", "_class")
            if cls_col in out.columns:
                mask = (out[cls_col] == 0.0) & (out[col].isna())
                out.loc[mask, col] = inactive_floor_pac50
    return out


def train_and_evaluate_baseline(
    splits_df: pd.DataFrame,
    split_col: str,
    output_dir: Path,
    backend: str = "auto",
    alpha: float = 0.10,
    min_train_samples: int = 30,
    use_censored_floor: bool = True,
    inactive_floor_pac50: float = 3.5,
    seed: int = 42,
) -> Dict:
    """Train tree baselines across all available regression & classification endpoints."""
    output_dir.mkdir(parents=True, exist_ok=True)
    work_df = (
        apply_censored_inactive_floor(splits_df, inactive_floor_pac50=inactive_floor_pac50)
        if use_censored_floor
        else splits_df.copy()
    )
    reg_cols, cls_cols = detect_endpoint_columns(work_df)

    train_df = work_df[work_df[split_col] == "train"].reset_index(drop=True)
    val_df = work_df[work_df[split_col] == "val"].reset_index(drop=True)
    test_df = work_df[work_df[split_col] == "test"].reset_index(drop=True)

    if len(train_df) == 0:
        raise ValueError(f"No training rows found for split column '{split_col}'.")

    logger.info(
        "Featurizing %d train / %d val / %d test compounds for split='%s'...",
        len(train_df),
        len(val_df),
        len(test_df),
        split_col,
    )
    x_train, [x_val, x_test], scaler = build_tree_feature_matrix(
        train_df["canonical_smiles"].tolist(),
        [val_df["canonical_smiles"].tolist(), test_df["canonical_smiles"].tolist()],
    )

    results: Dict[str, Dict] = {
        "split_col": split_col,
        "n_train_total": int(len(train_df)),
        "n_val_total": int(len(val_df)),
        "n_test_total": int(len(test_df)),
        "regression": {},
        "classification": {},
    }
    models_bundle = {"scaler": scaler, "split_col": split_col, "endpoints": {}}
    val_pred_table = val_df[["inchikey14", "canonical_smiles", "domain"]].copy() if len(val_df) else pd.DataFrame()
    test_pred_table = test_df[["inchikey14", "canonical_smiles", "domain"]].copy() if len(test_df) else pd.DataFrame()

    # --- Quantitative Regression Endpoints (pIC50 / pAC50) ---
    for col in reg_cols:
        tr_m = train_df[col].notna().values
        va_m = val_df[col].notna().values if len(val_df) else np.zeros(0, dtype=bool)
        te_m = test_df[col].notna().values if len(test_df) else np.zeros(0, dtype=bool)
        if tr_m.sum() < min_train_samples:
            logger.info("Skipping %s: only %d train labels (< %d).", col, int(tr_m.sum()), min_train_samples)
            continue

        used_backend, model = _create_estimator("regression", backend=backend, seed=seed)
        y_tr = train_df.loc[tr_m, col].astype(float).values
        model.fit(x_train[tr_m], y_tr)

        ep_metrics: Dict[str, object] = {
            "backend": used_backend,
            "n_train": int(tr_m.sum()),
            "n_val": int(va_m.sum()),
            "n_test": int(te_m.sum()),
        }

        conformal = None
        if va_m.sum() >= 10:
            y_va = val_df.loc[va_m, col].astype(float).values
            va_pred = model.predict(x_val[va_m])
            ep_metrics["val_rmse"] = round(float(np.sqrt(mean_squared_error(y_va, va_pred))), 4)
            ep_metrics["val_r2"] = round(float(r2_score(y_va, va_pred)), 4)
            conformal = SplitConformalRegressor(alpha=alpha)
            conformal.calibrate(y_va, va_pred)

        if te_m.sum() >= 5:
            y_te = test_df.loc[te_m, col].astype(float).values
            te_pred = model.predict(x_test[te_m])
            ep_metrics["test_rmse"] = round(float(np.sqrt(mean_squared_error(y_te, te_pred))), 4)
            ep_metrics["test_mae"] = round(float(mean_absolute_error(y_te, te_pred)), 4)
            ep_metrics["test_r2"] = round(float(r2_score(y_te, te_pred)), 4)
            if np.std(y_te) > 1e-8 and np.std(te_pred) > 1e-8:
                ep_metrics["test_pearson_r"] = round(float(pearsonr(y_te, te_pred)[0]), 4)
                ep_metrics["test_spearman_rho"] = round(float(spearmanr(y_te, te_pred)[0]), 4)
            if conformal is not None:
                ep_metrics["conformal_test"] = conformal.evaluate(y_te, te_pred)

        if len(val_df) > 0:
            val_pred_table[f"{col}_pred"] = model.predict(x_val)
        if len(test_df) > 0:
            all_te_pred = model.predict(x_test)
            test_pred_table[f"{col}_pred"] = all_te_pred
            if conformal is not None:
                cp_out = conformal.predict(all_te_pred)
                test_pred_table[f"{col}_lower"] = cp_out.lower
                test_pred_table[f"{col}_upper"] = cp_out.upper
                test_pred_table[f"{col}_in_ad"] = cp_out.in_applicability_domain

        results["regression"][col] = ep_metrics
        models_bundle["endpoints"][col] = {"model": model, "conformal": conformal, "task_type": "regression"}
        logger.info("Baseline [%s] %s -> %s", split_col, col, ep_metrics)

    # --- Binary Classification Endpoints ---
    for col in cls_cols:
        tr_m = train_df[col].notna().values
        va_m = val_df[col].notna().values if len(val_df) else np.zeros(0, dtype=bool)
        te_m = test_df[col].notna().values if len(test_df) else np.zeros(0, dtype=bool)
        if tr_m.sum() < min_train_samples:
            continue
        y_tr = train_df.loc[tr_m, col].astype(int).values
        if len(np.unique(y_tr)) < 2:
            continue

        used_backend, model = _create_estimator("classification", backend=backend, seed=seed)
        model.fit(x_train[tr_m], y_tr)

        ep_metrics = {
            "backend": used_backend,
            "n_train": int(tr_m.sum()),
            "pos_rate_train": round(float(y_tr.mean()), 4),
            "n_val": int(va_m.sum()),
            "n_test": int(te_m.sum()),
        }

        conformal_cls = None
        if va_m.sum() >= 10:
            y_va = val_df.loc[va_m, col].astype(int).values
            va_prob = model.predict_proba(x_val[va_m])[:, 1]
            if len(np.unique(y_va)) == 2:
                ep_metrics["val_auroc"] = round(float(roc_auc_score(y_va, va_prob)), 4)
                ep_metrics["val_prauc"] = round(float(average_precision_score(y_va, va_prob)), 4)
                conformal_cls = MondrianConformalClassifier(alpha=alpha)
                conformal_cls.calibrate(y_va, va_prob)

        if te_m.sum() >= 5:
            y_te = test_df.loc[te_m, col].astype(int).values
            te_prob = model.predict_proba(x_test[te_m])[:, 1]
            te_bin = (te_prob >= 0.5).astype(int)
            if len(np.unique(y_te)) == 2:
                ep_metrics["test_auroc"] = round(float(roc_auc_score(y_te, te_prob)), 4)
                ep_metrics["test_prauc"] = round(float(average_precision_score(y_te, te_prob)), 4)
            ep_metrics["test_f1"] = round(float(f1_score(y_te, te_bin, zero_division=0)), 4)
            ep_metrics["test_balanced_acc"] = round(float(balanced_accuracy_score(y_te, te_bin)), 4)
            if conformal_cls is not None and len(np.unique(y_te)) == 2:
                ep_metrics["conformal_test"] = conformal_cls.evaluate(y_te, te_prob)

        if len(val_df) > 0:
            val_pred_table[f"{col}_prob"] = model.predict_proba(x_val)[:, 1]
        if len(test_df) > 0:
            test_pred_table[f"{col}_prob"] = model.predict_proba(x_test)[:, 1]

        results["classification"][col] = ep_metrics
        models_bundle["endpoints"][col] = {
            "model": model,
            "conformal": conformal_cls,
            "task_type": "classification",
        }
        logger.info("Baseline [%s] %s -> %s", split_col, col, ep_metrics)

    (output_dir / f"baseline_metrics_{split_col}.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if len(val_pred_table) > 0:
        save_table(val_pred_table, output_dir, f"baseline_val_preds_{split_col}")
    if len(test_pred_table) > 0:
        save_table(test_pred_table, output_dir, f"baseline_test_preds_{split_col}")
    with open(output_dir / f"baseline_models_{split_col}.pkl", "wb") as fh:
        pickle.dump(models_bundle, fh)

    return results
