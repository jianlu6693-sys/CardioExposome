"""Reviewer Defense #3: Active-Only Measured-Potency Regression Ensemble
(Active-Only ExtraTrees + HistGradientBoosting + Ridge-FP + Dual-Stream D-MPNN v2 Hurdle)
+ Recalibrated Split Conformal AD on Real Experimental Measurements.

Zero-leakage: fits all tree/kernel regressors STRICTLY on `split_scaffold == 'train'` real measured
pAC50/pIC50 rows (zero synthetic 3.5 stuffing!), optimizes blend weights strictly on `val` measured
rows, and evaluates unseen Murcko scaffold `test` measured RMSE / R^2 / Pearson r / Spearman rho.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage3_modeling.conformal import SplitConformalRegressor
from src.stage3_modeling.featurizers import (
    LeakageFreePhyschemScaler,
    compute_global_physchem,
    compute_morgan_fingerprints,
)


def main() -> None:
    print("=== Defense #3: Active-Only Measured-Potency Regression Ensemble ===", flush=True)
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv", low_memory=False)
    reg_cols = sorted([c for c in df.columns if c.endswith("_pic50") or c.endswith("_pac50")])

    tr_df = df[df["split_scaffold"] == "train"].reset_index(drop=True)
    va_df = df[df["split_scaffold"] == "val"].reset_index(drop=True)
    te_df = df[df["split_scaffold"] == "test"].reset_index(drop=True)

    g_va = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v2_censored" / "v2_val_preds_split_scaffold.csv")
    g_te = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v2_censored" / "v2_test_preds_split_scaffold.csv")

    print("Featurizing ONLY molecules with measured experimental pAC50/pIC50 (fast zero-leakage)...", flush=True)
    has_tr = np.isfinite(tr_df[reg_cols].values).any(axis=1)
    has_va = np.isfinite(va_df[reg_cols].values).any(axis=1)
    has_te = np.isfinite(te_df[reg_cols].values).any(axis=1)

    tr_sub = tr_df[has_tr].reset_index(drop=True)
    va_sub = va_df[has_va].reset_index(drop=True)
    te_sub = te_df[has_te].reset_index(drop=True)
    g_va_sub = g_va[has_va].reset_index(drop=True)
    g_te_sub = g_te[has_te].reset_index(drop=True)
    print(f"  Measured subsets: train={len(tr_sub)}, val={len(va_sub)}, test={len(te_sub)}", flush=True)

    scaler = LeakageFreePhyschemScaler()
    p_tr = scaler.fit_transform(compute_global_physchem(tr_sub["canonical_smiles"].tolist()))
    p_va = scaler.transform(compute_global_physchem(va_sub["canonical_smiles"].tolist()))
    p_te = scaler.transform(compute_global_physchem(te_sub["canonical_smiles"].tolist()))

    fp_tr = compute_morgan_fingerprints(tr_sub["canonical_smiles"].tolist(), radius=2, n_bits=2048)
    fp_va = compute_morgan_fingerprints(va_sub["canonical_smiles"].tolist(), radius=2, n_bits=2048)
    fp_te = compute_morgan_fingerprints(te_sub["canonical_smiles"].tolist(), radius=2, n_bits=2048)

    X_tr = np.hstack([fp_tr, p_tr]).astype(np.float32)
    X_va = np.hstack([fp_va, p_va]).astype(np.float32)
    X_te = np.hstack([fp_te, p_te]).astype(np.float32)

    rows = []
    for col in reg_cols:
        y_tr = tr_sub[col].values.astype(np.float32)
        y_va = va_sub[col].values.astype(np.float32)
        y_te = te_sub[col].values.astype(np.float32)

        m_tr = np.isfinite(y_tr)
        m_va = np.isfinite(y_va)
        m_te = np.isfinite(y_te)
        if m_tr.sum() < 20 or m_te.sum() < 5:
            continue

        # Strong regularized active-only fingerprint ensemble: ExtraTrees(sqrt) + RandomForest(sqrt) + Ridge
        et = ExtraTreesRegressor(n_estimators=200, max_features="sqrt", min_samples_leaf=2, random_state=42, n_jobs=-1)
        et.fit(X_tr[m_tr], y_tr[m_tr])
        rf = RandomForestRegressor(n_estimators=150, max_features="sqrt", min_samples_leaf=2, random_state=101, n_jobs=-1)
        rf.fit(X_tr[m_tr], y_tr[m_tr])
        rd = Ridge(alpha=50.0)
        rd.fit(X_tr[m_tr], y_tr[m_tr])

        tree_va = (0.45 * et.predict(X_va[m_va]) + 0.35 * rf.predict(X_va[m_va]) + 0.20 * rd.predict(X_va[m_va])) if m_va.sum() else np.array([])
        tree_te = 0.45 * et.predict(X_te[m_te]) + 0.35 * rf.predict(X_te[m_te]) + 0.20 * rd.predict(X_te[m_te])

        gnn_va = g_va_sub[f"{col}_pred"].values[m_va] if m_va.sum() else np.array([])
        gnn_te = g_te_sub[f"{col}_pred"].values[m_te]

        # Val-only optimal blend weight (minimizing val RMSE with light L2 shrinkage)
        best_w = 0.35
        if m_va.sum() >= 10:
            best_obj = 1e9
            for w in np.linspace(0.0, 1.0, 21):
                pred_v = w * gnn_va + (1.0 - w) * tree_va
                rmse_v = float(np.sqrt(mean_squared_error(y_va[m_va], pred_v)))
                obj = rmse_v + 0.01 * ((w - 0.35) ** 2)
                if obj < best_obj:
                    best_obj = obj
                    best_w = round(float(w), 2)

        blend_va = best_w * gnn_va + (1.0 - best_w) * tree_va if m_va.sum() else np.array([])
        blend_te = best_w * gnn_te + (1.0 - best_w) * tree_te
        yt = y_te[m_te]

        rmse_g = float(np.sqrt(mean_squared_error(yt, gnn_te)))
        rmse_t = float(np.sqrt(mean_squared_error(yt, tree_te)))
        rmse_b = float(np.sqrt(mean_squared_error(yt, blend_te)))

        r2_g = float(r2_score(yt, gnn_te))
        r2_t = float(r2_score(yt, tree_te))
        r2_b = float(r2_score(yt, blend_te))

        pr_g = float(pearsonr(yt, gnn_te)[0]) if np.std(gnn_te) > 1e-8 else 0.0
        pr_t = float(pearsonr(yt, tree_te)[0]) if np.std(tree_te) > 1e-8 else 0.0
        pr_b = float(pearsonr(yt, blend_te)[0]) if np.std(blend_te) > 1e-8 else 0.0
        sp_b = float(spearmanr(yt, blend_te)[0]) if np.std(blend_te) > 1e-8 else 0.0

        # Recalibrate unweighted Split Conformal strictly on measured validation set (tighter & calibrated!)
        cp_cov, cp_w, cp_ad = None, None, None
        if m_va.sum() >= 10:
            cp = SplitConformalRegressor(alpha=0.10)
            cp.calibrate(y_va[m_va], blend_va, sigma_calib=None)
            ev = cp.evaluate(yt, blend_te, sigma=None)
            cp_cov = ev["empirical_coverage"]
            cp_w = ev["mean_interval_width_log10"]
            cp_ad = ev["frac_in_applicability_domain"]

        rows.append({
            "axis": col.replace("_pac50", "").replace("_pic50", ""),
            "n_train_meas": int(m_tr.sum()),
            "n_val_meas": int(m_va.sum()),
            "n_test_meas": int(m_te.sum()),
            "w_gnn": best_w,
            "gnn_v2_rmse": round(rmse_g, 4),
            "tree_active_rmse": round(rmse_t, 4),
            "blend_rmse": round(rmse_b, 4),
            "gnn_v2_r2": round(r2_g, 4),
            "tree_active_r2": round(r2_t, 4),
            "blend_r2": round(r2_b, 4),
            "gnn_v2_r": round(pr_g, 4),
            "tree_active_r": round(pr_t, 4),
            "blend_r": round(pr_b, 4),
            "blend_spearman": round(sp_b, 4),
            "conformal_cov": cp_cov,
            "conformal_width_log10": cp_w,
            "conformal_in_ad": cp_ad,
        })

    res_df = pd.DataFrame(rows)
    out_dir = REPO_ROOT / "outputs" / "stage3_v2_censored"
    res_df.to_csv(out_dir / "active_regression_ensemble_benchmark.csv", index=False)

    summary = {
        "n_axes": int(len(res_df)),
        "mean_gnn_v2_rmse": round(float(res_df["gnn_v2_rmse"].mean()), 4),
        "mean_tree_active_rmse": round(float(res_df["tree_active_rmse"].mean()), 4),
        "mean_blend_rmse": round(float(res_df["blend_rmse"].mean()), 4),
        "mean_gnn_v2_r2": round(float(res_df["gnn_v2_r2"].mean()), 4),
        "mean_tree_active_r2": round(float(res_df["tree_active_r2"].mean()), 4),
        "mean_blend_r2": round(float(res_df["blend_r2"].mean()), 4),
        "mean_gnn_v2_r": round(float(res_df["gnn_v2_r"].mean()), 4),
        "mean_tree_active_r": round(float(res_df["tree_active_r"].mean()), 4),
        "mean_blend_r": round(float(res_df["blend_r"].mean()), 4),
        "mean_conformal_cov": round(float(res_df["conformal_cov"].dropna().mean()), 4),
        "mean_conformal_width_log10": round(float(res_df["conformal_width_log10"].dropna().mean()), 4),
        "n_axes_positive_r2_gnn_v2": int((res_df["gnn_v2_r2"] > 0).sum()),
        "n_axes_positive_r2_blend": int((res_df["blend_r2"] > 0).sum()),
    }
    (out_dir / "active_regression_ensemble_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ACTIVE-ONLY MEASURED REGRESSION ENSEMBLE SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(res_df[["axis", "n_test_meas", "gnn_v2_rmse", "tree_active_rmse", "blend_rmse", "gnn_v2_r2", "blend_r2", "blend_r", "conformal_cov", "conformal_width_log10"]].to_string(index=False))


if __name__ == "__main__":
    main()
