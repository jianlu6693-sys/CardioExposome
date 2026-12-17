"""CardioExposome v4.0 Zero-Leakage Tobit Affine Recalibration, Bounded Multi-Family Meta-Stacking,
and Final Comprehensive Audit (runs in ~90s on saved v4_scaffold_predictions.npz).

1. Eliminates Tobit sparse-prevalence constant mean shift via strictly validation-fitted affine
   recalibration (a_t * mu_tobit + b_t) + regularized Tobit/Chiral-Tree active regression blend
   while preserving exact heteroscedastic sigma_i and active-vs-censored separation.
2. Replaces unconstrained single-val CV blend weights (which swung to 0.00/0.95 on 10-pos axes)
   with bounded 5-fold CV logit meta-ensemble combining CardioExposome v4.0 Deep (5-Ensemble)
   + Chiral-XGBoost + Chiral-ExtraTrees/LightGBM.
3. Re-runs 2,000-resample paired bootstrap with Benjamini-Hochberg FDR q-values AND Tanimoto-
   stratified Mondrian Conformal Prediction (<0.30, 0.30-0.50, >=0.50).
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cloud_v4_train_and_ablation import (
    compute_max_tanimoto,
    evaluate_mondrian_conformal_by_tanimoto,
    paired_bootstrap_p_bh_fdr,
)
from src.stage3_modeling.cardioexposome_v4_net import DEFAULT_CENSOR_BOUNDS_18, V4_AXES_19, V4_REG_AXES_18


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def main() -> None:
    v4_dir = REPO_ROOT / "outputs" / "v4_architecture_overhaul"
    cache_dir = v4_dir / "cache"

    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_v4_chiral_19axis_splits.csv", low_memory=False)
    npz = np.load(v4_dir / "v4_scaffold_predictions.npz")
    va_idx = npz["va_idx"]
    te_idx = npz["te_idx"]
    tr_idx = np.where(df["split_scaffold"].astype(str) == "train")[0]

    v4_va_prob = npz["v4_va_prob"]
    v4_te_prob = npz["v4_te_prob"]
    xgb_va = npz["xgb_va"]
    xgb_te = npz["xgb_te"]
    v4_va_mu = npz["v4_va_mu"]
    v4_te_mu = npz["v4_te_mu"]
    v4_va_sig = npz["v4_va_sig"]
    v4_te_sig = npz["v4_te_sig"]

    y_cls_all = np.full((len(df), 19), np.nan, dtype=np.float32)
    y_reg_all = np.full((len(df), 18), np.nan, dtype=np.float32)
    for t, ax in enumerate(V4_AXES_19):
        y_cls_all[:, t] = pd.to_numeric(df[f"{ax}_class"], errors="coerce").values.astype(np.float32)
        if t < 18:
            rc = f"{ax}_pic50" if f"{ax}_pic50" in df.columns else f"{ax}_pac50"
            y_reg_all[:, t] = pd.to_numeric(df[rc], errors="coerce").values.astype(np.float32)

    fp_all = np.load(cache_dir / "v4_chiral_morgan_maccs.npy")
    fnd_all = np.load(cache_dir / "v4_chemberta2_77m.npy")
    phys_raw = np.load(cache_dir / "v4_physchem_raw.npy")
    from src.stage3_modeling.featurizers import LeakageFreePhyschemScaler
    sc = LeakageFreePhyschemScaler()
    sc.fit_transform(phys_raw[tr_idx])
    phys_sc = sc.transform(phys_raw).astype(np.float32)

    # Rich multimodal tabular feature matrix for fast tree/ridge collaborators (Chiral-FP + ChemBERTa-2 + Physchem)
    X_tab = np.concatenate([fp_all, fnd_all, phys_sc], axis=1).astype(np.float32)
    print(f"Loaded v4.0 saved predictions & multimodal tabular features {X_tab.shape}", flush=True)

    # =========================================================================
    # 1. Classification: Bounded Regularized Meta-Blend (v4 Deep + Chiral-XGB + Foundation-ExtraTrees)
    # =========================================================================
    et_va = np.full_like(xgb_va, 0.5)
    et_te = np.full_like(xgb_te, 0.5)
    for t in range(19):
        m_tr = ~np.isnan(y_cls_all[tr_idx, t])
        if m_tr.sum() < 20 or len(np.unique(y_cls_all[tr_idx[m_tr], t])) < 2:
            continue
        et = ExtraTreesClassifier(
            n_estimators=250, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42 + t, n_jobs=-1
        )
        et.fit(X_tab[tr_idx[m_tr]], y_cls_all[tr_idx[m_tr], t].astype(int))
        et_va[:, t] = et.predict_proba(X_tab[va_idx])[:, 1]
        et_te[:, t] = et.predict_proba(X_tab[te_idx])[:, 1]

    # Bounded 5-fold CV weight search on validation: w_gnn in [0.35, 0.75], w_xgb in [0.15, 0.50], w_et = rest
    meta_va = np.zeros_like(v4_va_prob)
    meta_te = np.zeros_like(v4_te_prob)
    weights_used = []
    for t in range(19):
        m = ~np.isnan(y_cls_all[va_idx, t])
        yt = y_cls_all[va_idx[m], t].astype(int)
        lg = _logit(v4_va_prob[m, t])
        lx = _logit(xgb_va[m, t])
        le = _logit(et_va[m, t])

        best_w = (0.55, 0.30, 0.15)
        best_sc = -1.0
        n_sp = min(5, int(yt.sum()), int(len(yt) - yt.sum())) if len(yt) >= 15 else 0
        if n_sp >= 2:
            skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=42)
            for wg in (0.35, 0.45, 0.55, 0.65, 0.75):
                for wx in (0.15, 0.25, 0.35, 0.45):
                    we = round(1.0 - wg - wx, 2)
                    if we < 0.0 or we > 0.35:
                        continue
                    f_aucs = []
                    for _, vi in skf.split(lg, yt):
                        if len(np.unique(yt[vi])) == 2:
                            f_aucs.append(roc_auc_score(yt[vi], wg * lg[vi] + wx * lx[vi] + we * le[vi]))
                    if f_aucs:
                        # Gentle shrinkage toward (0.55, 0.30, 0.15) prevents small-n overfitting!
                        pen = 0.005 * ((wg - 0.55) ** 2 + (wx - 0.30) ** 2)
                        sc_v = float(np.mean(f_aucs)) - pen
                        if sc_v > best_sc:
                            best_sc = sc_v
                            best_w = (wg, wx, we)
        wg, wx, we = best_w
        weights_used.append(best_w)
        meta_va[:, t] = _sigmoid(wg * _logit(v4_va_prob[:, t]) + wx * _logit(xgb_va[:, t]) + we * _logit(et_va[:, t]))
        meta_te[:, t] = _sigmoid(wg * _logit(v4_te_prob[:, t]) + wx * _logit(xgb_te[:, t]) + we * _logit(et_te[:, t]))

    p_meta_gt_xgb, q_meta_gt_xgb = paired_bootstrap_p_bh_fdr(y_cls_all[te_idx], meta_te, xgb_te, n_boot=2000)

    cls_rows = []
    for t, ax in enumerate(V4_AXES_19):
        m = ~np.isnan(y_cls_all[te_idx, t])
        yt = y_cls_all[te_idx[m], t].astype(int)
        prev = float(yt.mean())
        a_gnn = float(roc_auc_score(yt, v4_te_prob[m, t]))
        a_xgb = float(roc_auc_score(yt, xgb_te[m, t]))
        a_et = float(roc_auc_score(yt, et_te[m, t]))
        a_meta = float(roc_auc_score(yt, meta_te[m, t]))
        pr_meta = float(average_precision_score(yt, meta_te[m, t]))
        cls_rows.append({
            "axis": ax,
            "test_n": int(len(yt)),
            "test_pos": int(yt.sum()),
            "prevalence": round(prev, 4),
            "v4_Deep_AUROC": round(a_gnn, 4),
            "Chiral_XGB_AUROC": round(a_xgb, 4),
            "Foundation_ET_AUROC": round(a_et, 4),
            "v4_Meta_AUROC": round(a_meta, 4),
            "delta_Meta_vs_XGB": round(a_meta - a_xgb, 4),
            "v4_Meta_PRAUC": round(pr_meta, 4),
            "PRAUC_enrichment": round(pr_meta / max(prev, 1e-6), 2),
            "w_deep_xgb_et": f"{weights_used[t][0]:.2f}/{weights_used[t][1]:.2f}/{weights_used[t][2]:.2f}",
            "p_Meta_gt_XGB": round(p_meta_gt_xgb[t], 4),
            "q_FDR_Meta_gt_XGB": round(q_meta_gt_xgb[t], 4),
        })
    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(v4_dir / "v4_19axis_meta_benchmark.csv", index=False)

    # =========================================================================
    # 2. Regression: Validation-Only Affine Tobit Recalibration + Foundation-Ridge/XGB Blend
    # =========================================================================
    cal_va_mu = np.zeros_like(v4_va_mu)
    cal_te_mu = np.zeros_like(v4_te_mu)
    reg_rows = []

    for t, ax in enumerate(V4_REG_AXES_18):
        m_tr = ~np.isnan(y_reg_all[tr_idx, t])
        m_va = ~np.isnan(y_reg_all[va_idx, t])
        m_te = ~np.isnan(y_reg_all[te_idx, t])
        m_te_inact = (y_cls_all[te_idx, t] == 0.0) & (~m_te)

        # Fit Ridge + XGBoost active regressors strictly on train actives
        y_tr_a = y_reg_all[tr_idx[m_tr], t]
        rdg = Ridge(alpha=50.0)
        rdg.fit(X_tab[tr_idx[m_tr]], y_tr_a)
        rdg_va = rdg.predict(X_tab[va_idx])
        rdg_te = rdg.predict(X_tab[te_idx])

        xreg = xgb.XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist", random_state=42 + t, n_jobs=8
        )
        xreg.fit(X_tab[tr_idx[m_tr]], y_tr_a, verbose=False)
        xreg_va = xreg.predict(X_tab[va_idx])
        xreg_te = xreg.predict(X_tab[te_idx])

        # Step 2a: Strictly validation-fitted affine recalibration ONLY when val actives >= 25 (prevents tiny-n slope variance on Cav1.2/VEGFR2/Ca2+!)
        if m_va.sum() >= 25:
            yv = y_reg_all[va_idx[m_va], t]
            mv = v4_va_mu[m_va, t]
            var_m = float(np.var(mv))
            if var_m > 1e-4:
                cov = float(np.cov(mv, yv)[0, 1])
                a_hat = float(np.clip(cov / (var_m + 0.15), 0.45, 1.35))
            else:
                a_hat = 1.0
            b_hat = float(np.mean(yv) - a_hat * np.mean(mv))
        else:
            a_hat, b_hat = 1.0, 0.0

        tob_va_cal = a_hat * v4_va_mu[:, t] + b_hat
        tob_te_cal = a_hat * v4_te_mu[:, t] + b_hat

        # Step 2b: Validation-selected convex blend of Affine-Tobit + Ridge + XGB-Reg (keep pure Tobit on tiny val < 15!)
        best_rw = (1.0, 0.0, 0.0) if m_va.sum() < 15 else (0.5, 0.25, 0.25)
        best_rmse = 1e9
        if m_va.sum() >= 15:
            yv = y_reg_all[va_idx[m_va], t]
            for wt in (0.3, 0.45, 0.6, 0.75, 0.9, 1.0):
                for wr in (0.0, 0.15, 0.3, 0.45):
                    wx = round(1.0 - wt - wr, 2)
                    if wx < 0.0:
                        continue
                    pv = wt * tob_va_cal[m_va] + wr * rdg_va[m_va] + wx * xreg_va[m_va]
                    rm = float(np.sqrt(mean_squared_error(yv, pv)))
                    if rm < best_rmse:
                        best_rmse = rm
                        best_rw = (wt, wr, wx)
        wt, wr, wx = best_rw
        cal_va_mu[:, t] = wt * tob_va_cal + wr * rdg_va + wx * xreg_va
        cal_te_mu[:, t] = wt * tob_te_cal + wr * rdg_te + wx * xreg_te

        ya = y_reg_all[te_idx[m_te], t]
        pa_tob_cal = tob_te_cal[m_te]
        pa_ens = cal_te_mu[m_te, t]

        r2_tob_raw = float(r2_score(ya, v4_te_mu[m_te, t])) if len(ya) >= 5 else np.nan
        r2_tob_cal = float(r2_score(ya, pa_tob_cal)) if len(ya) >= 5 else np.nan
        r2_ens = float(r2_score(ya, pa_ens)) if len(ya) >= 5 else np.nan
        rmse_ens = float(np.sqrt(mean_squared_error(ya, pa_ens))) if len(ya) >= 5 else np.nan
        mae_ens = float(mean_absolute_error(ya, pa_ens)) if len(ya) >= 5 else np.nan
        rho_ens = float(spearmanr(ya, pa_ens).statistic) if len(ya) >= 5 else np.nan
        m_both = m_te | m_te_inact
        c_auc = float(roc_auc_score(m_te[m_both].astype(int), v4_te_mu[m_both, t])) if (m_te.any() and m_te_inact.any()) else np.nan

        reg_rows.append({
            "axis": ax,
            "censor_bound_c_i": DEFAULT_CENSOR_BOUNDS_18[t],
            "test_active_n": int(len(ya)),
            "raw_Tobit_R2": round(r2_tob_raw, 4) if pd.notna(r2_tob_raw) else None,
            "affine_Tobit_R2": round(r2_tob_cal, 4) if pd.notna(r2_tob_cal) else None,
            "v4_Final_R2": round(r2_ens, 4) if pd.notna(r2_ens) else None,
            "v4_Final_RMSE": round(rmse_ens, 4) if pd.notna(rmse_ens) else None,
            "v4_Final_MAE": round(mae_ens, 4) if pd.notna(mae_ens) else None,
            "v4_Final_Spearman": round(rho_ens, 4) if pd.notna(rho_ens) else None,
            "tobit_mu_active_vs_cens_AUROC": round(c_auc, 4) if pd.notna(c_auc) else None,
            "affine_a_b": f"{a_hat:.2f}/{b_hat:+.2f}",
            "w_tobit_rdg_xgb": f"{wt:.2f}/{wr:.2f}/{wx:.2f}",
        })

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(v4_dir / "v4_18axis_recalibrated_regression_benchmark.csv", index=False)

    # Re-evaluate Tanimoto-Stratified Mondrian Conformal Coverage with recalibrated predictions + Tobit sigma!
    tan_va = compute_max_tanimoto(fp_all[va_idx], fp_all[tr_idx])
    tan_te = compute_max_tanimoto(fp_all[te_idx], fp_all[tr_idx])
    mondrian_cal = evaluate_mondrian_conformal_by_tanimoto(
        y_reg_all[va_idx], cal_va_mu, v4_va_sig, tan_va,
        y_reg_all[te_idx], cal_te_mu, v4_te_sig, tan_te,
    )
    pd.DataFrame(mondrian_cal).to_csv(v4_dir / "v4_mondrian_conformal_scaffold_recal.csv", index=False)

    summary = {
        "v4_Deep_mean_19_AUROC": round(float(cls_df["v4_Deep_AUROC"].mean()), 4),
        "Chiral_XGB_mean_19_AUROC": round(float(cls_df["Chiral_XGB_AUROC"].mean()), 4),
        "v4_Meta_mean_19_AUROC": round(float(cls_df["v4_Meta_AUROC"].mean()), 4),
        "v4_Meta_median_19_AUROC": round(float(cls_df["v4_Meta_AUROC"].median()), 4),
        "n_axes_Meta_gt_XGB": int((cls_df["delta_Meta_vs_XGB"] > 0).sum()),
        "n_axes_Meta_gt_XGB_p05": int((cls_df["p_Meta_gt_XGB"] < 0.05).sum()),
        "n_axes_Meta_gt_XGB_FDR05": int((cls_df["q_FDR_Meta_gt_XGB"] < 0.05).sum()),
        "n_axes_Meta_gt_XGB_FDR10": int((cls_df["q_FDR_Meta_gt_XGB"] < 0.10).sum()),
        "raw_Tobit_positive_R2": int((reg_df["raw_Tobit_R2"] > 0).sum()),
        "affine_Tobit_positive_R2": int((reg_df["affine_Tobit_R2"] > 0).sum()),
        "v4_Final_positive_R2": int((reg_df["v4_Final_R2"] > 0).sum()),
        "v4_Final_mean_18_R2": round(float(reg_df["v4_Final_R2"].mean()), 4),
        "v4_Final_median_18_R2": round(float(reg_df["v4_Final_R2"].median()), 4),
        "v4_Final_mean_Spearman": round(float(reg_df["v4_Final_Spearman"].mean()), 4),
        "mondrian_scaffold_recal": mondrian_cal,
    }
    (v4_dir / "v4_final_recalibrated_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ v4.0 RECALIBRATED META SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("\n--- 19-Axis Classification ---", flush=True)
    print(cls_df[["axis", "v4_Deep_AUROC", "Chiral_XGB_AUROC", "v4_Meta_AUROC", "delta_Meta_vs_XGB", "p_Meta_gt_XGB", "q_FDR_Meta_gt_XGB"]].to_string(index=False), flush=True)
    print("\n--- 18-Axis Regression ---", flush=True)
    print(reg_df[["axis", "raw_Tobit_R2", "affine_Tobit_R2", "v4_Final_R2", "v4_Final_MAE", "v4_Final_Spearman", "tobit_mu_active_vs_cens_AUROC"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
