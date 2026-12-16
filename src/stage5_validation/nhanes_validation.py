"""Stage 5A: NHANES Prospective CVD Mortality Validation & Mechanism-Axis Attribution Engine.

Implements Option B Step 4 & Adjustment 3 specifications:
1. Serum chemicals: direct molar hazard quotient HQ_{i,k} = C_serum_uM / C_free_uM (no extra IVIVE noise).
2. Urinary metabolites: primary model includes log(urinary creatinine) as covariate (O'Brien standard
   avoiding collider bias), alongside traditional creatinine-ratio sensitivity check.
3. CKD-EPI 2021 race-free eGFR calculation built-in for mandatory renal function adjustment.
4. Survey-weighted Cox proportional hazards regression (Breslow partial likelihood + robust sandwich SE)
   for Prospective CVD Mortality, ALWAYS paired with mandatory **2-Year Lag Sensitivity Analysis**
   (excluding deaths/events in first 24 months to block reverse causality).
5. Figure 4 Dual Focus (NO cross-matrix serum-parent vs. urinary-metabolite comparison):
   - Mechanism-axis attribution decomposition (non-negative WQS-style quantile weights across
     vascular_endothelial, mito_mmp, inflammation_fibrosis, er_stress_apoptosis, etc.).
   - Independent prospective predictive power of Urinary Metabolite Cardiotoxome Burden.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

logger = logging.getLogger(__name__)


def compute_ckdepi_2021_egfr(scr_mg_dl: np.ndarray, age: np.ndarray, is_female: np.ndarray) -> np.ndarray:
    """CKD-EPI 2021 race-free creatinine eGFR equation (mL/min/1.73 m^2)."""
    scr = np.maximum(np.asarray(scr_mg_dl, dtype=np.float64), 0.1)
    age_arr = np.asarray(age, dtype=np.float64)
    fem = np.asarray(is_female, dtype=bool)
    kappa = np.where(fem, 0.7, 0.9)
    alpha = np.where(fem, -0.241, -0.302)
    sex_mult = np.where(fem, 1.012, 1.0)
    ratio = scr / kappa
    egfr = 142.0 * (np.minimum(ratio, 1.0) ** alpha) * (np.maximum(ratio, 1.0) ** -1.200) * (0.9938 ** age_arr) * sex_mult
    return egfr


def compute_axis_burdens(
    exposure_df: pd.DataFrame,
    chemical_cfree_table: pd.DataFrame,
    matrix_type: str = "serum",
    creatinine_col: Optional[str] = None,
    use_creatinine_ratio: bool = False,
) -> pd.DataFrame:
    """Compute Concentration-Addition (CA) Hazard Quotient burdens per mechanistic axis and total score.

    Parameters
    ----------
    exposure_df : DataFrame
        Participant-level biomonitoring table with columns matching `chemical_cfree_table['biomarker_col']`
        (concentrations converted to uM for serum, or ng/mL / nmol/L for urine).
    chemical_cfree_table : DataFrame
        Columns: `biomarker_col`, `matrix` ('serum' or 'urine'), `axis`, `c_free_uM`.
    """
    sub_map = chemical_cfree_table[chemical_cfree_table["matrix"] == matrix_type].copy()
    axes = sorted(sub_map["axis"].unique().tolist())
    out = pd.DataFrame(index=exposure_df.index)

    for ax in axes:
        ax_chems = sub_map[sub_map["axis"] == ax]
        hq_sum = np.zeros(len(exposure_df), dtype=np.float64)
        valid_any = np.zeros(len(exposure_df), dtype=bool)
        for _, r in ax_chems.iterrows():
            col = str(r["biomarker_col"])
            c_free = float(r["c_free_uM"])
            if col not in exposure_df.columns or not np.isfinite(c_free) or c_free <= 0:
                continue
            conc = exposure_df[col].astype(float).values.copy()
            if matrix_type == "urine" and use_creatinine_ratio and creatinine_col and creatinine_col in exposure_df.columns:
                cr = np.maximum(exposure_df[creatinine_col].astype(float).values, 1.0)
                conc = conc / (cr / 100.0)
            m = np.isfinite(conc) & (conc >= 0)
            hq_sum[m] += conc[m] / c_free
            valid_any |= m
        # Log1p-transformed standardized axis burden for stable Cox modeling
        out[f"burden_{matrix_type}_{ax}"] = np.where(valid_any, np.log1p(hq_sum), np.nan)

    burden_cols = [c for c in out.columns if c.startswith(f"burden_{matrix_type}_")]
    if burden_cols:
        # Total Cardiotoxome Burden Score (sum of log1p axis burdens, z-scored per SD)
        raw_total = out[burden_cols].sum(axis=1, min_count=1)
        std = float(raw_total.std())
        out[f"total_{matrix_type}_burden_z"] = (raw_total - float(raw_total.mean())) / (std if std > 1e-8 else 1.0)
    return out


def fit_weighted_cox_ph(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    covariates: List[str],
    weight_col: Optional[str] = None,
) -> Dict:
    """Fit survey-weighted Cox Proportional Hazards model via Breslow partial log-likelihood
    with robust sandwich standard errors (zero external survival-package dependency).
    """
    use_cols = [time_col, event_col] + covariates + ([weight_col] if weight_col else [])
    sub = df[use_cols].dropna().copy()
    sub = sub[sub[time_col] > 0].sort_values(time_col, ascending=True).reset_index(drop=True)
    n = len(sub)
    p = len(covariates)
    if n < p + 15 or int(sub[event_col].sum()) < 5:
        return {"converged": False, "n": n, "n_events": int(sub[event_col].sum())}

    t = sub[time_col].astype(float).values
    e = sub[event_col].astype(float).values
    x_raw = sub[covariates].astype(float).values
    # Standardize covariates internally for Newton stability, then unscale back to original units
    x_mean = x_raw.mean(axis=0)
    x_std = np.where(x_raw.std(axis=0) > 1e-8, x_raw.std(axis=0), 1.0)
    x = (x_raw - x_mean) / x_std

    if weight_col:
        w = sub[weight_col].astype(float).values
        w = w / np.mean(w)  # normalize survey weights to mean 1
    else:
        w = np.ones(n, dtype=np.float64)

    def _neg_loglik_and_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        eta = np.clip(x @ beta, -30.0, 30.0)
        exp_eta = np.exp(eta) * w
        # Reverse cumulative sums (sorted ascending by time -> risk set for i is j >= i)
        s0 = np.cumsum(exp_eta[::-1])[::-1]
        s1 = np.cumsum((x * exp_eta[:, None])[::-1], axis=0)[::-1]
        # Handle ties via Breslow approximation: share risk set at earliest index of each tie
        _, first_idx = np.unique(t, return_index=True)
        tie_map = np.searchsorted(t[first_idx], t)
        s0_t = s0[first_idx[tie_map]]
        s1_t = s1[first_idx[tie_map]]

        ev = e > 0.5
        ll = float(np.sum(w[ev] * (eta[ev] - np.log(np.maximum(s0_t[ev], 1e-12)))))
        grad = np.sum(w[ev, None] * (x[ev] - s1_t[ev] / np.maximum(s0_t[ev, None], 1e-12)), axis=0)
        # Mild L2 ridge (1e-4) for collinearity stability
        ll -= 0.5 * 1e-4 * float(np.dot(beta, beta))
        grad -= 1e-4 * beta
        return -ll, -grad

    opt = minimize(_neg_loglik_and_grad, np.zeros(p), jac=True, method="BFGS")
    beta_std = opt.x

    # Compute information matrix & robust score residuals for sandwich SEs
    eta = np.clip(x @ beta_std, -30.0, 30.0)
    exp_eta = np.exp(eta) * w
    s0 = np.cumsum(exp_eta[::-1])[::-1]
    s1 = np.cumsum((x * exp_eta[:, None])[::-1], axis=0)[::-1]
    _, first_idx = np.unique(t, return_index=True)
    tie_map = np.searchsorted(t[first_idx], t)
    s0_t = np.maximum(s0[first_idx[tie_map]], 1e-12)
    s1_t = s1[first_idx[tie_map]]
    x_bar = s1_t / s0_t[:, None]

    # Fisher Information H
    H = np.eye(p) * 1e-4
    ev_idx = np.where(e > 0.5)[0]
    for i in ev_idx:
        # Risk set at t[i]
        r0 = first_idx[tie_map[i]]
        wi_r = exp_eta[r0:] / s0_t[i]
        diff = x[r0:] - x_bar[i]
        H += w[i] * ((diff * wi_r[:, None]).T @ diff)

    H_inv = np.linalg.pinv(H)
    # Approximate robust score covariance (Lin-Wei)
    scores = np.zeros((n, p), dtype=np.float64)
    scores[ev_idx] += w[ev_idx, None] * (x[ev_idx] - x_bar[ev_idx])
    V_robust = H_inv @ (scores.T @ scores) @ H_inv
    se_std = np.sqrt(np.maximum(np.diag(V_robust), 1e-12))

    # Transform coefficients back to original covariate scale
    beta = beta_std / x_std
    se = se_std / x_std

    coef_table = {}
    for j, name in enumerate(covariates):
        z = float(beta[j] / se[j])
        pval = float(2.0 * (1.0 - norm.cdf(abs(z))))
        hr = float(np.exp(beta[j]))
        ci_lo = float(np.exp(beta[j] - 1.96 * se[j]))
        ci_hi = float(np.exp(beta[j] + 1.96 * se[j]))
        coef_table[name] = {
            "beta": round(float(beta[j]), 4),
            "se": round(float(se[j]), 4),
            "HR": round(hr, 4),
            "CI_95_low": round(ci_lo, 4),
            "CI_95_high": round(ci_hi, 4),
            "p_value": float(f"{pval:.3e}"),
        }

    return {
        "converged": bool(opt.success),
        "n": int(n),
        "n_events": int(e.sum()),
        "coefficients": coef_table,
    }


def decompose_axis_wqs_weights(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    axis_burden_cols: List[str],
    base_covariates: List[str],
    weight_col: Optional[str] = None,
) -> Dict[str, float]:
    """Non-negative WQS-style mechanistic axis attribution weights via simplex-constrained Cox fit.

    Returns normalized non-negative weights summing to 1.0 showing each axis's relative contribution
    to prospective CVD mortality (e.g., vascular_endothelial vs mito_mmp vs inflammation_fibrosis).
    """
    use_cols = [time_col, event_col] + axis_burden_cols + base_covariates + ([weight_col] if weight_col else [])
    sub = df[use_cols].dropna().copy()
    if len(sub) < 50 or int(sub[event_col].sum()) < 10:
        return {}

    # Convert each axis burden to quartiles (0, 1, 2, 3) following standard WQS regression
    q_mat = np.zeros((len(sub), len(axis_burden_cols)), dtype=np.float64)
    for j, c in enumerate(axis_burden_cols):
        ranks = sub[c].rank(method="average")
        q_mat[:, j] = np.floor(4.0 * (ranks - 1e-6) / len(sub))

    # Fit individual axis Cox effects adjusted for base covariates, then project positive risk effects onto simplex
    pos_effects = np.zeros(len(axis_burden_cols), dtype=np.float64)
    for j, c in enumerate(axis_burden_cols):
        tmp = sub.copy()
        tmp["_q_axis"] = q_mat[:, j]
        res = fit_weighted_cox_ph(tmp, time_col, event_col, ["_q_axis"] + base_covariates, weight_col=weight_col)
        if res.get("converged") and "_q_axis" in res["coefficients"]:
            pos_effects[j] = max(res["coefficients"]["_q_axis"]["beta"], 0.0)

    total = float(pos_effects.sum())
    if total <= 1e-8:
        return {c: round(1.0 / len(axis_burden_cols), 4) for c in axis_burden_cols}
    return {c: round(float(pos_effects[j] / total), 4) for j, c in enumerate(axis_burden_cols)}


def run_nhanes_prospective_validation(
    cohort_df: pd.DataFrame,
    axis_burden_cols: List[str],
    total_burden_col: str,
    base_covariates: List[str],
    output_dir: Path,
    time_col: str = "permth_exm",
    event_col: str = "cvd_death",
    weight_col: Optional[str] = "survey_weight",
    lag_months: float = 24.0,
    tag: str = "serum",
) -> Dict:
    """Run full NHANES primary + 2-year Lag sensitivity Cox models + WQS axis attribution."""
    output_dir.mkdir(parents=True, exist_ok=True)
    primary = fit_weighted_cox_ph(
        cohort_df, time_col, event_col, [total_burden_col] + base_covariates, weight_col=weight_col
    )
    lag_df = cohort_df[cohort_df[time_col] >= lag_months].copy()
    lag_2yr = fit_weighted_cox_ph(
        lag_df, time_col, event_col, [total_burden_col] + base_covariates, weight_col=weight_col
    )
    axis_weights = decompose_axis_wqs_weights(
        cohort_df, time_col, event_col, axis_burden_cols, base_covariates, weight_col=weight_col
    )
    report = {
        "matrix_cohort": tag,
        "primary_prospective_cox": primary,
        "sensitivity_lag_2yr_cox": lag_2yr,
        "wqs_axis_attribution_weights": axis_weights,
    }
    (output_dir / f"nhanes_prospective_report_{tag}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved NHANES prospective validation report (%s).", tag)
    return report
