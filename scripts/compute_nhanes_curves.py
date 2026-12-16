"""Compute real NHANES 2005-2016 Survey-Weighted Kaplan-Meier Cumulative Mortality Curves (Q1 vs Q4)
and Quartile/Quintile + Smooth Dose-Response Hazard Ratios for Figure 5b-c.

Runs directly on `/root/cardiotoxome/outputs/stage5_nhanes_real/nhanes_2005_2016_adult_cohort.csv`
using the exact same subsample definitions and covariates as `run_stage5_nhanes_subsamples.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_stage5_nhanes_subsamples import SUBSAMPLES, _add_cycle_and_race_dummies, _build_subsample_burdens
from src.stage5_validation.nhanes_validation import fit_weighted_cox_ph


def weighted_km_curve(time_mo: np.ndarray, event: np.ndarray, weights: np.ndarray, max_months: int = 168) -> dict:
    """Compute survey-weighted Kaplan-Meier cumulative incidence (1 - S(t)) on 6-month grid."""
    order = np.argsort(time_mo)
    t = time_mo[order]
    e = event[order]
    w = weights[order]

    grid = list(range(0, max_months + 1, 6))
    surv = 1.0
    cum_inc = []
    # Exact step-wise weighted KM at unique event times
    ev_times = np.unique(t[e == 1])
    surv_at_t = [(0.0, 1.0)]
    for et in ev_times:
        if et > max_months:
            break
        at_risk_w = float(w[t >= et].sum())
        d_w = float(w[(t == et) & (e == 1)].sum())
        if at_risk_w > 0:
            surv *= max(0.0, 1.0 - d_w / at_risk_w)
        surv_at_t.append((float(et), surv))

    idx = 0
    for g in grid:
        while idx + 1 < len(surv_at_t) and surv_at_t[idx + 1][0] <= g:
            idx += 1
        cum_inc.append(round((1.0 - surv_at_t[idx][1]) * 100.0, 3))
    return {"months": grid, "years": [round(m / 12.0, 2) for m in grid], "cum_mortality_pct": cum_inc}


def compute_quintile_dose_response(df: pd.DataFrame, exposure_col: str, event_col: str, covs: list[str]) -> list[dict]:
    """Compute fully adjusted weighted Cox HR across exposure quintiles (Q1 = reference 1.0)."""
    sub = df.dropna(subset=[exposure_col, event_col, "followup_months", "sample_weight"]).copy()
    sub["q_bin"] = pd.qcut(sub[exposure_col], q=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
    pts = []
    for q in sorted(sub["q_bin"].unique()):
        med_x = float(sub.loc[sub["q_bin"] == q, exposure_col].median())
        if q == 1:
            pts.append({"quintile": 1, "median_x": round(med_x, 3), "HR": 1.0, "CI_low": 1.0, "CI_high": 1.0, "p": 1.0})
            continue
        pair = sub[sub["q_bin"].isin([1, q])].copy()
        pair["is_q"] = (pair["q_bin"] == q).astype(float)
        res = fit_weighted_cox_ph(
            pair,
            exposure_col="is_q",
            covariates=covs,
            time_col="followup_months",
            event_col=event_col,
            weight_col="sample_weight",
        )
        pts.append(
            {
                "quintile": int(q),
                "median_x": round(med_x, 3),
                "HR": round(float(res["HR"]), 4),
                "CI_low": round(float(res["CI_95_low"]), 4),
                "CI_high": round(float(res["CI_95_high"]), 4),
                "p": float(res["p_value"]),
            }
        )
    return pts


def main() -> None:
    nhanes_dir = REPO_ROOT / "outputs" / "stage5_nhanes_real"
    adults = pd.read_csv(nhanes_dir / "nhanes_2005_2016_adult_cohort.csv", low_memory=False)
    adults, demo_extra_covs = _add_cycle_and_race_dummies(adults)
    cfree = pd.read_csv(nhanes_dir / "nhanes_biomarker_cfree_predictions.csv")

    out = {}
    for name in ["urine_oh_pahs", "urine_phthalates"]:
        spec = SUBSAMPLES[name]
        sub, _ = _build_subsample_burdens(adults, spec["cols"], cfree)
        active_demo = [c for c in demo_extra_covs if c in sub.columns and sub[c].nunique() > 1]
        covs = ["age", "is_female", "bmi", "ever_smoker", "pir", "egfr", "log_creatinine"] + active_demo

        # Weighted KM by quartile Q1 vs Q2-Q3 vs Q4 (All-cause & CVD)
        q25, q75 = np.nanpercentile(sub["cardiotoxome_burden_z"], [25, 75])
        q1_df = sub[sub["cardiotoxome_burden_z"] <= q25]
        q23_df = sub[(sub["cardiotoxome_burden_z"] > q25) & (sub["cardiotoxome_burden_z"] < q75)]
        q4_df = sub[sub["cardiotoxome_burden_z"] >= q75]

        entry = {
            "n_participants": int(len(sub)),
            "km_allcause_q1": weighted_km_curve(q1_df["followup_months"].values, q1_df["allcause_death"].values, q1_df["sample_weight"].values),
            "km_allcause_q23": weighted_km_curve(q23_df["followup_months"].values, q23_df["allcause_death"].values, q23_df["sample_weight"].values),
            "km_allcause_q4": weighted_km_curve(q4_df["followup_months"].values, q4_df["allcause_death"].values, q4_df["sample_weight"].values),
            "km_cvd_q1": weighted_km_curve(q1_df["followup_months"].values, q1_df["cvd_death"].values, q1_df["sample_weight"].values),
            "km_cvd_q4": weighted_km_curve(q4_df["followup_months"].values, q4_df["cvd_death"].values, q4_df["sample_weight"].values),
            "dose_response_allcause_quintiles": compute_quintile_dose_response(sub, "cardiotoxome_burden_z", "allcause_death", covs),
            "dose_response_cvd_quintiles": compute_quintile_dose_response(sub, "cardiotoxome_burden_z", "cvd_death", covs),
        }
        if name == "urine_oh_pahs" and "URX_2OHFLU" in sub.columns:
            sub["log_2ohflu"] = np.log10(np.maximum(sub["URX_2OHFLU"].astype(float), 1e-3))
            entry["dose_response_2ohflu_cvd_quintiles"] = compute_quintile_dose_response(sub, "log_2ohflu", "cvd_death", covs)
        out[name] = entry

    out_path = nhanes_dir / "nhanes_survival_and_dose_response.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved real NHANES KM & dose-response curves -> {out_path}")


if __name__ == "__main__":
    main()
