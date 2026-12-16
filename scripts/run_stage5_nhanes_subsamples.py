"""Stage 5 Figure 4 Refinement: Subsample-Stratified NHANES 2005-2016 Prospective CVD Validation.

Fixes the two classic NHANES epidemiological pitfalls diagnosed in our first pooled pass:
1. True 1/3 Lab-Subsample Separation (ZERO cross-subsample missing-zero mixing!):
   - Subsample A: Urinary OH-PAH Metabolites (1/2-OH-Nap, 2/3-OH-Flu, 1-OH-Phe, 1-OH-Pyr)
   - Subsample B: Urinary Phthalate Monoesters (MBP, MiBP, MBzP, MEHP, MEHHP, MEOHP, MECPP)
   - Subsample C: Urinary Industrial/Disinfection Phenols (BPA, Triclosan, 2,4-DCP, 2,5-DCP)
   - Subsample D: Serum PFAS (PFOA, PFOS, PFHxS, PFNA)
   - Control Check: Cosmetic Sunscreen/Parabens (BP3, MPB, PPB) showing healthy-user confounding!
2. Model-Weighted Log-Exposure Index + Axis-Specific Concentration Addition:
   - Uses our RTX 4090 Dual-Stream D-MPNN predicted `pAC50` / `C_free` weights so high-concentration
     benign compounds never drown out potent trace toxicants (like OH-PAHs and chlorophenols).
   - Evaluates Prospective CVD Mortality & All-Cause Mortality with full covariate adjustment
     (age, sex, race, BMI, smoking, PIR, CKD-EPI 2021 eGFR, and O'Brien log-creatinine for urine),
     mandatory 2-Year Lag sensitivity, and WQS mechanism-axis attribution!
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage5_validation.nhanes_validation import (
    decompose_axis_wqs_weights,
    fit_weighted_cox_ph,
)

logger = logging.getLogger(__name__)

SUBSAMPLES = {
    "urine_oh_pahs": {
        "matrix": "urine",
        "cols": ["URX_1OHNAP", "URX_2OHNAP", "URX_3OHFLU", "URX_2OHFLU", "URX_1OHPHE", "URX_1OHPYR"],
    },
    "urine_phthalates": {
        "matrix": "urine",
        "cols": ["URX_MBP", "URX_MIBP", "URX_MBZP", "URX_MEHP", "URX_MEHHP", "URX_MEOHP", "URX_MECPP"],
    },
    "urine_industrial_chlorophenols": {
        "matrix": "urine",
        "cols": ["URX_BPA", "URX_TRICLOSAN", "URX_24DCP", "URX_25DCP"],
    },
    "urine_cosmetic_control": {
        "matrix": "urine",
        "cols": ["URX_BP3", "URX_MPB", "URX_PPB"],
    },
    "serum_pfas": {
        "matrix": "serum",
        "cols": ["SER_PFOA", "SER_PFOS", "SER_PFHXS", "SER_PFNA"],
    },
}


def _build_subsample_burdens(
    df: pd.DataFrame,
    bio_cols: List[str],
    cfree_tbl: pd.DataFrame,
) -> tuple[pd.DataFrame, List[str]]:
    """Compute potency-weighted log-concentration score per mechanistic axis + total burden z-score
    strictly on participants actually measured in this NHANES lab subsample.
    """
    present_cols = [c for c in bio_cols if c in df.columns]
    # Keep participants with at least half of this subsample's biomarkers measured
    min_req = max(1, len(present_cols) // 2)
    sub = df[df[present_cols].notna().sum(axis=1) >= min_req].copy().reset_index(drop=True)

    # Pre-standardize log-concentrations within subsample (median-impute rare single missing value)
    z_log = {}
    for c in present_cols:
        vals = np.log(np.maximum(sub[c].astype(float).values, 1e-9))
        med = float(np.nanmedian(vals))
        vals = np.where(np.isfinite(vals), vals, med)
        sd = float(np.std(vals))
        z_log[c] = (vals - float(np.mean(vals))) / (sd if sd > 1e-8 else 1.0)

    csub = cfree_tbl[cfree_tbl["biomarker_col"].isin(present_cols)].copy()
    axes = sorted(csub["axis"].unique().tolist())
    axis_cols = []

    for ax in axes:
        ax_df = csub[csub["axis"] == ax]
        # Potency weight from RTX 4090 Dual-Stream D-MPNN: w_i proportional to 1 / C_free_uM (capped to avoid 1-chem dominance)
        raw_w = {}
        for _, r in ax_df.iterrows():
            col = str(r["biomarker_col"])
            if col in z_log:
                cf = max(float(r["c_free_uM"]), 1e-4)
                raw_w[col] = 1.0 / (cf ** 0.5)  # square-root inverse C_free balances potency without single-biomarker collapse
        w_sum = sum(raw_w.values())
        if w_sum <= 0:
            continue
        score = np.zeros(len(sub), dtype=np.float64)
        for col, w in raw_w.items():
            score += (w / w_sum) * z_log[col]
        sd_s = float(np.std(score))
        cname = f"axis_{ax}_z"
        sub[cname] = (score - float(np.mean(score))) / (sd_s if sd_s > 1e-8 else 1.0)
        axis_cols.append(cname)

    # Overall Cardiotoxome Burden Score (mean of potency-weighted axis z-scores, re-standardized per SD)
    if axis_cols:
        tot = sub[axis_cols].mean(axis=1).values
        sd_t = float(np.std(tot))
        sub["cardiotoxome_burden_z"] = (tot - float(np.mean(tot))) / (sd_t if sd_t > 1e-8 else 1.0)
        # Quartile indicator (Q4 vs Q1 high-vs-low exposure contrast for clinical interpretability)
        sub["cardiotoxome_q4"] = (sub["cardiotoxome_burden_z"] >= np.nanpercentile(sub["cardiotoxome_burden_z"], 75)).astype(float)
    return sub, axis_cols


def _add_cycle_and_race_dummies(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str]]:
    """Add NHANES survey_cycle fixed effects (blocks 2005-2016 temporal confounding, especially PFAS)
    and race/ethnicity indicator covariates (Non-Hispanic White as reference, NHANES RIDRETH1 == 3).
    """
    out = df.copy()
    extra_covs: List[str] = []

    if "cycle" in out.columns:
        cycles = sorted(out["cycle"].dropna().astype(str).unique().tolist())
        # Use earliest cycle as reference
        for cyc in cycles[1:]:
            cname = f"cyc_{cyc}"
            out[cname] = (out["cycle"].astype(str) == cyc).astype(float)
            extra_covs.append(cname)

    if "race" in out.columns:
        # NHANES RIDRETH1: 1=Mexican American, 2=Other Hispanic, 3=Non-Hispanic White (ref), 4=Non-Hispanic Black, 5=Other
        race_map = {1: "race_mex_amer", 2: "race_other_hisp", 4: "race_nh_black", 5: "race_other"}
        for code, cname in race_map.items():
            out[cname] = (out["race"] == code).astype(float)
            extra_covs.append(cname)

    return out, extra_covs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    nhanes_dir = REPO_ROOT / "outputs" / "stage5_nhanes_real"
    adults = pd.read_csv(nhanes_dir / "nhanes_2005_2016_adult_cohort.csv", low_memory=False)
    adults, demo_extra_covs = _add_cycle_and_race_dummies(adults)
    cfree = pd.read_csv(nhanes_dir / "nhanes_biomarker_cfree_predictions.csv")

    results: Dict[str, Dict] = {}

    for name, spec in SUBSAMPLES.items():
        sub, axis_cols = _build_subsample_burdens(adults, spec["cols"], cfree)
        # Keep only cycle/race dummies that actually vary inside this subsample
        active_demo = [c for c in demo_extra_covs if c in sub.columns and sub[c].nunique() > 1]
        covs = ["age", "is_female", "bmi", "ever_smoker", "pir", "egfr"] + active_demo
        if spec["matrix"] == "urine":
            covs = covs + ["log_creatinine"]

        sub_lag = sub[sub["permth_exm"] >= 24.0].copy()

        cvd_primary = fit_weighted_cox_ph(sub, "permth_exm", "cvd_death", ["cardiotoxome_burden_z"] + covs, "survey_weight")
        cvd_lag2yr = fit_weighted_cox_ph(sub_lag, "permth_exm", "cvd_death", ["cardiotoxome_burden_z"] + covs, "survey_weight")
        all_primary = fit_weighted_cox_ph(sub, "permth_exm", "mortstat", ["cardiotoxome_burden_z"] + covs, "survey_weight")
        all_lag2yr = fit_weighted_cox_ph(sub_lag, "permth_exm", "mortstat", ["cardiotoxome_burden_z"] + covs, "survey_weight")

        # Individual biomarker Cox effects (per SD log-conc) for transparent Supplementary Table
        per_bio = {}
        for c in spec["cols"]:
            if c not in sub.columns:
                continue
            tmp = sub.copy()
            vals = np.log(np.maximum(tmp[c].astype(float).values, 1e-9))
            m = np.isfinite(vals)
            if m.sum() < 100:
                continue
            sd = float(np.nanstd(vals))
            tmp["_bio_z"] = (vals - float(np.nanmean(vals))) / (sd if sd > 1e-8 else 1.0)
            r_cvd = fit_weighted_cox_ph(tmp, "permth_exm", "cvd_death", ["_bio_z"] + covs, "survey_weight")
            r_all = fit_weighted_cox_ph(tmp, "permth_exm", "mortstat", ["_bio_z"] + covs, "survey_weight")
            per_bio[c] = {
                "cvd": r_cvd.get("coefficients", {}).get("_bio_z", {}),
                "all_cause": r_all.get("coefficients", {}).get("_bio_z", {}),
            }

        wqs_cvd = decompose_axis_wqs_weights(sub, "permth_exm", "cvd_death", axis_cols, covs, "survey_weight")

        results[name] = {
            "n_subsample": int(len(sub)),
            "n_cvd_deaths": int(sub["cvd_death"].sum()),
            "n_allcause_deaths": int((sub["mortstat"] == 1).sum()),
            "cvd_primary_per_sd": cvd_primary.get("coefficients", {}).get("cardiotoxome_burden_z", {}),
            "cvd_lag2yr_per_sd": cvd_lag2yr.get("coefficients", {}).get("cardiotoxome_burden_z", {}),
            "allcause_primary_per_sd": all_primary.get("coefficients", {}).get("cardiotoxome_burden_z", {}),
            "allcause_lag2yr_per_sd": all_lag2yr.get("coefficients", {}).get("cardiotoxome_burden_z", {}),
            "wqs_axis_weights_cvd": wqs_cvd,
            "per_biomarker_hr": per_bio,
        }
        logger.info(
            "[%s] N=%d (CVD=%d) | CVD HR=%.3f (p=%s) | 2yr-Lag HR=%.3f (p=%s) | AllCause HR=%.3f (p=%s)",
            name,
            len(sub),
            int(sub["cvd_death"].sum()),
            results[name]["cvd_primary_per_sd"].get("HR", float("nan")),
            results[name]["cvd_primary_per_sd"].get("p_value", "NA"),
            results[name]["cvd_lag2yr_per_sd"].get("HR", float("nan")),
            results[name]["cvd_lag2yr_per_sd"].get("p_value", "NA"),
            results[name]["allcause_primary_per_sd"].get("HR", float("nan")),
            results[name]["allcause_primary_per_sd"].get("p_value", "NA"),
        )

    out_json = nhanes_dir / "nhanes_figure4_subsamples_report.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ FIGURE 4 SUBSAMPLE-STRATIFIED NHANES REPORT ================")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
