"""Reviewer Defense #1: CDC NHANES 2001-2018 Smoking / Objective Serum Cotinine
Sensitivity Analysis + VanderWeele & Ding (2017) E-Value Confounding Robustness.

Downloads official CDC NHANES Serum Cotinine (`LBXCOT`, ng/mL) XPT files across all 9 cycles
(2001-2018), merges with the N=50,201 adult cohort, and tests whether OH-PAH CardioExposome
burden & 2-OH-Fluorene remain robust predictors of:
  1. Prospective CVD Mortality & All-Cause Mortality (including 2-Year Lag)
  2. Subclinical Cardiac Injury (NT-proBNP, CRP/hs-CRP, Non-HDL Cholesterol)
across:
  - Full Cohort adjusted for continuous log10(Serum Cotinine)
  - Objective Biochemical Non-Smokers (Serum Cotinine < 10 ng/mL)
  - Strict Biochemical Non-Smokers (Serum Cotinine < 3 ng/mL, Benowitz 2009)
  - Double-Screened Never-Smokers (Self-reported Never-Smoker AND Serum Cotinine < 10 ng/mL)
and computes exact VanderWeele & Ding E-values for point estimates and 95% CI lower bounds.
"""

from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy import stats

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage5_validation.nhanes_validation import fit_weighted_cox_ph

CDC_XPT_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
COT_MANIFEST = [
    ("2001_2002", "2001", "L06_B.xpt"),
    ("2003_2004", "2003", "L06COT_C.xpt"),
    ("2005_2006", "2005", "COT_D.xpt"),
    ("2007_2008", "2007", "COTNAL_E.xpt"),
    ("2009_2010", "2009", "COTNAL_F.xpt"),
    ("2011_2012", "2011", "COTNAL_G.xpt"),
    ("2013_2014", "2013", "COT_H.xpt"),
    ("2015_2016", "2015", "COT_I.xpt"),
    ("2017_2018", "2017", "COT_J.xpt"),
]

OH_PAH_COLS = ["URX_1OHNAP", "URX_2OHNAP", "URX_3OHFLU", "URX_2OHFLU", "URX_1OHPHE", "URX_1OHPYR"]


def download_cotinine(raw_dir: Path) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}

    def _dl(item):
        cyc, yr, fn = item
        dst = raw_dir / f"{cyc}_{fn}"
        if not (dst.exists() and dst.stat().st_size > 200):
            url = f"{CDC_XPT_BASE}/{yr}/DataFiles/{fn}"
            for ver in (True, False):
                try:
                    r = requests.get(url, headers=headers, timeout=60, verify=ver)
                    if r.status_code == 200 and len(r.content) > 200:
                        dst.write_bytes(r.content)
                        break
                except Exception:
                    continue
        if dst.exists() and dst.stat().st_size > 200:
            df = pd.read_sas(dst, format="xport")
            df.columns = [c.decode() if isinstance(c, bytes) else str(c) for c in df.columns]
            cot_col = next((c for c in ["LBXCOT", "LBDCOT"] if c in df.columns), None)
            if cot_col and "SEQN" in df.columns:
                out = df[["SEQN", cot_col]].rename(columns={cot_col: "serum_cotinine_ngmL"})
                out["SEQN"] = pd.to_numeric(out["SEQN"], errors="coerce")
                out["serum_cotinine_ngmL"] = pd.to_numeric(out["serum_cotinine_ngmL"], errors="coerce")
                return cyc, out.dropna(subset=["SEQN", "serum_cotinine_ngmL"])
        return cyc, pd.DataFrame(columns=["SEQN", "serum_cotinine_ngmL"])

    frames = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_dl, it) for it in COT_MANIFEST]
        for f in as_completed(futs):
            cyc, sub = f.result()
            print(f"  Cotinine {cyc}: n={len(sub)}", flush=True)
            if len(sub):
                frames.append(sub)
    if not frames:
        return pd.DataFrame(columns=["SEQN", "serum_cotinine_ngmL"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("SEQN")


def vanderweele_evalue(hr: float, ci_lo: float) -> Dict[str, float]:
    """Exact VanderWeele & Ding (2017, Ann Intern Med) E-value for Hazard Ratio (rare outcome approx)."""
    def _ev(rr: float) -> float:
        if not np.isfinite(rr) or rr <= 1.0:
            return 1.0
        return float(rr + np.sqrt(rr * (rr - 1.0)))

    rr = hr if hr >= 1.0 else 1.0 / max(hr, 1e-6)
    rr_lo = ci_lo if hr >= 1.0 else (1.0 / max(ci_lo, 1e-6))
    return {
        "e_value_point": round(_ev(rr), 3),
        "e_value_ci_lower": round(_ev(rr_lo) if ci_lo > 1.0 else 1.0, 3),
    }


def _wls_beta(df: pd.DataFrame, x_col: str, y_col: str, covs: List[str], log_y: bool = True) -> Optional[Dict]:
    cols = [x_col, y_col, "sample_weight"] + covs
    sub = df[cols].dropna().copy()
    sub = sub[sub["sample_weight"] > 0]
    if log_y:
        sub = sub[sub[y_col] > 0]
    if len(sub) < 80:
        return None
    y = np.log(sub[y_col].values) if log_y else sub[y_col].values.astype(float)
    X_list = [np.ones(len(sub)), sub[x_col].values.astype(float)]
    for c in covs:
        v = sub[c].values.astype(float)
        if np.std(v) > 1e-8:
            X_list.append((v - np.mean(v)) / np.std(v))
    X = np.column_stack(X_list)
    w = sub["sample_weight"].values.astype(float)
    w = w / np.mean(w)
    Xw = X * w[:, None]
    try:
        beta = np.linalg.lstsq(Xw.T @ X, Xw.T @ y, rcond=None)[0]
        resid = y - X @ beta
        # HC0 sandwich variance for survey weights
        meat = (X * (w * resid)[:, None]).T @ (X * (w * resid)[:, None])
        bread_inv = np.linalg.pinv(Xw.T @ X)
        cov_b = bread_inv @ meat @ bread_inv
        se = float(np.sqrt(max(cov_b[1, 1], 1e-12)))
        b1 = float(beta[1])
        z = b1 / se
        p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        out = {"n": int(len(sub)), "beta": round(b1, 4), "se": round(se, 4), "p": float(f"{p:.4g}")}
        if log_y:
            out["pct_change_per_sd"] = round(float((np.exp(b1) - 1.0) * 100.0), 2)
            out["pct_ci_lo"] = round(float((np.exp(b1 - 1.96 * se) - 1.0) * 100.0), 2)
            out["pct_ci_hi"] = round(float((np.exp(b1 + 1.96 * se) - 1.0) * 100.0), 2)
        return out
    except Exception:
        return None


def _cox_run(df: pd.DataFrame, x_col: str, event_col: str, covs: List[str], lag_months: float = 0.0) -> Optional[Dict]:
    cols = [x_col, event_col, "followup_months", "sample_weight"] + covs
    sub = df[cols].dropna().copy()
    sub = sub[(sub["sample_weight"] > 0) & (sub["followup_months"] > lag_months)]
    if lag_months > 0:
        sub["followup_months"] = sub["followup_months"] - lag_months
    if len(sub) < 100 or sub[event_col].sum() < 15:
        return None
    active_covs = [c for c in covs if c != x_col and sub[c].nunique(dropna=True) > 1 and sub[c].std() > 1e-8]
    try:
        res = fit_weighted_cox_ph(
            df=sub,
            time_col="followup_months",
            event_col=event_col,
            covariates=[x_col] + active_covs,
            weight_col="sample_weight",
        )
        coef = res.get("coefficients", {}).get(x_col)
        if not coef:
            return None
        hr = float(coef.get("hr", coef.get("HR", np.nan)))
        lo = float(coef.get("ci_low", coef.get("ci95_low", coef.get("ci_lower", np.nan))))
        hi = float(coef.get("ci_high", coef.get("ci95_high", coef.get("ci_upper", np.nan))))
        pv = float(coef.get("p_value", coef.get("p", np.nan)))
        ev = vanderweele_evalue(hr, lo)
        return {
            "n": int(res.get("n", len(sub))),
            "events": int(res.get("events", sub[event_col].sum())),
            "hr": round(hr, 4),
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
            "p": float(f"{pv:.4g}"),
            **ev,
        }
    except Exception as ex:
        return {"error": str(ex)}


def main() -> None:
    print("=== Defense #1: NHANES Smoking / Serum Cotinine Sensitivity & E-Value Audit ===", flush=True)
    cohort_path = REPO_ROOT / "outputs" / "stage5_nhanes_10cycle" / "nhanes_1999_2018_adult_cohort.csv"
    df = pd.read_csv(cohort_path, low_memory=False)
    print(f"Loaded NHANES adult cohort: N={len(df)}", flush=True)

    cot_df = download_cotinine(REPO_ROOT / "data" / "raw" / "nhanes_10cycle" / "cotinine")
    df = df.merge(cot_df, on="SEQN", how="left")
    df["log_cotinine"] = np.log10(df["serum_cotinine_ngmL"].clip(lower=0.01))
    print(f"Matched objective Serum Cotinine (LBXCOT): n={df['serum_cotinine_ngmL'].notna().sum()}", flush=True)

    # Build OH-PAH Burden Score (mean z-score of log-transformed OH-PAH metabolites) + individual 2-OH-Fluorene z-score
    pah_z_cols = []
    for c in OH_PAH_COLS:
        if c in df.columns:
            v = np.log10(df[c].clip(lower=1e-4))
            zc = f"{c}_z"
            df[zc] = (v - v.mean()) / v.std()
            pah_z_cols.append(zc)
    df["oh_pah_burden_raw"] = df[pah_z_cols].mean(axis=1)
    df["oh_pah_burden_z"] = (df["oh_pah_burden_raw"] - df["oh_pah_burden_raw"].mean()) / df["oh_pah_burden_raw"].std()
    df["oh2_fluorene_z"] = df["URX_2OHFLU_z"]

    # Base covariates matching Model 1
    base_covs_nosmk = ["age", "is_female", "pir", "bmi", "egfr", "log_creatinine"]
    base_covs_smk = base_covs_nosmk + ["ever_smoker"]
    base_covs_cot = base_covs_smk + ["log_cotinine"]

    strata = {
        "full_cohort_model1": (df, base_covs_smk),
        "full_cohort_plus_log_cotinine": (df.dropna(subset=["log_cotinine"]), base_covs_cot),
        "biochem_nonsmoker_cot_lt_10": (df[df["serum_cotinine_ngmL"] < 10.0], base_covs_nosmk + ["log_cotinine"]),
        "strict_nonsmoker_cot_lt_3": (df[df["serum_cotinine_ngmL"] < 3.0], base_covs_nosmk + ["log_cotinine"]),
        "never_smoker_self_and_cot_lt_10": (df[(df["ever_smoker"] == 0) & (df["serum_cotinine_ngmL"] < 10.0)], base_covs_nosmk),
        "never_smoker_self_report": (df[df["ever_smoker"] == 0], base_covs_nosmk),
    }

    report: Dict = {
        "cohort_n": int(len(df)),
        "cotinine_matched_n": int(df["serum_cotinine_ngmL"].notna().sum()),
        "oh_pah_cotinine_matched_n": int(df.dropna(subset=["oh_pah_burden_z", "serum_cotinine_ngmL"]).shape[0]),
        "exposures": {},
        "reference_q5_2ohflu_evalue": vanderweele_evalue(2.30, 1.37),
    }

    for exp_name, exp_col in [("urine_oh_pahs_burden", "oh_pah_burden_z"), ("2_OH_Fluorene", "oh2_fluorene_z")]:
        exp_res = {}
        print(f"\n--- Exposure: {exp_name} ---", flush=True)
        for s_name, (sdf, covs) in strata.items():
            # Standardize exposure within stratum for clean per-SD comparability
            s_work = sdf.dropna(subset=[exp_col]).copy()
            s_work[exp_col] = (s_work[exp_col] - s_work[exp_col].mean()) / max(s_work[exp_col].std(), 1e-8)

            cvd = _cox_run(s_work, exp_col, "cvd_death", covs, lag_months=0.0)
            cvd_lag = _cox_run(s_work, exp_col, "cvd_death", covs, lag_months=24.0)
            allc = _cox_run(s_work, exp_col, "allcause_death", covs, lag_months=0.0)
            bnp = _wls_beta(s_work, exp_col, "nt_probnp_pgmL", covs, log_y=True)
            crp = _wls_beta(s_work, exp_col, "crp_mgL", covs, log_y=True)
            nhdl = _wls_beta(s_work, exp_col, "non_hdl_chol", covs, log_y=False)

            exp_res[s_name] = {
                "cvd_mortality": cvd,
                "cvd_2yr_lag": cvd_lag,
                "allcause_mortality": allc,
                "nt_probnp": bnp,
                "crp_hs_crp": crp,
                "non_hdl": nhdl,
            }
            cvd_str = f"HR={cvd['hr']} (p={cvd['p']}, E={cvd['e_value_point']}, n={cvd['n']}, ev={cvd['events']})" if cvd and "hr" in cvd else "NA"
            ac_str = f"HR={allc['hr']} (p={allc['p']})" if allc and "hr" in allc else "NA"
            bnp_str = f"{bnp['pct_change_per_sd']:+.1f}% (p={bnp['p']})" if bnp else "NA"
            crp_str = f"{crp['pct_change_per_sd']:+.1f}% (p={crp['p']})" if crp else "NA"
            print(f"  {s_name:34s} | CVD: {cvd_str} | AllCause: {ac_str} | BNP: {bnp_str} | CRP: {crp_str}", flush=True)
        report["exposures"][exp_name] = exp_res

    out_path = REPO_ROOT / "outputs" / "stage5_nhanes_10cycle" / "nhanes_smoking_cotinine_evalue_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
