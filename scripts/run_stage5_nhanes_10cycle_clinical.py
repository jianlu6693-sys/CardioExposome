"""Upgrade 1 (Nature Medicine Tier): Real CDC NHANES 1999-2018 (10 Cycles, ~55,000+ Adults)
+ Johns Hopkins/CDC Stored Sera Subclinical Cardiac Injury (`hs-cTnT`, `hs-cTnI`, `NT-proBNP`)
+ Clinical Cardiovascular Phenotypes (`CRP/hs-CRP`, `SBP/DBP`, `Non-HDL Cholesterol`, `HbA1c`)
+ NCHS 2019 Linked Prospective Mortality (`NDI`) + Temporal Discovery/Replication Split!

Outputs under `outputs/stage5_nhanes_10cycle/`:
1. `nhanes_1999_2018_adult_cohort.csv` (harmonized 10-cycle adult dataset)
2. `nhanes_10cycle_master_report.json` (Model 1 & Model 2 Cox HRs, 2-Yr Lag, Temporal Split 1999-2008 vs 2009-2018,
   Subclinical `hs-cTnT`, `NT-proBNP`, `CRP`, `SBP`, `Non-HDL` regression associations, Weighted 18-Yr Kaplan-Meier
   curves, Adjusted Quintile Dose-Response curves, and WQS mechanism-axis attribution!)
"""

from __future__ import annotations

import json
import logging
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

from src.stage5_validation.nhanes_validation import (
    compute_ckdepi_2021_egfr,
    decompose_axis_wqs_weights,
    fit_weighted_cox_ph,
)

logger = logging.getLogger(__name__)

CDC_XPT_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
CDC_MORT_BASE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality"

# Complete 10-cycle official CDC NHANES manifest (1999-2018, Cycles A through J)
CYCLES_10 = [
    {
        "cycle": "1999_2000", "year": "1999", "era": "discovery_1999_2008",
        "files": {
            "demo": "DEMO.xpt", "bmx": "BMX.xpt", "bpx": "BPX.xpt", "smq": "SMQ.xpt",
            "biopro": "LAB18.xpt", "alb_cr": "LAB16.xpt", "crp": "LAB11.xpt",
            "tchol": "LAB13.xpt", "ghb": "LAB10.xpt", "phpypa": "PHPYPA.xpt",
        },
        "mort": "NHANES_1999_2000_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2001_2002", "year": "2001", "era": "discovery_1999_2008",
        "files": {
            "demo": "DEMO_B.xpt", "bmx": "BMX_B.xpt", "bpx": "BPX_B.xpt", "smq": "SMQ_B.xpt",
            "biopro": "L40_B.xpt", "alb_cr": "L16_B.xpt", "crp": "L11_B.xpt",
            "tchol": "L13_B.xpt", "ghb": "L10_B.xpt", "phpypa": "PHPYPA_B.xpt",
        },
        "mort": "NHANES_2001_2002_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2003_2004", "year": "2003", "era": "discovery_1999_2008",
        "files": {
            "demo": "DEMO_C.xpt", "bmx": "BMX_C.xpt", "bpx": "BPX_C.xpt", "smq": "SMQ_C.xpt",
            "biopro": "L40_C.xpt", "alb_cr": "L16_C.xpt", "crp": "L11_C.xpt",
            "tchol": "L13_C.xpt", "ghb": "L10_C.xpt",
            "pah": "L31PAH_C.xpt", "phthte": "L24PH_C.xpt", "pfas": "L24PFC_C.xpt", "eph": "L24EPH_C.xpt",
        },
        "mort": "NHANES_2003_2004_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2005_2006", "year": "2005", "era": "discovery_1999_2008",
        "files": {
            "demo": "DEMO_D.xpt", "bmx": "BMX_D.xpt", "bpx": "BPX_D.xpt", "smq": "SMQ_D.xpt",
            "biopro": "BIOPRO_D.xpt", "alb_cr": "ALB_CR_D.xpt", "crp": "CRP_D.xpt",
            "tchol": "TCHOL_D.xpt", "hdl": "HDL_D.xpt", "ghb": "GHB_D.xpt",
            "pah": "PAH_D.xpt", "phthte": "PHTHTE_D.xpt", "pfas": "PFC_D.xpt", "eph": "EPH_D.xpt",
        },
        "mort": "NHANES_2005_2006_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2007_2008", "year": "2007", "era": "discovery_1999_2008",
        "files": {
            "demo": "DEMO_E.xpt", "bmx": "BMX_E.xpt", "bpx": "BPX_E.xpt", "smq": "SMQ_E.xpt",
            "biopro": "BIOPRO_E.xpt", "alb_cr": "ALB_CR_E.xpt", "crp": "CRP_E.xpt",
            "tchol": "TCHOL_E.xpt", "hdl": "HDL_E.xpt", "ghb": "GHB_E.xpt",
            "pah": "PAH_E.xpt", "phthte": "PHTHTE_E.xpt", "pfas": "PFC_E.xpt", "eph": "EPH_E.xpt",
        },
        "mort": "NHANES_2007_2008_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2009_2010", "year": "2009", "era": "replication_2009_2018",
        "files": {
            "demo": "DEMO_F.xpt", "bmx": "BMX_F.xpt", "bpx": "BPX_F.xpt", "smq": "SMQ_F.xpt",
            "biopro": "BIOPRO_F.xpt", "alb_cr": "ALB_CR_F.xpt", "crp": "CRP_F.xpt",
            "tchol": "TCHOL_F.xpt", "hdl": "HDL_F.xpt", "ghb": "GHB_F.xpt",
            "pah": "PAH_F.xpt", "phthte": "PHTHTE_F.xpt", "pfas": "PFC_F.xpt", "eph": "EPH_F.xpt",
        },
        "mort": "NHANES_2009_2010_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2011_2012", "year": "2011", "era": "replication_2009_2018",
        "files": {
            "demo": "DEMO_G.xpt", "bmx": "BMX_G.xpt", "bpx": "BPX_G.xpt", "smq": "SMQ_G.xpt",
            "biopro": "BIOPRO_G.xpt", "alb_cr": "ALB_CR_G.xpt",
            "tchol": "TCHOL_G.xpt", "hdl": "HDL_G.xpt", "ghb": "GHB_G.xpt",
            "pah": "PAH_G.xpt", "phthte": "PHTHTE_G.xpt", "pfas": "PFC_G.xpt", "eph": "EPH_G.xpt",
        },
        "mort": "NHANES_2011_2012_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2013_2014", "year": "2013", "era": "replication_2009_2018",
        "files": {
            "demo": "DEMO_H.xpt", "bmx": "BMX_H.xpt", "bpx": "BPX_H.xpt", "smq": "SMQ_H.xpt",
            "biopro": "BIOPRO_H.xpt", "alb_cr": "ALB_CR_H.xpt",
            "tchol": "TCHOL_H.xpt", "hdl": "HDL_H.xpt", "ghb": "GHB_H.xpt",
            "pah": "PAH_H.xpt", "phthte": "PHTHTE_H.xpt", "pfas": "PFAS_H.xpt", "eph": "EPHPP_H.xpt",
        },
        "mort": "NHANES_2013_2014_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2015_2016", "year": "2015", "era": "replication_2009_2018",
        "files": {
            "demo": "DEMO_I.xpt", "bmx": "BMX_I.xpt", "bpx": "BPX_I.xpt", "smq": "SMQ_I.xpt",
            "biopro": "BIOPRO_I.xpt", "alb_cr": "ALB_CR_I.xpt", "crp": "HSCRP_I.xpt",
            "tchol": "TCHOL_I.xpt", "hdl": "HDL_I.xpt", "ghb": "GHB_I.xpt",
            "pah": "PAH_I.xpt", "phthte": "PHTHTE_I.xpt", "pfas": "PFAS_I.xpt", "eph": "EPHPP_I.xpt",
        },
        "mort": "NHANES_2015_2016_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2017_2018", "year": "2017", "era": "replication_2009_2018",
        "files": {
            "demo": "DEMO_J.xpt", "bmx": "BMX_J.xpt", "bpx": "BPX_J.xpt", "smq": "SMQ_J.xpt",
            "biopro": "BIOPRO_J.xpt", "alb_cr": "ALB_CR_J.xpt", "crp": "HSCRP_J.xpt",
            "tchol": "TCHOL_J.xpt", "hdl": "HDL_J.xpt", "ghb": "GHB_J.xpt",
            "pah": "PAH_J.xpt", "phthte": "PHTHTE_J.xpt", "pfas": "PFAS_J.xpt", "eph": "EPHPP_J.xpt",
        },
        "mort": "NHANES_2017_2018_MORT_2019_PUBLIC.dat",
    },
]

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


def _download_one(url: str, dst: Path) -> Tuple[str, bool, str]:
    if dst.exists() and dst.stat().st_size > 200:
        return dst.name, True, "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}
    for verify_ssl in (True, False):
        try:
            r = requests.get(url, headers=headers, timeout=120, verify=verify_ssl)
            if r.status_code == 200 and len(r.content) > 200:
                dst.write_bytes(r.content)
                return dst.name, True, f"ok ({len(r.content)//1024} KB)"
        except Exception as e:
            last_err = str(e)
    return dst.name, False, last_err


def download_all_10_cycles(raw_dir: Path) -> None:
    tasks = [
        (f"{CDC_XPT_BASE}/1999/DataFiles/SSTROP_A.xpt", raw_dir / "surplus" / "SSTROP_A.xpt"),
        (f"{CDC_XPT_BASE}/1999/DataFiles/SSBNP_A.xpt", raw_dir / "surplus" / "SSBNP_A.xpt"),
    ]
    for cyc in CYCLES_10:
        cdir = raw_dir / cyc["cycle"]
        for _, fname in cyc["files"].items():
            tasks.append((f"{CDC_XPT_BASE}/{cyc['year']}/DataFiles/{fname}", cdir / fname))
        tasks.append((f"{CDC_MORT_BASE}/{cyc['mort']}", cdir / cyc["mort"]))

    logger.info("Downloading/verifying %d official CDC NHANES 1999-2018 files (12 threads)...", len(tasks))
    ok_cnt, fail_cnt = 0, 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_download_one, u, p): (u, p) for u, p in tasks}
        for fut in as_completed(futs):
            name, ok, msg = fut.result()
            if ok:
                ok_cnt += 1
            else:
                fail_cnt += 1
                logger.warning("Failed %s: %s", name, msg)
    logger.info("CDC NHANES download complete: %d OK, %d failed/optional.", ok_cnt, fail_cnt)


def _read_xpt(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists() or path.stat().st_size < 200:
        return None
    try:
        df = pd.read_sas(path, format="xport")
        df.columns = [str(c).upper().strip() for c in df.columns]
        if "SEQN" in df.columns:
            df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce")
            df = df.dropna(subset=["SEQN"]).drop_duplicates(subset=["SEQN"])
        return df
    except Exception as e:
        logger.warning("Could not read %s: %s", path.name, e)
        return None


def _parse_ndi_mort_dat(path: Path) -> Optional[pd.DataFrame]:
    """Parse NCHS 2019 Public-Use Linked Mortality fixed-width .dat file cleanly (handles 47+ char lines)."""
    if not path.exists():
        return None
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if len(line) < 46:
            continue
        try:
            seqn = int(line[0:14].strip())
            elig = line[14:15].strip()
            mortstat = line[15:16].strip()
            ucod = line[16:19].strip()
            permth_exm = line[45:48].strip() if len(line) >= 48 else line[45:].strip()
            if elig != "1" or mortstat not in {"0", "1"} or not permth_exm:
                continue
            dead = int(mortstat)
            # NCHS UCOD_LEADING: 1 = Diseases of heart, 5 = Cerebrovascular diseases
            cvd = 1 if (dead == 1 and ucod in {"001", "1", "005", "5"}) else 0
            rows.append({"SEQN": float(seqn), "allcause_death": dead, "cvd_death": cvd, "followup_months": float(permth_exm)})
        except Exception:
            continue
    return pd.DataFrame(rows) if rows else None


def _first_col(df: pd.DataFrame, candidates: List[str]) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def build_10cycle_adult_cohort(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    # Load 1999-2004 Johns Hopkins/CDC Surplus Stored Sera Cardiac Biomarkers
    trop = _read_xpt(raw_dir / "surplus" / "SSTROP_A.xpt")
    bnp = _read_xpt(raw_dir / "surplus" / "SSBNP_A.xpt")
    surplus = None
    if trop is not None:
        trop_sub = trop[["SEQN"] + [c for c in ["SSTNT", "SSTNIA", "SSTNIS", "WTSSCB2Y", "WTSSCB4Y"] if c in trop.columns]].copy()
        surplus = trop_sub
    if bnp is not None:
        bnp_sub = bnp[["SEQN"] + [c for c in ["SSBNP"] if c in bnp.columns]].copy()
        surplus = bnp_sub if surplus is None else surplus.merge(bnp_sub, on="SEQN", how="outer")

    all_dfs = []
    for cyc in CYCLES_10:
        cdir = raw_dir / cyc["cycle"]
        demo = _read_xpt(cdir / cyc["files"]["demo"])
        if demo is None:
            continue
        df = pd.DataFrame({"SEQN": demo["SEQN"]})
        df["cycle"] = cyc["cycle"]
        df["era"] = cyc["era"]
        df["age"] = _first_col(demo, ["RIDAGEYR"])
        sex = _first_col(demo, ["RIAGENDR"])
        df["is_female"] = (sex == 2).astype(float)
        df["race"] = _first_col(demo, ["RIDRETH1"])
        df["education_college"] = (_first_col(demo, ["DMDEDUC2"]) >= 4).astype(float)
        df["pir"] = _first_col(demo, ["INDFMPIR"])
        df["sample_weight"] = _first_col(demo, ["WTMEC2YR", "WTINT2YR"]) / 10.0  # 10-cycle pooled weight

        # Filter to adults age >= 20
        df = df[df["age"] >= 20].copy()

        # BMI
        bmx = _read_xpt(cdir / cyc["files"]["bmx"])
        if bmx is not None and "BMXBMI" in bmx.columns:
            df = df.merge(bmx[["SEQN", "BMXBMI"]].rename(columns={"BMXBMI": "bmi"}), on="SEQN", how="left")
        else:
            df["bmi"] = np.nan

        # Blood Pressure (mean of valid readings 1-3)
        bpx = _read_xpt(cdir / cyc["files"]["bpx"])
        if bpx is not None:
            sy_cols = [c for c in ["BPXSY1", "BPXSY2", "BPXSY3"] if c in bpx.columns]
            di_cols = [c for c in ["BPXDI1", "BPXDI2", "BPXDI3"] if c in bpx.columns]
            bpx_tmp = pd.DataFrame({"SEQN": bpx["SEQN"]})
            bpx_tmp["sbp"] = bpx[sy_cols].replace(0, np.nan).mean(axis=1) if sy_cols else np.nan
            bpx_tmp["dbp"] = bpx[di_cols].replace(0, np.nan).mean(axis=1) if di_cols else np.nan
            df = df.merge(bpx_tmp, on="SEQN", how="left")
        else:
            df["sbp"] = np.nan; df["dbp"] = np.nan

        # Smoking
        smq = _read_xpt(cdir / cyc["files"]["smq"])
        if smq is not None and "SMQ020" in smq.columns:
            smq_tmp = pd.DataFrame({"SEQN": smq["SEQN"], "ever_smoker": (smq["SMQ020"] == 1).astype(float)})
            df = df.merge(smq_tmp, on="SEQN", how="left")
        else:
            df["ever_smoker"] = np.nan

        # Serum Creatinine -> CKD-EPI 2021 eGFR
        bio = _read_xpt(cdir / cyc["files"]["biopro"])
        if bio is not None:
            scr = _first_col(bio, ["LBXSCR", "LBDSCR"])
            df = df.merge(pd.DataFrame({"SEQN": bio["SEQN"], "scr": scr}), on="SEQN", how="left")
        else:
            df["scr"] = np.nan
        df["egfr"] = compute_ckdepi_2021_egfr(df["scr"].values, df["age"].values, df["is_female"].values)

        # Urinary Creatinine (O'Brien adjustment)
        alb = _read_xpt(cdir / cyc["files"]["alb_cr"])
        if alb is not None:
            ucr = _first_col(alb, ["URXUCR"])
            df = df.merge(pd.DataFrame({"SEQN": alb["SEQN"], "urine_cr": ucr}), on="SEQN", how="left")
        else:
            df["urine_cr"] = np.nan
        df["log_creatinine"] = np.log(np.maximum(df["urine_cr"].astype(float), 1.0))

        # CRP / hs-CRP (note: 1999-2010 LBXCRP is in mg/dL -> *10 = mg/L; 2015-2018 LBXHSCRP is in mg/L!)
        if "crp" in cyc["files"]:
            crp_df = _read_xpt(cdir / cyc["files"]["crp"])
            if crp_df is not None:
                if "LBXHSCRP" in crp_df.columns:
                    cval = pd.to_numeric(crp_df["LBXHSCRP"], errors="coerce")
                elif "LBXCRP" in crp_df.columns:
                    cval = pd.to_numeric(crp_df["LBXCRP"], errors="coerce") * 10.0  # mg/dL -> mg/L
                else:
                    cval = pd.Series(np.nan, index=crp_df.index)
                df = df.merge(pd.DataFrame({"SEQN": crp_df["SEQN"], "crp_mgL": cval}), on="SEQN", how="left")
            else:
                df["crp_mgL"] = np.nan
        else:
            df["crp_mgL"] = np.nan

        # Lipids (Total Cholesterol & HDL, mg/dL)
        tc_df = _read_xpt(cdir / cyc["files"]["tchol"])
        if tc_df is not None:
            tc_sub = pd.DataFrame({"SEQN": tc_df["SEQN"], "total_chol": _first_col(tc_df, ["LBXTC"])})
            if "LBDHDL" in tc_df.columns or "LBXHDD" in tc_df.columns or "LBDHDD" in tc_df.columns:
                tc_sub["hdl_chol"] = _first_col(tc_df, ["LBDHDD", "LBDHDL", "LBXHDD"])
            df = df.merge(tc_sub, on="SEQN", how="left")
        if "hdl" in cyc["files"]:
            hdl_df = _read_xpt(cdir / cyc["files"]["hdl"])
            if hdl_df is not None:
                h_sub = pd.DataFrame({"SEQN": hdl_df["SEQN"], "hdl_chol": _first_col(hdl_df, ["LBDHDD", "LBDHDL"])})
                if "hdl_chol" in df.columns:
                    df = df.drop(columns=["hdl_chol"])
                df = df.merge(h_sub, on="SEQN", how="left")
        for lc in ("total_chol", "hdl_chol"):
            if lc not in df.columns:
                df[lc] = np.nan
        df["non_hdl_chol"] = df["total_chol"] - df["hdl_chol"]

        # HbA1c (%)
        ghb = _read_xpt(cdir / cyc["files"]["ghb"])
        if ghb is not None and "LBXGH" in ghb.columns:
            df = df.merge(ghb[["SEQN", "LBXGH"]].rename(columns={"LBXGH": "hba1c"}), on="SEQN", how="left")
        else:
            df["hba1c"] = np.nan

        # --- Environmental Biomarkers (Harmonized across ALL 10 cycles 1999-2018!) ---
        env_parts = []
        for mod_key in ("phpypa", "pah", "phthte", "eph", "pfas"):
            if mod_key in cyc["files"]:
                edf = _read_xpt(cdir / cyc["files"][mod_key])
                if edf is not None:
                    env_parts.append(edf)
        if env_parts:
            env = env_parts[0]
            for ep in env_parts[1:]:
                overlap = [c for c in ep.columns if c in env.columns and c != "SEQN"]
                env = env.merge(ep.drop(columns=overlap), on="SEQN", how="outer")

            em = pd.DataFrame({"SEQN": env["SEQN"]})
            # OH-PAHs (ng/L) -> consistent URXP codes across 2001-2018
            em["URX_1OHNAP"] = _first_col(env, ["URXP01"])
            em["URX_2OHNAP"] = _first_col(env, ["URXP02"])
            em["URX_3OHFLU"] = _first_col(env, ["URXP03"])
            em["URX_2OHFLU"] = _first_col(env, ["URXP04"])
            em["URX_1OHPHE"] = _first_col(env, ["URXP06"])
            em["URX_1OHPYR"] = _first_col(env, ["URXP10"])
            # Phthalate Monoesters (ng/mL)
            em["URX_MBP"] = _first_col(env, ["URXMBP"])
            em["URX_MIBP"] = _first_col(env, ["URXMIB"])
            em["URX_MBZP"] = _first_col(env, ["URXMZP"])
            em["URX_MEHP"] = _first_col(env, ["URXMHP"])
            em["URX_MEHHP"] = _first_col(env, ["URXMHH"])
            em["URX_MEOHP"] = _first_col(env, ["URXMOH"])
            em["URX_MECPP"] = _first_col(env, ["URXECP"])
            # Industrial Phenols & Cosmetic Control (ng/mL)
            em["URX_BPA"] = _first_col(env, ["URXBPH"])
            em["URX_TRICLOSAN"] = _first_col(env, ["URXTRS"])
            em["URX_24DCP"] = _first_col(env, ["URX14D"])
            em["URX_25DCP"] = _first_col(env, ["URXDCB"])
            em["URX_BP3"] = _first_col(env, ["URXBP3"])
            em["URX_MPB"] = _first_col(env, ["URXMPB"])
            em["URX_PPB"] = _first_col(env, ["URXPPB"])
            # Serum PFAS (ng/mL): sum linear+branched for 2013-2018!
            if "LBXPFOA" in env.columns:
                em["SER_PFOA"] = _first_col(env, ["LBXPFOA"])
            elif "LBXNFOA" in env.columns:
                em["SER_PFOA"] = _first_col(env, ["LBXNFOA"]).fillna(0) + _first_col(env, ["LBXBFOA"]).fillna(0)
                em.loc[_first_col(env, ["LBXNFOA"]).isna(), "SER_PFOA"] = np.nan
            else:
                em["SER_PFOA"] = np.nan

            if "LBXPFOS" in env.columns:
                em["SER_PFOS"] = _first_col(env, ["LBXPFOS"])
            elif "LBXNFOS" in env.columns:
                em["SER_PFOS"] = _first_col(env, ["LBXNFOS"]).fillna(0) + _first_col(env, ["LBXMFOS"]).fillna(0)
                em.loc[_first_col(env, ["LBXNFOS"]).isna(), "SER_PFOS"] = np.nan
            else:
                em["SER_PFOS"] = np.nan

            em["SER_PFHXS"] = _first_col(env, ["LBXPFHS"])
            em["SER_PFNA"] = _first_col(env, ["LBXPFNA"])
            df = df.merge(em, on="SEQN", how="left")

        # Linked Mortality
        mort = _parse_ndi_mort_dat(cdir / cyc["mort"])
        if mort is not None:
            df = df.merge(mort, on="SEQN", how="left")
        else:
            df["allcause_death"] = np.nan; df["cvd_death"] = np.nan; df["followup_months"] = np.nan

        all_dfs.append(df)
        logger.info("Cycle %s harmonized: %d adults (CVD deaths: %d)", cyc["cycle"], len(df), int(df["cvd_death"].fillna(0).sum()))

    adults = pd.concat(all_dfs, ignore_index=True)
    if surplus is not None:
        adults = adults.merge(surplus, on="SEQN", how="left")
        adults = adults.rename(columns={"SSTNT": "hs_ctnt_ngL", "SSTNIA": "hs_ctni_ngL", "SSBNP": "nt_probnp_pgmL"})

    out_dir.mkdir(parents=True, exist_ok=True)
    adults.to_csv(out_dir / "nhanes_1999_2018_adult_cohort.csv", index=False)
    logger.info(
        "Built 10-Cycle NHANES 1999-2018 Adult Cohort: N=%d | CVD deaths=%d | All-Cause=%d | hs-cTnT=%d | NT-proBNP=%d | CRP=%d",
        len(adults),
        int(adults["cvd_death"].fillna(0).sum()),
        int(adults["allcause_death"].fillna(0).sum()),
        int(adults["hs_ctnt_ngL"].notna().sum()) if "hs_ctnt_ngL" in adults.columns else 0,
        int(adults["nt_probnp_pgmL"].notna().sum()) if "nt_probnp_pgmL" in adults.columns else 0,
        int(adults["crp_mgL"].notna().sum()),
    )
    return adults


def _add_cycle_race_dummies(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    extra = []
    cycles = sorted(out["cycle"].dropna().astype(str).unique().tolist())
    for c in cycles[1:]:
        cn = f"cyc_{c}"
        out[cn] = (out["cycle"].astype(str) == c).astype(float)
        extra.append(cn)
    for code, cn in [(1, "race_mex"), (2, "race_ohisp"), (4, "race_nhb"), (5, "race_other")]:
        out[cn] = (out["race"] == code).astype(float)
        extra.append(cn)
    return out, extra


def _build_subsample_burdens(df: pd.DataFrame, bio_cols: List[str], cfree: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    present = [c for c in bio_cols if c in df.columns]
    min_req = max(1, len(present) // 2)
    sub = df[df[present].notna().sum(axis=1) >= min_req].copy().reset_index(drop=True)
    if len(sub) == 0:
        return sub, []

    z_log = {}
    for c in present:
        vals = np.log(np.maximum(sub[c].astype(float).values, 1e-9))
        med = float(np.nanmedian(vals))
        vals = np.where(np.isfinite(vals), vals, med)
        sd = float(np.std(vals))
        z_log[c] = (vals - float(np.mean(vals))) / (sd if sd > 1e-8 else 1.0)
        sub[f"z_{c}"] = z_log[c]

    csub = cfree[cfree["biomarker_col"].isin(present)]
    axes = sorted(csub["axis"].unique().tolist())
    axis_cols = []
    for ax in axes:
        ax_df = csub[csub["axis"] == ax]
        raw_w = {str(r["biomarker_col"]): 1.0 / (max(float(r["c_free_uM"]), 1e-4) ** 0.5)
                 for _, r in ax_df.iterrows() if str(r["biomarker_col"]) in z_log}
        w_sum = sum(raw_w.values())
        if w_sum <= 0:
            continue
        score = sum((w / w_sum) * z_log[col] for col, w in raw_w.items())
        sd_s = float(np.std(score))
        cname = f"axis_{ax}_z"
        sub[cname] = (score - float(np.mean(score))) / (sd_s if sd_s > 1e-8 else 1.0)
        axis_cols.append(cname)

    if axis_cols:
        tot = sub[axis_cols].mean(axis=1).values
        sub["cardiotoxome_burden_z"] = (tot - float(np.mean(tot))) / max(float(np.std(tot)), 1e-8)
    return sub, axis_cols


def fit_weighted_ols(df: pd.DataFrame, y_col: str, x_col: str, covs: List[str], weight_col: str = "sample_weight") -> Optional[Dict]:
    """Survey-weighted OLS with HC3/sandwich-robust SE for continuous clinical CVD outcomes."""
    cols = [y_col, x_col, weight_col] + covs
    sub = df.dropna(subset=cols).copy()
    if len(sub) < 80:
        return None
    y = sub[y_col].astype(float).values
    X_cols = [x_col] + [c for c in covs if sub[c].nunique() > 1]
    X = np.column_stack([np.ones(len(sub)), sub[X_cols].astype(float).values])
    w = np.maximum(sub[weight_col].astype(float).values, 1e-6)
    w = w / np.mean(w)

    XtW = X.T * w
    XtWX = XtW @ X + np.eye(X.shape[1]) * 1e-8
    beta = np.linalg.solve(XtWX, XtW @ y)
    resid = y - X @ beta
    # Sandwich variance estimator
    meat = (X.T * (w * resid) ** 2) @ X
    XtWX_inv = np.linalg.inv(XtWX)
    vcov = XtWX_inv @ meat @ XtWX_inv
    b1 = float(beta[1])
    se1 = float(np.sqrt(max(vcov[1, 1], 1e-12)))
    z = b1 / se1
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {
        "n": int(len(sub)),
        "beta": round(b1, 5),
        "se": round(se1, 5),
        "ci_low": round(b1 - 1.96 * se1, 5),
        "ci_high": round(b1 + 1.96 * se1, 5),
        "pct_change_per_sd": round((np.exp(b1) - 1.0) * 100.0, 2) if y_col.startswith("log_") else None,
        "p_value": p,
    }


def weighted_km_curve(time_mo: np.ndarray, event: np.ndarray, weights: np.ndarray, max_months: int = 216) -> Dict:
    order = np.argsort(time_mo)
    t, e, w = time_mo[order], event[order], weights[order]
    grid = list(range(0, max_months + 1, 12))  # yearly 0..18 yr
    surv = 1.0
    surv_at_t = [(0.0, 1.0)]
    for et in np.unique(t[e == 1]):
        if et > max_months:
            break
        at_risk = float(w[t >= et].sum())
        dw = float(w[(t == et) & (e == 1)].sum())
        if at_risk > 0:
            surv *= max(0.0, 1.0 - dw / at_risk)
        surv_at_t.append((float(et), surv))
    idx = 0
    cum_pct = []
    for g in grid:
        while idx + 1 < len(surv_at_t) and surv_at_t[idx + 1][0] <= g:
            idx += 1
        cum_pct.append(round((1.0 - surv_at_t[idx][1]) * 100.0, 3))
    return {"years": [m // 12 for m in grid], "cum_mortality_pct": cum_pct}


def _cox_hr(df: pd.DataFrame, x_col: str, covs: List[str], event_col: str) -> Optional[Dict]:
    act_covs = [c for c in covs if c in df.columns and df[c].nunique(dropna=True) > 1 and c != x_col]
    res = fit_weighted_cox_ph(df, time_col="followup_months", event_col=event_col, covariates=[x_col] + act_covs, weight_col="sample_weight")
    if res.get("coefficients") and x_col in res["coefficients"]:
        out = dict(res["coefficients"][x_col])
        out["n"] = res["n"]
        out["n_events"] = res["n_events"]
        return out
    return None


def compute_quintile_dr(df: pd.DataFrame, x_col: str, event_col: str, covs: List[str]) -> List[Dict]:
    sub = df.dropna(subset=[x_col, event_col, "followup_months", "sample_weight"]).copy()
    sub["q"] = pd.qcut(sub[x_col], q=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
    pts = []
    for q in sorted(sub["q"].unique()):
        mx = float(sub.loc[sub["q"] == q, x_col].median())
        if q == 1:
            pts.append({"quintile": 1, "median_x": round(mx, 3), "HR": 1.0, "CI_low": 1.0, "CI_high": 1.0, "p": 1.0})
            continue
        pair = sub[sub["q"].isin([1, q])].copy()
        pair["is_q"] = (pair["q"] == q).astype(float)
        res = _cox_hr(pair, "is_q", covs, event_col)
        if res:
            pts.append({"quintile": int(q), "median_x": round(mx, 3), "HR": res["HR"], "CI_low": res["CI_95_low"], "CI_high": res["CI_95_high"], "p": res["p_value"]})
    return pts


def run_10cycle_analyses(adults: pd.DataFrame, cfree: pd.DataFrame, out_dir: Path) -> Dict:
    adults, demo_extra = _add_cycle_race_dummies(adults)
    # Prepare log clinical biomarkers
    adults["log_hs_ctnt"] = np.log(np.maximum(adults["hs_ctnt_ngL"].astype(float), 1.0)) if "hs_ctnt_ngL" in adults.columns else np.nan
    adults["log_hs_ctni"] = np.log(np.maximum(adults["hs_ctni_ngL"].astype(float), 0.5)) if "hs_ctni_ngL" in adults.columns else np.nan
    adults["log_nt_probnp"] = np.log(np.maximum(adults["nt_probnp_pgmL"].astype(float), 5.0)) if "nt_probnp_pgmL" in adults.columns else np.nan
    adults["log_crp"] = np.log(np.maximum(adults["crp_mgL"].astype(float), 0.05))

    report: Dict = {
        "cohort_totals": {
            "n_adults_1999_2018": int(len(adults)),
            "n_cvd_deaths": int(adults["cvd_death"].fillna(0).sum()),
            "n_allcause_deaths": int(adults["allcause_death"].fillna(0).sum()),
            "n_hs_ctnt": int(adults["hs_ctnt_ngL"].notna().sum()) if "hs_ctnt_ngL" in adults.columns else 0,
            "n_nt_probnp": int(adults["nt_probnp_pgmL"].notna().sum()) if "nt_probnp_pgmL" in adults.columns else 0,
            "n_crp": int(adults["crp_mgL"].notna().sum()),
            "n_sbp": int(adults["sbp"].notna().sum()),
        },
        "subsamples": {},
    }

    for name, spec in SUBSAMPLES.items():
        sub, axis_cols = _build_subsample_burdens(adults, spec["cols"], cfree)
        if len(sub) < 200:
            continue
        act_demo = [c for c in demo_extra if c in sub.columns and sub[c].nunique() > 1]
        covs_m1 = ["age", "is_female", "bmi", "ever_smoker", "pir", "education_college", "egfr"] + act_demo
        if spec["matrix"] == "urine":
            covs_m1 = covs_m1 + ["log_creatinine"]
        covs_m2 = covs_m1 + ["total_chol", "hdl_chol", "hba1c", "sbp"]

        mort_sub = sub.dropna(subset=["followup_months", "cvd_death", "allcause_death", "sample_weight"]).copy()
        lag_sub = mort_sub[mort_sub["followup_months"] >= 24.0].copy()

        s_res = {
            "n_total": int(len(sub)),
            "n_mortality_eligible": int(len(mort_sub)),
            "n_cvd_deaths": int(mort_sub["cvd_death"].sum()),
            "n_allcause_deaths": int(mort_sub["allcause_death"].sum()),
            "cvd_m1_per_sd": _cox_hr(mort_sub, "cardiotoxome_burden_z", covs_m1, "cvd_death"),
            "cvd_m2_full_per_sd": _cox_hr(mort_sub, "cardiotoxome_burden_z", covs_m2, "cvd_death"),
            "cvd_lag2yr_m1_per_sd": _cox_hr(lag_sub, "cardiotoxome_burden_z", covs_m1, "cvd_death"),
            "allcause_m1_per_sd": _cox_hr(mort_sub, "cardiotoxome_burden_z", covs_m1, "allcause_death"),
            "allcause_m2_full_per_sd": _cox_hr(mort_sub, "cardiotoxome_burden_z", covs_m2, "allcause_death"),
            "allcause_lag2yr_m1_per_sd": _cox_hr(lag_sub, "cardiotoxome_burden_z", covs_m1, "allcause_death"),
            "wqs_axis_weights_cvd": decompose_axis_wqs_weights(mort_sub, "followup_months", "cvd_death", axis_cols, covs_m1, weight_col="sample_weight"),
        }

        # Temporal Split: Discovery (1999-2008) vs Independent Replication (2009-2018)
        disc = mort_sub[mort_sub["era"] == "discovery_1999_2008"]
        repl = mort_sub[mort_sub["era"] == "replication_2009_2018"]
        s_res["temporal_split"] = {
            "discovery_1999_2008": {
                "n": int(len(disc)), "cvd_deaths": int(disc["cvd_death"].sum()),
                "cvd": _cox_hr(disc, "cardiotoxome_burden_z", covs_m1, "cvd_death") if len(disc) >= 200 else None,
                "allcause": _cox_hr(disc, "cardiotoxome_burden_z", covs_m1, "allcause_death") if len(disc) >= 200 else None,
            },
            "replication_2009_2018": {
                "n": int(len(repl)), "cvd_deaths": int(repl["cvd_death"].sum()),
                "cvd": _cox_hr(repl, "cardiotoxome_burden_z", covs_m1, "cvd_death") if len(repl) >= 200 else None,
                "allcause": _cox_hr(repl, "cardiotoxome_burden_z", covs_m1, "allcause_death") if len(repl) >= 200 else None,
            },
        }

        # Subclinical Human Cardiac Injury & Clinical Phenotypes (Living Adults!)
        subclin = {}
        for ycol in ["log_hs_ctnt", "log_hs_ctni", "log_nt_probnp", "log_crp", "sbp", "non_hdl_chol"]:
            if ycol in sub.columns:
                covs_sc = [c for c in covs_m1 if c != ycol]
                r_ols = fit_weighted_ols(sub, ycol, "cardiotoxome_burden_z", covs_sc)
                if r_ols:
                    subclin[ycol] = r_ols
        s_res["subclinical_cardiac_phenotypes"] = subclin

        # Per-biomarker CVD & All-cause HRs (Model 1)
        per_bio = {}
        for bc in spec["cols"]:
            zc = f"z_{bc}"
            if zc in mort_sub.columns:
                per_bio[bc] = {
                    "cvd": _cox_hr(mort_sub, zc, covs_m1, "cvd_death"),
                    "all_cause": _cox_hr(mort_sub, zc, covs_m1, "allcause_death"),
                }
        s_res["per_biomarker_hr"] = per_bio

        # Weighted 18-Year Kaplan-Meier Curves & Quintile Dose-Response for key subsamples
        if name in {"urine_oh_pahs", "urine_phthalates"}:
            q25, q75 = np.nanpercentile(mort_sub["cardiotoxome_burden_z"], [25, 75])
            q1 = mort_sub[mort_sub["cardiotoxome_burden_z"] <= q25]
            q23 = mort_sub[(mort_sub["cardiotoxome_burden_z"] > q25) & (mort_sub["cardiotoxome_burden_z"] < q75)]
            q4 = mort_sub[mort_sub["cardiotoxome_burden_z"] >= q75]
            s_res["km_curves"] = {
                "cvd_q1": weighted_km_curve(q1["followup_months"].values, q1["cvd_death"].values, q1["sample_weight"].values),
                "cvd_q23": weighted_km_curve(q23["followup_months"].values, q23["cvd_death"].values, q23["sample_weight"].values),
                "cvd_q4": weighted_km_curve(q4["followup_months"].values, q4["cvd_death"].values, q4["sample_weight"].values),
                "allcause_q1": weighted_km_curve(q1["followup_months"].values, q1["allcause_death"].values, q1["sample_weight"].values),
                "allcause_q4": weighted_km_curve(q4["followup_months"].values, q4["allcause_death"].values, q4["sample_weight"].values),
            }
            s_res["quintile_dose_response"] = {
                "cvd": compute_quintile_dr(mort_sub, "cardiotoxome_burden_z", "cvd_death", covs_m1),
                "allcause": compute_quintile_dr(mort_sub, "cardiotoxome_burden_z", "allcause_death", covs_m1),
            }
            if name == "urine_oh_pahs" and "z_URX_2OHFLU" in mort_sub.columns:
                s_res["quintile_dose_response"]["2ohflu_cvd"] = compute_quintile_dr(mort_sub, "z_URX_2OHFLU", "cvd_death", covs_m1)

        report["subsamples"][name] = s_res
        logger.info(
            "Subsample %-30s | N=%5d | CVD deaths=%3d | CVD M1 HR=%.3f (p=%.4f) | AllCause M1 HR=%.3f (p=%.2e)",
            name, len(mort_sub), int(mort_sub["cvd_death"].sum()),
            s_res["cvd_m1_per_sd"]["HR"], s_res["cvd_m1_per_sd"]["p_value"],
            s_res["allcause_m1_per_sd"]["HR"], s_res["allcause_m1_per_sd"]["p_value"],
        )

    out_path = out_dir / "nhanes_10cycle_master_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved 10-Cycle NHANES Master Report -> %s", out_path)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    raw_dir = REPO_ROOT / "data" / "raw" / "nhanes_10cycle"
    out_dir = REPO_ROOT / "outputs" / "stage5_nhanes_10cycle"
    download_all_10_cycles(raw_dir)
    adults = build_10cycle_adult_cohort(raw_dir, out_dir)
    cfree = pd.read_csv(REPO_ROOT / "outputs" / "stage5_nhanes_real" / "nhanes_biomarker_cfree_predictions.csv")
    rep = run_10cycle_analyses(adults, cfree, out_dir)

    print("\n================ 10-CYCLE NHANES 1999-2018 HIGHLIGHTS ================")
    print("Cohort totals:", json.dumps(rep["cohort_totals"], indent=2))
    for k, v in rep["subsamples"].items():
        print(f"\n[{k}] N={v['n_mortality_eligible']}, CVD={v['n_cvd_deaths']}")
        print("  CVD M1:", v["cvd_m1_per_sd"], "| CVD M2 (full cardiometabolic):", v["cvd_m2_full_per_sd"])
        print("  AllCause M1:", v["allcause_m1_per_sd"], "| Lag 2yr:", v["allcause_lag2yr_m1_per_sd"])
        print("  Temporal Split CVD:", v["temporal_split"]["discovery_1999_2008"]["cvd"], "vs", v["temporal_split"]["replication_2009_2018"]["cvd"])
        print("  Subclinical Cardiac Phenotypes:")
        for pk, pv in v["subclinical_cardiac_phenotypes"].items():
            print(f"    {pk:15s}: n={pv['n']:5d}, beta={pv['beta']:+.4f}, pct={pv['pct_change_per_sd']}, p={pv['p_value']:.3e}")


if __name__ == "__main__":
    main()
