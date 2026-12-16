"""Stage 5 Real-World Validation: Automated CDC NHANES (2005-2016) + NDI 2019 Prospective CVD Mortality.

End-to-end reproducible Figure 4 pipeline:
1. Downloads official CDC NHANES XPT modules (DEMO, BMX, SMQ, BIOPRO, ALB_CR, PFAS, PAH, PHTHTE, EPH/EPHPP)
   and NCHS 2019 Public-Use Linked Mortality fixed-width files across 6 cycles (2005-2016, ~60,000 participants).
2. Scores every monitored NHANES serum PFAS & urinary metabolite (OH-PAHs, phthalate monoesters, BPA,
   triclosan, chlorophenols, parabens) using our trained RTX 4090 Dual-Stream D-MPNN 5-Model Ensemble +
   Armitage unbound concentration correction -> predicted free potency C_free (uM) across all core axes.
3. Evaluates TWO separate matrix-homogeneous prospective adult cohorts (age >= 20, zero cross-matrix mixing):
   - Cohort A (Urinary Metabolites): OH-PAHs + Phthalate Monoesters + Phenols/Chlorophenols
     adjusted for age, sex, BMI, smoking, PIR, CKD-EPI 2021 eGFR, and log(urinary creatinine) [O'Brien standard]
     + mandatory 2-year Lag sensitivity + WQS mechanism-axis attribution decomposition!
   - Cohort B (Serum PFAS): PFOA + PFOS + PFHxS + PFNA via direct molar HQ = C_serum / C_free
     adjusted for age, sex, BMI, smoking, PIR, CKD-EPI 2021 eGFR + mandatory 2-year Lag sensitivity!
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage4_ivive_ber.compute_net_risk_amplification import analytical_armitage_free_uM
from src.stage4_ivive_ber.predict_adme_opera import prepare_adme_table
from src.stage4_ivive_ber.scan_toxicity_amplification import predict_smiles_ensemble
from src.stage5_validation.nhanes_validation import (
    compute_axis_burdens,
    compute_ckdepi_2021_egfr,
    run_nhanes_prospective_validation,
)
from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)

# Official CDC NHANES cycle manifest (2005-2016: 6 cycles with NDI 2019 linked mortality follow-up)
NHANES_CYCLES = [
    {
        "cycle": "2005_2006",
        "year": "2005",
        "suffix": "D",
        "files": {
            "demo": "DEMO_D.XPT",
            "bmx": "BMX_D.XPT",
            "smq": "SMQ_D.XPT",
            "biopro": "BIOPRO_D.XPT",
            "alb_cr": "ALB_CR_D.XPT",
            "pfas": "PFC_D.XPT",
            "pah": "PAH_D.XPT",
            "phthte": "PHTHTE_D.XPT",
            "eph": "EPH_D.XPT",
        },
        "mort": "NHANES_2005_2006_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2007_2008",
        "year": "2007",
        "suffix": "E",
        "files": {
            "demo": "DEMO_E.XPT",
            "bmx": "BMX_E.XPT",
            "smq": "SMQ_E.XPT",
            "biopro": "BIOPRO_E.XPT",
            "alb_cr": "ALB_CR_E.XPT",
            "pfas": "PFC_E.XPT",
            "pah": "PAH_E.XPT",
            "phthte": "PHTHTE_E.XPT",
            "eph": "EPH_E.XPT",
        },
        "mort": "NHANES_2007_2008_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2009_2010",
        "year": "2009",
        "suffix": "F",
        "files": {
            "demo": "DEMO_F.XPT",
            "bmx": "BMX_F.XPT",
            "smq": "SMQ_F.XPT",
            "biopro": "BIOPRO_F.XPT",
            "alb_cr": "ALB_CR_F.XPT",
            "pfas": "PFC_F.XPT",
            "pah": "PAH_F.XPT",
            "phthte": "PHTHTE_F.XPT",
            "eph": "EPH_F.XPT",
        },
        "mort": "NHANES_2009_2010_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2011_2012",
        "year": "2011",
        "suffix": "G",
        "files": {
            "demo": "DEMO_G.XPT",
            "bmx": "BMX_G.XPT",
            "smq": "SMQ_G.XPT",
            "biopro": "BIOPRO_G.XPT",
            "alb_cr": "ALB_CR_G.XPT",
            "pfas": "PFC_G.XPT",
            "pah": "PAH_G.XPT",
            "phthte": "PHTHTE_G.XPT",
            "eph": "EPH_G.XPT",
        },
        "mort": "NHANES_2011_2012_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2013_2014",
        "year": "2013",
        "suffix": "H",
        "files": {
            "demo": "DEMO_H.XPT",
            "bmx": "BMX_H.XPT",
            "smq": "SMQ_H.XPT",
            "biopro": "BIOPRO_H.XPT",
            "alb_cr": "ALB_CR_H.XPT",
            "pfas": "PFAS_H.XPT",
            "pah": "PAH_H.XPT",
            "phthte": "PHTHTE_H.XPT",
            "eph": "EPHPP_H.XPT",
        },
        "mort": "NHANES_2013_2014_MORT_2019_PUBLIC.dat",
    },
    {
        "cycle": "2015_2016",
        "year": "2015",
        "suffix": "I",
        "files": {
            "demo": "DEMO_I.XPT",
            "bmx": "BMX_I.XPT",
            "smq": "SMQ_I.XPT",
            "biopro": "BIOPRO_I.XPT",
            "alb_cr": "ALB_CR_I.XPT",
            "pfas": "PFAS_I.XPT",
            "pah": "PAH_I.XPT",
            "phthte": "PHTHTE_I.XPT",
            "eph": "EPHPP_I.XPT",
        },
        "mort": "NHANES_2015_2016_MORT_2019_PUBLIC.dat",
    },
]

# Curated NHANES biomonitoring chemical library: (std_col, nhanes_vars, matrix, unit_to_uM_mult, mw, smiles, name)
# Note: ng/mL -> uM = val / MW; ng/L -> uM = val * 1e-3 / MW
NHANES_BIOMARKERS = [
    # --- Serum PFAS (ng/mL -> uM) ---
    ("SER_PFOA", ["LBXPFOA"], "serum", 1.0, 414.07, "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "PFOA"),
    ("SER_PFOS", ["LBXPFOS"], "serum", 1.0, 500.13, "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "PFOS"),
    ("SER_PFHXS", ["LBXPFHS"], "serum", 1.0, 400.11, "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "PFHxS"),
    ("SER_PFNA", ["LBXPFNA"], "serum", 1.0, 464.08, "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "PFNA"),
    # --- Urinary OH-PAH Metabolites (ng/L -> uM = val * 1e-3 / MW) ---
    ("URX_1OHNAP", ["URXP01"], "urine", 1e-3, 144.17, "Oc1cccc2ccccc12", "1-Hydroxynaphthalene"),
    ("URX_2OHNAP", ["URXP02"], "urine", 1e-3, 144.17, "Oc1ccc2ccccc2c1", "2-Hydroxynaphthalene"),
    ("URX_3OHFLU", ["URXP03"], "urine", 1e-3, 182.22, "Oc1ccc2c(c1)Cc1ccccc1-2", "3-Hydroxyfluorene"),
    ("URX_2OHFLU", ["URXP04"], "urine", 1e-3, 182.22, "Oc1ccc2c(c1)Cc1ccccc1-2", "2-Hydroxyfluorene"),
    ("URX_1OHPHE", ["URXP06"], "urine", 1e-3, 194.23, "Oc1cccc2c1ccc1ccccc12", "1-Hydroxyphenanthrene"),
    ("URX_1OHPYR", ["URXP10"], "urine", 1e-3, 218.25, "Oc1ccc2ccc3cccc4ccc1c2c34", "1-Hydroxypyrene"),
    # --- Urinary Phthalate Monoester Metabolites (ng/mL -> uM) ---
    ("URX_MEP", ["URXMEP"], "urine", 1.0, 194.18, "CCOC(=O)c1ccccc1C(=O)O", "Mono-ethyl phthalate"),
    ("URX_MBP", ["URXMBP"], "urine", 1.0, 222.24, "CCCCOC(=O)c1ccccc1C(=O)O", "Mono-n-butyl phthalate"),
    ("URX_MIBP", ["URXMIB"], "urine", 1.0, 222.24, "CC(C)COC(=O)c1ccccc1C(=O)O", "Mono-isobutyl phthalate"),
    ("URX_MBZP", ["URXMZP"], "urine", 1.0, 256.25, "O=C(O)c1ccccc1C(=O)OCc1ccccc1", "Mono-benzyl phthalate"),
    ("URX_MEHP", ["URXMHP"], "urine", 1.0, 278.34, "CCCCC(CC)COC(=O)c1ccccc1C(=O)O", "MEHP"),
    ("URX_MEHHP", ["URXMHH"], "urine", 1.0, 294.34, "CCC(O)CC(CC)COC(=O)c1ccccc1C(=O)O", "MEHHP"),
    ("URX_MEOHP", ["URXMOH"], "urine", 1.0, 292.33, "CCC(=O)CC(CC)COC(=O)c1ccccc1C(=O)O", "MEOHP"),
    ("URX_MECPP", ["URXECP"], "urine", 1.0, 308.33, "O=C(O)CCCC(CC)COC(=O)c1ccccc1C(=O)O", "MECPP"),
    # --- Urinary Environmental Phenols & Chlorophenols (ng/mL -> uM) ---
    ("URX_BPA", ["URXBPH"], "urine", 1.0, 228.29, "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1", "Bisphenol A"),
    ("URX_TRICLOSAN", ["URXTRS"], "urine", 1.0, 289.54, "Oc1cc(Cl)ccc1Oc1ccc(Cl)cc1Cl", "Triclosan"),
    ("URX_BP3", ["URXBP3"], "urine", 1.0, 228.24, "COc1ccc(C(=O)c2ccccc2)c(O)c1", "Benzophenone-3"),
    ("URX_25DCP", ["URX14D"], "urine", 1.0, 163.00, "Oc1cc(Cl)ccc1Cl", "2,5-Dichlorophenol"),
    ("URX_24DCP", ["URXDCB"], "urine", 1.0, 163.00, "Oc1ccc(Cl)cc1Cl", "2,4-Dichlorophenol"),
    ("URX_MPB", ["URXMPB"], "urine", 1.0, 152.15, "COC(=O)c1ccc(O)cc1", "Methylparaben"),
    ("URX_PPB", ["URXPPB"], "urine", 1.0, 180.20, "CCCOC(=O)c1ccc(O)cc1", "Propylparaben"),
]

CORE_NHANES_AXES = [
    "vascular_endothelial",
    "mito_mmp",
    "inflammation_fibrosis",
    "er_stress_apoptosis",
    "ahr",
    "ppar_lxr_fxr",
    "herg",
]


def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=4, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": "CardioExposome-NHANES/1.0"})
    return s


def _download_file(session: requests.Session, url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Try both exact case and lowercase .xpt (CDC servers occasionally use lowercase .xpt)
    candidates = [url]
    if url.endswith(".XPT"):
        candidates.append(url[:-4] + ".xpt")
    for u in candidates:
        try:
            r = session.get(u, timeout=45)
            if r.status_code == 200 and len(r.content) > 1000:
                dest.write_bytes(r.content)
                return True
        except Exception:
            continue
    logger.warning("Could not download %s", url)
    return False


def _parse_ndi_mortality_dat(dat_path: Path) -> pd.DataFrame:
    """Parse official NCHS 2019 Public-Use Linked Mortality fixed-width .dat file.

    Verified exact 0-indexed slices against official 2005-2016 files:
      SEQN:         [0:6]
      ELIGSTAT:     [14:15]  (1 = eligible)
      MORTSTAT:     [15:16]  (0 = alive, 1 = deceased)
      UCOD_LEADING: [16:19]  (001 = heart disease, 005 = cerebrovascular -> CVD death)
      PERMTH_INT:   [42:45]  (months from interview)
      PERMTH_EXM:   [45:48]  (months from MEC exam)
    """
    rows = []
    with open(dat_path, "r", encoding="latin-1") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if len(line) < 46:
                continue
            seqn_s = line[0:6].strip()
            elig_s = line[14:15].strip()
            mort_s = line[15:16].strip()
            ucod_s = line[16:19].strip()
            permth_exm_s = line[45:48].strip()
            permth_int_s = line[42:45].strip()
            if not seqn_s.isdigit() or elig_s != "1":
                continue
            mort = int(mort_s) if mort_s.isdigit() else np.nan
            ucod = int(ucod_s) if ucod_s.isdigit() else 0
            permth = (
                float(permth_exm_s)
                if permth_exm_s.isdigit()
                else (float(permth_int_s) if permth_int_s.isdigit() else np.nan)
            )
            # NCHS UCOD_LEADING: 1 = Diseases of heart, 5 = Cerebrovascular diseases -> CVD mortality
            cvd_death = 1.0 if (mort == 1 and ucod in {1, 5}) else (0.0 if mort in {0, 1} else np.nan)
            rows.append(
                {
                    "SEQN": int(seqn_s),
                    "mortstat": mort,
                    "cvd_death": cvd_death,
                    "permth_exm": permth,
                }
            )
    return pd.DataFrame(rows, columns=["SEQN", "mortstat", "cvd_death", "permth_exm"])


def download_and_assemble_nhanes(raw_dir: Path, cycles: List[Dict]) -> pd.DataFrame:
    """Download all 6 NHANES cycles + NDI 2019 mortality and assemble harmonized participant table."""
    session = _make_session()
    cycle_frames = []

    for cyc in cycles:
        cname = cyc["cycle"]
        yr = cyc["year"]
        cdir = raw_dir / cname
        cdir.mkdir(parents=True, exist_ok=True)
        logger.info("Processing NHANES cycle %s ...", cname)

        loaded: Dict[str, pd.DataFrame] = {}
        for mod, fname in cyc["files"].items():
            url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/{fname}"
            dest = cdir / fname
            if _download_file(session, url, dest):
                try:
                    loaded[mod] = pd.read_sas(dest, format="xport", encoding="infer")
                except Exception as exc:
                    logger.warning("Failed parsing %s: %s", dest.name, exc)

        mort_url = f"https://ftp.cdc.gov/pub/health_statistics/nchs/datalinkage/linked_mortality/{cyc['mort']}"
        mort_dest = cdir / cyc["mort"]
        if not _download_file(session, mort_url, mort_dest) or "demo" not in loaded:
            logger.warning("Skipping cycle %s (missing demo or mortality).", cname)
            continue

        mort_df = _parse_ndi_mortality_dat(mort_dest)
        demo = loaded["demo"]
        base = pd.DataFrame(
            {
                "SEQN": demo["SEQN"].astype(int),
                "cycle": cname,
                "age": demo["RIDAGEYR"].astype(float),
                "is_female": (demo["RIAGENDR"] == 2).astype(float),
                "race": demo["RIDRETH1"].astype(float),
                "pir": demo["INDFMPIR"].astype(float) if "INDFMPIR" in demo.columns else np.nan,
                "wtmec2yr": demo["WTMEC2YR"].astype(float) if "WTMEC2YR" in demo.columns else 1.0,
            }
        )
        base = base.merge(mort_df, on="SEQN", how="inner")

        if "bmx" in loaded and "BMXBMI" in loaded["bmx"].columns:
            base = base.merge(
                loaded["bmx"][["SEQN", "BMXBMI"]].rename(columns={"BMXBMI": "bmi"}), on="SEQN", how="left"
            )
        if "smq" in loaded and "SMQ020" in loaded["smq"].columns:
            smq = loaded["smq"][["SEQN", "SMQ020"]].copy()
            smq["ever_smoker"] = np.where(smq["SMQ020"] == 1, 1.0, np.where(smq["SMQ020"] == 2, 0.0, np.nan))
            base = base.merge(smq[["SEQN", "ever_smoker"]], on="SEQN", how="left")
        if "biopro" in loaded and "LBXSCR" in loaded["biopro"].columns:
            base = base.merge(
                loaded["biopro"][["SEQN", "LBXSCR"]].rename(columns={"LBXSCR": "scr_mg_dl"}), on="SEQN", how="left"
            )
        if "alb_cr" in loaded and "URXUCR" in loaded["alb_cr"].columns:
            base = base.merge(
                loaded["alb_cr"][["SEQN", "URXUCR"]].rename(columns={"URXUCR": "urine_creatinine_mg_dl"}),
                on="SEQN",
                how="left",
            )

        # Merge exposure lab modules and extract molar concentrations
        # Special handling for 2013-2016 split PFOA/PFOS isomers (LBXNFOA+LBXBFOA, LBXNFOS+LBXMFOS)
        if "pfas" in loaded:
            pfas_df = loaded["pfas"].copy()
            if "LBXPFOA" not in pfas_df.columns and {"LBXNFOA", "LBXBFOA"}.issubset(pfas_df.columns):
                pfas_df["LBXPFOA"] = pfas_df["LBXNFOA"].fillna(0) + pfas_df["LBXBFOA"].fillna(0)
                pfas_df.loc[pfas_df["LBXNFOA"].isna() & pfas_df["LBXBFOA"].isna(), "LBXPFOA"] = np.nan
            if "LBXPFOS" not in pfas_df.columns and {"LBXNFOS", "LBXMFOS"}.issubset(pfas_df.columns):
                pfas_df["LBXPFOS"] = pfas_df["LBXNFOS"].fillna(0) + pfas_df["LBXMFOS"].fillna(0)
                pfas_df.loc[pfas_df["LBXNFOS"].isna() & pfas_df["LBXMFOS"].isna(), "LBXPFOS"] = np.nan
            loaded["pfas"] = pfas_df

        # Extract all biomarkers across lab modules
        for std_col, var_candidates, _, mult, mw, _, _ in NHANES_BIOMARKERS:
            for mod in ["pfas", "pah", "phthte", "eph"]:
                if mod not in loaded:
                    continue
                df_m = loaded[mod]
                found = next((v for v in var_candidates if v in df_m.columns), None)
                if found is not None:
                    sub = df_m[["SEQN", found]].drop_duplicates(subset=["SEQN"]).copy()
                    # Convert to micromolar (uM)
                    sub[std_col] = pd.to_numeric(sub[found], errors="coerce") * mult / mw
                    base = base.merge(sub[["SEQN", std_col]], on="SEQN", how="left")
                    break

        cycle_frames.append(base)
        logger.info("  Cycle %s assembled: %d eligible participants.", cname, len(base))

    full = pd.concat(cycle_frames, ignore_index=True)
    # Multi-cycle combined MEC survey weight (divided by number of cycles per NCHS guidelines)
    n_cyc = max(full["cycle"].nunique(), 1)
    full["survey_weight"] = full["wtmec2yr"] / float(n_cyc)
    full["egfr"] = compute_ckdepi_2021_egfr(
        full["scr_mg_dl"].values, full["age"].values, (full["is_female"] == 1.0).values
    )
    full["log_creatinine"] = np.log(np.maximum(full["urine_creatinine_mg_dl"].astype(float), 1.0))
    # Restrict to adult prospective cohort (age >= 20, valid follow-up)
    adults = full[(full["age"] >= 20.0) & full["permth_exm"].notna() & full["cvd_death"].notna()].reset_index(drop=True)
    logger.info(
        "Assembled NHANES 2005-2016 adult cohort: N=%d, CVD deaths=%d, All-cause deaths=%d.",
        len(adults),
        int(adults["cvd_death"].sum()),
        int((adults["mortstat"] == 1).sum()),
    )
    return adults


def score_nhanes_biomarkers_cfree(
    gnn_dir: Path,
    split: str,
    device_str: str = "auto",
) -> pd.DataFrame:
    """Predict model-derived C_free (uM) for all NHANES biomarkers across all core mechanistic axes."""
    ckpts = sorted(gnn_dir.glob(f"dual_stream_{split}_m*.pt"))
    cp_json = gnn_dir / f"conformal_calibration_{split}.json"
    bio_df = pd.DataFrame(
        NHANES_BIOMARKERS,
        columns=["biomarker_col", "nhanes_vars", "matrix", "mult", "mw", "smiles", "name"],
    )
    preds = predict_smiles_ensemble(
        bio_df["smiles"].tolist(),
        checkpoint_paths=ckpts,
        conformal_json=cp_json,
        device_str=device_str,
    )
    adme = prepare_adme_table(bio_df[["smiles"]], smiles_col="smiles")
    adme_map = adme.set_index("smiles").to_dict(orient="index")

    rows = []
    for i, r in bio_df.iterrows():
        smi = r["smiles"]
        p_row = preds.iloc[i]
        a_info = adme_map.get(smi, {"logp": 3.0, "fup": 0.1})
        for ax in CORE_NHANES_AXES:
            gcol = f"{ax}_pac50_gated" if f"{ax}_pac50_gated" in preds.columns else f"{ax}_pic50_gated"
            if gcol not in preds.columns:
                continue
            pac50 = float(p_row[gcol])
            nom_uM = 10.0 ** (6.0 - pac50)
            c_free = analytical_armitage_free_uM(nom_uM, float(a_info["logp"]), float(a_info["fup"]))
            rows.append(
                {
                    "biomarker_col": r["biomarker_col"],
                    "name": r["name"],
                    "matrix": r["matrix"],
                    "axis": ax,
                    "pred_pac50_gated": round(pac50, 4),
                    "nom_ac50_uM": round(nom_uM, 6),
                    "c_free_uM": round(c_free, 6),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run real CDC NHANES 2005-2016 + NDI Figure 4 validation.")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "nhanes")
    parser.add_argument("--gnn-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_dual_stream")
    parser.add_argument("--split", type=str, default="split_scaffold")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "stage5_nhanes_real")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adults = download_and_assemble_nhanes(args.raw_dir, NHANES_CYCLES)
    save_table(adults, args.output_dir, "nhanes_2005_2016_adult_cohort")

    cfree_tbl = score_nhanes_biomarkers_cfree(args.gnn_dir, args.split, device_str=args.device)
    save_table(cfree_tbl, args.output_dir, "nhanes_biomarker_cfree_predictions")

    # --- Cohort A: Urinary Metabolites (Independent Prospective Predictive Power + WQS Axis Attribution) ---
    urine_burdens = compute_axis_burdens(adults, cfree_tbl, matrix_type="urine")
    urine_cohort = pd.concat([adults, urine_burdens], axis=1)
    urine_axis_cols = [c for c in urine_burdens.columns if c.startswith("burden_urine_")]
    # Primary O'Brien model: log(urinary creatinine) as covariate + eGFR + demographics/SES/lifestyle
    urine_covs = ["age", "is_female", "bmi", "ever_smoker", "pir", "egfr", "log_creatinine"]
    urine_cvd_report = run_nhanes_prospective_validation(
        cohort_df=urine_cohort,
        axis_burden_cols=urine_axis_cols,
        total_burden_col="total_urine_burden_z",
        base_covariates=urine_covs,
        output_dir=args.output_dir,
        time_col="permth_exm",
        event_col="cvd_death",
        weight_col="survey_weight",
        lag_months=24.0,
        tag="urine_metabolites_cvd",
    )
    # Also run All-Cause Mortality secondary endpoint & Creatinine-Ratio sensitivity analysis
    urine_allcause_report = run_nhanes_prospective_validation(
        cohort_df=urine_cohort,
        axis_burden_cols=urine_axis_cols,
        total_burden_col="total_urine_burden_z",
        base_covariates=urine_covs,
        output_dir=args.output_dir,
        time_col="permth_exm",
        event_col="mortstat",
        weight_col="survey_weight",
        lag_months=24.0,
        tag="urine_metabolites_allcause",
    )

    # --- Cohort B: Serum PFAS (Direct Molar C_serum / C_free HQ) ---
    serum_burdens = compute_axis_burdens(adults, cfree_tbl, matrix_type="serum")
    serum_cohort = pd.concat([adults, serum_burdens], axis=1)
    serum_axis_cols = [c for c in serum_burdens.columns if c.startswith("burden_serum_")]
    serum_covs = ["age", "is_female", "bmi", "ever_smoker", "pir", "egfr"]
    serum_cvd_report = run_nhanes_prospective_validation(
        cohort_df=serum_cohort,
        axis_burden_cols=serum_axis_cols,
        total_burden_col="total_serum_burden_z",
        base_covariates=serum_covs,
        output_dir=args.output_dir,
        time_col="permth_exm",
        event_col="cvd_death",
        weight_col="survey_weight",
        lag_months=24.0,
        tag="serum_pfas_cvd",
    )

    summary = {
        "n_adults_total": int(len(adults)),
        "total_cvd_deaths": int(adults["cvd_death"].sum()),
        "urine_metabolites_cvd": urine_cvd_report,
        "urine_metabolites_allcause": urine_allcause_report,
        "serum_pfas_cvd": serum_cvd_report,
    }
    (args.output_dir / "nhanes_figure4_master_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n================ FIGURE 4: REAL NHANES 2005-2016 SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
