"""Stage 2 Mega Expansion: High-Exposure NORMAN SusDat 2025 + EPA CompTox Parent Inventory (~35,000 Parents),
20-Rule Parallel Abiotic/Environmental & Human Hepatic CYP450 Transformation Generator,
Full NORMAN 2025 + Blood Exposome InChIKey-14 Collision, and Full US EPA SEEM3 (Median + U95 + Subpopulations) Join.

Outputs under `outputs/stage4_mega_darkmatter/`:
- `seem3_full_dtxsid_exposure.csv` (cleaned US EPA SEEM3 Median, U95, Sensitive-Subpop U95, Production Vol, Use Pathway)
- `mega_parents_standardized.csv` (~35,000 high-exposure environmental parents with SEEM3 + KEMI water score)
- `mega_tps_with_ms_and_seem3.csv` (~100,000+ Parent->TP edges with NORMAN/Blood HRMS collision & SEEM3 exposure)
- `mega_darkmatter_generation_summary.json`
"""

from __future__ import annotations

import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage2_tp_darkmatter.collide_hrms_evidence import collide_tps_with_hrms_libraries
from src.stage2_tp_darkmatter.generate_tps import generate_curated_tps
from src.utils.chem_standardizer import ChemicalStandardizer

logger = logging.getLogger(__name__)


def build_full_seem3_index(screen_dir: Path, out_csv: Path) -> pd.DataFrame:
    """Parse official US EPA SEEM3 Demographic (Median/L95/U95 across Total & sensitive subpops)
    and General (Production Volume + Industrial/Pesticide/Dietary/Residential pathway probabilities) tables.
    """
    demo_txt = screen_dir / "Demographic-Exposure-Predictions-2022-04-29.txt"
    gen_txt = screen_dir / "General-Exposure-Predictions-2022-04-29.txt"
    frames = []

    if demo_txt.exists() and demo_txt.stat().st_size > 1_000_000:
        logger.info("Parsing official EPA SEEM3 Demographic Exposure table: %s (%.1f MB)...", demo_txt.name, demo_txt.stat().st_size / 1e6)
        # Auto-detect delimiter (comma or tab)
        first_line = demo_txt.open("r", encoding="utf-8", errors="ignore").readline()
        sep = "\t" if "\t" in first_line else ","
        ddf = pd.read_csv(demo_txt, sep=sep, low_memory=False)
        ddf.columns = [c.strip().strip('"') for c in ddf.columns]
        # Clean DTXSID & numeric columns
        dtx_col = next((c for c in ddf.columns if "dtxsid" in c.lower()), ddf.columns[0])
        dem_col = next((c for c in ddf.columns if "demographic" in c.lower()), None)
        pred_col = next((c for c in ddf.columns if "predictor" in c.lower()), None)
        unit_col = next((c for c in ddf.columns if "unit" in c.lower()), None)
        med_col = next((c for c in ddf.columns if c.lower() == "median"), None)
        u95_col = next((c for c in ddf.columns if c.lower() == "u95"), None)
        l95_col = next((c for c in ddf.columns if c.lower() == "l95"), None)
        ad_col = next((c for c in ddf.columns if c.lower() == "ad"), None)

        ddf["DTXSID"] = ddf[dtx_col].astype(str).str.strip().str.strip('"')
        # Strictly enforce mg/kg/day units (exclude dimensionless USETox intake fractions and mg/day!)
        if unit_col:
            ddf = ddf[ddf[unit_col].astype(str).str.strip().str.strip('"').str.lower() == "mg/kg/day"].copy()
        ddf["med"] = pd.to_numeric(ddf[med_col], errors="coerce") if med_col else np.nan
        ddf["u95"] = pd.to_numeric(ddf[u95_col], errors="coerce") if u95_col else np.nan
        ddf["l95"] = pd.to_numeric(ddf[l95_col], errors="coerce") if l95_col else np.nan
        ddf["ad"] = pd.to_numeric(ddf[ad_col], errors="coerce") if ad_col else 1.0
        ddf = ddf[ddf["DTXSID"].str.startswith("DTXSID") & ddf["med"].notna() & (ddf["med"] > 0)].copy()

        # Total U.S. population: strictly prioritize "SEEM3 Consensus" (Ring 2018) with valid U95 >= Median!
        if pred_col:
            ddf["_pred"] = ddf[pred_col].astype(str).str.strip().str.strip('"')
            seem3_tot = (
                ddf[ddf["_pred"] == "SEEM3 Consensus"]
                .drop_duplicates(subset=["DTXSID"])
                [["DTXSID", "med", "l95", "u95", "ad"]]
                .rename(columns={"med": "seem3_median_mgkgday", "l95": "seem3_l95_mgkgday", "u95": "seem3_u95_mgkgday", "ad": "seem3_ad"})
            )
            # Sensitive subpopulation max U95 across SEEM3 Consensus & SEEM2 Heuristic (Age 6-11, ReproAgeFemale, 66+, BMI>30)
            sens_src = ddf[ddf["_pred"].isin(["SEEM3 Consensus", "SEEM2 Heuristic"]) & ddf["u95"].notna()]
            sens = sens_src.groupby("DTXSID", as_index=False).agg(
                seem3_sensitive_u95_mgkgday=("u95", "max"),
                seem3_sensitive_median_mgkgday=("med", "max"),
            )
            merged_demo = seem3_tot.merge(sens, on="DTXSID", how="outer")
            merged_demo["seem3_median_mgkgday"] = merged_demo["seem3_median_mgkgday"].fillna(merged_demo["seem3_sensitive_median_mgkgday"])
            merged_demo["seem3_u95_mgkgday"] = merged_demo["seem3_u95_mgkgday"].fillna(merged_demo["seem3_sensitive_u95_mgkgday"])
            merged_demo["seem3_sensitive_u95_mgkgday"] = np.maximum(
                merged_demo["seem3_u95_mgkgday"].fillna(0.0),
                merged_demo["seem3_sensitive_u95_mgkgday"].fillna(0.0),
            )
        else:
            merged_demo = ddf.groupby("DTXSID", as_index=False).agg(
                seem3_median_mgkgday=("med", "median"),
                seem3_l95_mgkgday=("l95", "min"),
                seem3_u95_mgkgday=("u95", "max"),
                seem3_ad=("ad", "max"),
            )
            merged_demo["seem3_sensitive_u95_mgkgday"] = merged_demo["seem3_u95_mgkgday"]
        frames.append(merged_demo)
        logger.info("Parsed SEEM3 Demographic Exposure for %d unique DTXSIDs.", len(merged_demo))

    # Merge General Exposure (Production Volume & Pathway Probabilities)
    if gen_txt.exists() and gen_txt.stat().st_size > 1_000_000:
        logger.info("Parsing official EPA SEEM3 General Exposure table: %s...", gen_txt.name)
        first_line = gen_txt.open("r", encoding="utf-8", errors="ignore").readline()
        sep = "\t" if "\t" in first_line else ","
        gdf = pd.read_csv(gen_txt, sep=sep, low_memory=False)
        gdf.columns = [c.strip().strip('"') for c in gdf.columns]
        dtx_c = next((c for c in gdf.columns if "dtxsid" in c.lower()), gdf.columns[0])
        gdf["DTXSID"] = gdf[dtx_c].astype(str).str.strip().str.strip('"')
        gdf = gdf[gdf["DTXSID"].str.startswith("DTXSID")].drop_duplicates(subset=["DTXSID"])
        keep_map = {}
        for c in gdf.columns:
            cl = c.lower()
            if "production" in cl and "vol" in cl:
                keep_map[c] = "us_prod_volume"
            elif "stockholm" in cl:
                keep_map[c] = "stockholm_pop"
            elif "dietary" in cl:
                keep_map[c] = "prob_dietary"
            elif "residential" in cl:
                keep_map[c] = "prob_residential"
            elif "pestic" in cl:
                keep_map[c] = "prob_pesticide"
            elif "industr" in cl:
                keep_map[c] = "prob_industrial"
        g_clean = gdf[["DTXSID"] + list(keep_map.keys())].rename(columns=keep_map)
        if frames:
            full = frames[0].merge(g_clean, on="DTXSID", how="left")
        else:
            full = g_clean
    elif frames:
        full = frames[0]
    else:
        full = pd.DataFrame(columns=["DTXSID", "seem3_median_mgkgday", "seem3_u95_mgkgday"])

    # Also backfill from local expocast_seem3_clean.csv (DTXSIDs) if any missing
    local_seem3 = screen_dir / "expocast_seem3_clean.csv"
    if local_seem3.exists():
        ls = pd.read_csv(local_seem3, low_memory=False)
        ls = ls[ls["dtxsid"].astype(str).str.startswith("DTXSID")].copy()
        ls = ls.rename(columns={"dtxsid": "DTXSID", "expocast_median_mgkgday": "local_med"})
        full = full.merge(ls[["DTXSID", "local_med"]].drop_duplicates("DTXSID"), on="DTXSID", how="outer")
        if "seem3_median_mgkgday" not in full.columns:
            full["seem3_median_mgkgday"] = full["local_med"]
        else:
            full["seem3_median_mgkgday"] = full["seem3_median_mgkgday"].fillna(full["local_med"])
        if "seem3_u95_mgkgday" not in full.columns:
            full["seem3_u95_mgkgday"] = full["seem3_median_mgkgday"] * 10.0
        else:
            full["seem3_u95_mgkgday"] = full["seem3_u95_mgkgday"].fillna(full["seem3_median_mgkgday"] * 10.0)
        full = full.drop(columns=["local_med"])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out_csv, index=False)
    logger.info("Saved Full US EPA SEEM3 Exposure Index: %d unique DTXSIDs -> %s", len(full), out_csv)
    return full


def _worker_generate_chunk(args: Tuple[pd.DataFrame, int]) -> pd.DataFrame:
    chunk_df, max_prod = args
    return generate_curated_tps(
        chunk_df,
        smiles_col="canonical_smiles",
        name_col="compound_name",
        high_freq_col="is_high_freq",
        enable_targeted_step2=True,
        max_products_per_rule=max_prod,
    )


def build_mega_parent_inventory(
    comptox_csv: Path,
    susdat_raw_csv: Path,
    seem3_df: pd.DataFrame,
    blood_csv: Path,
    max_norman_extra: int = 28000,
) -> pd.DataFrame:
    """Assemble ~35,000 high-exposure real environmental parents combining:
    1. All EPA CompTox ToxCast parents (~7,481)
    2. Top high-exposure NORMAN SusDat 2025 chemicals ranked by real EPA SEEM3 exposure,
       Blood Exposome human presence, and European KEMI Water Exposure Score.
    """
    std = ChemicalStandardizer()
    seem3_map = seem3_df.set_index("DTXSID").to_dict(orient="index") if len(seem3_df) else {}
    blood_ik14 = set(pd.read_csv(blood_csv, usecols=["inchikey14"])["inchikey14"].dropna().astype(str).str[:14].str.upper()) if blood_csv.exists() else set()

    rows = []
    seen_ik14 = set()
    bad = {"", "nan", "n/a", "na", "-", "none"}

    # 1. All CompTox ToxCast parents first (100% backward continuity!)
    cdf = pd.read_csv(comptox_csv, low_memory=False)
    for _, r in cdf.iterrows():
        dtx = str(r.get("DTXSID", "")).strip()
        if not dtx.startswith("DTXSID"):
            continue
        s_q = str(r.get("QSAR_READY_SMILES", "")).strip()
        s_r = str(r.get("SMILES", "")).strip()
        smi = s_q if s_q.lower() not in bad else (s_r if s_r.lower() not in bad else "")
        if not smi:
            continue
        rec = std.standardize_one(smi)
        if rec.status != "ok" or not rec.inchikey14 or rec.inchikey14 in seen_ik14:
            continue
        if rec.mw < 70 or rec.mw > 750:
            continue
        seen_ik14.add(rec.inchikey14)
        sinfo = seem3_map.get(dtx, {})
        rows.append({
            "dtxsid": dtx,
            "compound_name": str(r.get("PREFERRED_NAME", dtx)).strip(),
            "inchikey14": rec.inchikey14,
            "canonical_smiles": rec.canonical_smiles,
            "parent_source": "epa_comptox_toxcast",
            "kemi_water_score": np.nan,
            "seem3_median_mgkgday": sinfo.get("seem3_median_mgkgday", np.nan),
            "seem3_u95_mgkgday": sinfo.get("seem3_u95_mgkgday", np.nan),
            "seem3_sensitive_u95_mgkgday": sinfo.get("seem3_sensitive_u95_mgkgday", np.nan),
            "prob_industrial": sinfo.get("prob_industrial", np.nan),
            "prob_pesticide": sinfo.get("prob_pesticide", np.nan),
            "prob_dietary": sinfo.get("prob_dietary", np.nan),
            "prob_residential": sinfo.get("prob_residential", np.nan),
            "is_high_freq": True,
        })
    n_comptox = len(rows)
    logger.info("Loaded %d standardized EPA CompTox ToxCast parents.", n_comptox)

    # 2. High-exposure NORMAN SusDat 2025 chemicals
    logger.info("Scanning 120,541 NORMAN SusDat 2025 chemicals for high-exposure environmental parents...")
    sdf = pd.read_csv(
        susdat_raw_csv,
        usecols=["Norman_SusDat_ID", "Name", "DTXSID", "MS_Ready_SMILES", "SMILES", "MS_Ready_StdInChIKey", "StdInChIKey", "ExposureScore_Water_KEMI", "Source"],
        low_memory=False,
    )
    sdf["kemi"] = pd.to_numeric(sdf["ExposureScore_Water_KEMI"], errors="coerce").fillna(0.0)
    sdf["dtx_clean"] = sdf["DTXSID"].astype(str).str.strip()
    sdf["has_seem3"] = sdf["dtx_clean"].isin(seem3_map)
    sdf["seem3_med"] = sdf["dtx_clean"].map(lambda x: seem3_map[x].get("seem3_median_mgkgday", 0.0) if x in seem3_map else 0.0).fillna(0.0)
    sdf["ik14_raw"] = sdf["MS_Ready_StdInChIKey"].fillna(sdf["StdInChIKey"]).astype(str).str[:14].str.upper()
    sdf["in_blood"] = sdf["ik14_raw"].isin(blood_ik14)
    # Priority rank: (1) Real SEEM3 exposure & Blood Exposome, (2) High KEMI Water Exposure Score
    sdf["_prio"] = (
        sdf["has_seem3"].astype(float) * 3.0
        + sdf["in_blood"].astype(float) * 2.5
        + np.clip(np.log10(np.maximum(sdf["seem3_med"], 1e-12)) + 9.0, 0.0, 10.0) * 0.4
        + sdf["kemi"] * 5.0
    )
    sdf = sdf.sort_values("_prio", ascending=False)

    added_norman = 0
    for _, r in sdf.iterrows():
        if added_norman >= max_norman_extra:
            break
        ik14_pre = str(r["ik14_raw"])
        if ik14_pre in seen_ik14:
            continue
        smi = str(r["MS_Ready_SMILES"]).strip()
        if smi.lower() in bad:
            smi = str(r["SMILES"]).strip()
        if smi.lower() in bad or "." in smi or len(smi) > 180:
            continue
        rec = std.standardize_one(smi)
        if rec.status != "ok" or not rec.inchikey14 or rec.inchikey14 in seen_ik14:
            continue
        if rec.mw < 70 or rec.mw > 750:
            continue
        seen_ik14.add(rec.inchikey14)
        dtx = str(r["dtx_clean"]) if str(r["dtx_clean"]).startswith("DTXSID") else ""
        sinfo = seem3_map.get(dtx, {})
        rows.append({
            "dtxsid": dtx,
            "compound_name": str(r["Name"]) if pd.notna(r["Name"]) else str(r["Norman_SusDat_ID"]),
            "inchikey14": rec.inchikey14,
            "canonical_smiles": rec.canonical_smiles,
            "parent_source": "norman_susdat_2025",
            "kemi_water_score": float(r["kemi"]) if r["kemi"] > 0 else np.nan,
            "seem3_median_mgkgday": sinfo.get("seem3_median_mgkgday", np.nan),
            "seem3_u95_mgkgday": sinfo.get("seem3_u95_mgkgday", np.nan),
            "seem3_sensitive_u95_mgkgday": sinfo.get("seem3_sensitive_u95_mgkgday", np.nan),
            "prob_industrial": sinfo.get("prob_industrial", np.nan),
            "prob_pesticide": sinfo.get("prob_pesticide", np.nan),
            "prob_dietary": sinfo.get("prob_dietary", np.nan),
            "prob_residential": sinfo.get("prob_residential", np.nan),
            "is_high_freq": bool(r["has_seem3"] or r["in_blood"] or r["kemi"] >= 0.30),
        })
        added_norman += 1

    parents_df = pd.DataFrame(rows)
    logger.info(
        "Built Mega Parent Inventory: %d unique parents (%d CompTox + %d NORMAN SusDat 2025) | %d with REAL EPA SEEM3 exposure!",
        len(parents_df), n_comptox, added_norman, int(parents_df["seem3_median_mgkgday"].notna().sum()),
    )
    return parents_df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    out_dir = REPO_ROOT / "outputs" / "stage4_mega_darkmatter"
    out_dir.mkdir(parents=True, exist_ok=True)
    screen_dir = REPO_ROOT / "data" / "raw" / "screening"

    # 1. Build Full US EPA SEEM3 Exposure Index (Median + U95 + Sensitive Subpop U95 + Use Pathways)
    seem3_df = build_full_seem3_index(screen_dir, out_dir / "seem3_full_dtxsid_exposure.csv")

    # 2. Build ~35,000 High-Exposure Environmental Parent Inventory
    parents_df = build_mega_parent_inventory(
        comptox_csv=REPO_ROOT / "data" / "raw" / "toxcast" / "comptox_dtxsid_smiles.csv",
        susdat_raw_csv=REPO_ROOT / "data" / "raw" / "新建文件夹" / "susdat_2025-06-03-092022.csv",
        seem3_df=seem3_df,
        blood_csv=screen_dir / "blood_exposome_matched.csv",
        max_norman_extra=28000,
    )
    parents_df.to_csv(out_dir / "mega_parents_standardized.csv", index=False)

    # 3. Parallel 20-Rule Environmental + Human Hepatic TP Generation across CPU cores
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    chunks = np.array_split(parents_df, n_workers * 4)
    logger.info("Generating 20-rule environmental & hepatic TPs for %d parents across %d CPU workers...", len(parents_df), n_workers)
    tp_parts = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for part in ex.map(_worker_generate_chunk, [(c.reset_index(drop=True), 2) for c in chunks if len(c) > 0]):
            if len(part) > 0:
                tp_parts.append(part)
    tp_df = pd.concat(tp_parts, ignore_index=True).drop_duplicates(subset=["parent_inchikey14", "tp_inchikey14", "tp_origin"]).reset_index(drop=True)
    logger.info("Generated %d unique Parent->TP edges (%d unique TP structures)!", len(tp_df), tp_df["tp_inchikey14"].nunique())

    # 4. Collide ALL generated TPs against NORMAN SusDat 2025 + Blood Exposome + CompTox
    comptox_ik14 = set(parents_df.loc[parents_df["parent_source"] == "epa_comptox_toxcast", "inchikey14"])
    tp_coll, coll_sum = collide_tps_with_hrms_libraries(
        tp_df,
        reference_dir=screen_dir,
        output_dir=out_dir / "stage2_mega_tps",
        in_memory_references={"epa_comptox_toxcast_registered": comptox_ik14},
    )

    # 5. Attach Parent SEEM3 (Median, U95, Sensitive U95, Use Pathway) + Domain tag
    p_meta_cols = [
        "inchikey14", "dtxsid", "parent_source", "kemi_water_score",
        "seem3_median_mgkgday", "seem3_u95_mgkgday", "seem3_sensitive_u95_mgkgday",
        "prob_industrial", "prob_pesticide", "prob_dietary", "prob_residential",
    ]
    tp_coll = tp_coll.merge(
        parents_df[p_meta_cols].rename(columns={"inchikey14": "parent_inchikey14", "dtxsid": "parent_dtxsid"}),
        on="parent_inchikey14",
        how="left",
    )

    splits_csv = REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv"
    if splits_csv.exists():
        sdf = pd.read_csv(splits_csv, usecols=["inchikey14", "domain"], low_memory=False)
        dmap = dict(zip(sdf["inchikey14"].astype(str).str[:14].str.upper(), sdf["domain"].astype(str)))
        tp_coll["parent_chemical_domain"] = tp_coll["parent_inchikey14"].map(dmap).fillna("environmental_norman")
        tp_coll["is_pharma_ppcp"] = tp_coll["parent_chemical_domain"].isin(["drug", "dual"])

    tp_coll.to_csv(out_dir / "mega_tps_with_ms_and_seem3.csv", index=False)

    # 6. Export Tier-1 Priority Slice (Real SEEM3 Exposure AND Real NORMAN/Blood HRMS Detected TPs!)
    tier1 = tp_coll[(tp_coll["ms_external_hrms_flag"] == True) & (tp_coll["seem3_median_mgkgday"].notna())].copy()
    tier1.to_csv(out_dir / "mega_tier1_hrms_and_seem3_tps.csv", index=False)

    summary = {
        "n_mega_parents": int(len(parents_df)),
        "n_parents_with_real_seem3": int(parents_df["seem3_median_mgkgday"].notna().sum()),
        "n_seem3_total_dtxsids": int(len(seem3_df)),
        "collision_summary": coll_sum,
        "n_tp_edges_with_real_seem3": int(tp_coll["seem3_median_mgkgday"].notna().sum()),
        "n_tier1_edges_hrms_AND_seem3": int(len(tier1)),
        "n_tier1_unique_tps_hrms_AND_seem3": int(tier1["tp_inchikey14"].nunique()) if len(tier1) else 0,
        "n_tier1_pure_industrial_env_edges": int((tier1["is_pharma_ppcp"] == False).sum()) if len(tier1) else 0,
    }
    (out_dir / "mega_darkmatter_generation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ STAGE 2 MEGA DARK-MATTER GENERATION SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
