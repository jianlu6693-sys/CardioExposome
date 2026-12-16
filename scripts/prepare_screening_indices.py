"""Index NORMAN SusDat (June 2025), Blood Exposome CID-PMID map, and EPA ExpoCast SEEM3
into compact, fast-to-upload lookup tables under `data/raw/screening/`.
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

from src.utils.chem_standardizer import ChemicalStandardizer


def main() -> None:
    src_dir = REPO_ROOT / "data" / "raw" / "新建文件夹"
    out_dir = REPO_ROOT / "data" / "raw" / "screening"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Count PubMed citations per PubChem_CID from Blood Exposome (192 MB, streamed in chunks)
    blood_csv = src_dir / "blood_exposome_chemical_literature_mapping_july_2023.csv"
    print(f"Streaming Blood Exposome CID-PMID map: {blood_csv.name} ...")
    cid_counts: dict[str, int] = {}
    for chunk in pd.read_csv(blood_csv, usecols=["V1"], dtype=str, chunksize=500_000):
        vc = chunk["V1"].dropna().str.strip().value_counts()
        for cid, cnt in vc.items():
            cid_counts[cid] = cid_counts.get(cid, 0) + int(cnt)
    print(f"  Blood Exposome unique PubChem CIDs: {len(cid_counts):,}")

    # 2. Index NORMAN SusDat (June 2025, 124 MB) by InChIKey-14 (both StdInChIKey and MS_Ready_StdInChIKey)
    susdat_csv = src_dir / "susdat_2025-06-03-092022.csv"
    print(f"Indexing NORMAN SusDat: {susdat_csv.name} ...")
    usecols = [
        "Norman_SusDat_ID",
        "Name",
        "StdInChIKey",
        "MS_Ready_StdInChIKey",
        "PubChem_CID",
        "DTXSID",
        "Source",
        "ExposureScore_Water_KEMI",
    ]
    sus = pd.read_csv(susdat_csv, usecols=usecols, dtype=str, low_memory=False)
    print(f"  Raw NORMAN SusDat rows: {len(sus):,}")

    # Extract clean InChIKey-14 rows (include both standard and MS-ready keys for max HRMS recall)
    ik_rows = []
    seen = set()
    blood_rows = []
    seen_blood = set()

    for _, r in sus.iterrows():
        cid_raw = str(r.get("PubChem_CID", "")).strip()
        # Handle float-formatted CIDs like "66890.0"
        if cid_raw.endswith(".0"):
            cid_raw = cid_raw[:-2]
        pmid_cnt = cid_counts.get(cid_raw, 0)

        keys = []
        for kcol in ("StdInChIKey", "MS_Ready_StdInChIKey"):
            kv = str(r.get(kcol, "")).strip().upper()
            if len(kv) >= 14 and kv != "NA" and kv != "NAN":
                keys.append(kv)

        for kv in keys:
            ik14 = kv[:14]
            if ik14 not in seen:
                seen.add(ik14)
                ik_rows.append(
                    {
                        "inchikey": kv,
                        "inchikey14": ik14,
                        "norman_id": str(r.get("Norman_SusDat_ID", "")),
                        "name": str(r.get("Name", "")),
                        "pubchem_cid": cid_raw,
                        "norman_sources": str(r.get("Source", "")),
                        "kemi_water_score": str(r.get("ExposureScore_Water_KEMI", "")),
                        "blood_exposome_pmids": pmid_cnt,
                    }
                )
            if pmid_cnt > 0 and ik14 not in seen_blood:
                seen_blood.add(ik14)
                blood_rows.append(
                    {
                        "inchikey": kv,
                        "inchikey14": ik14,
                        "name": str(r.get("Name", "")),
                        "pubchem_cid": cid_raw,
                        "blood_exposome_pmids": pmid_cnt,
                    }
                )

    norman_out = pd.DataFrame(ik_rows)
    norman_out.to_csv(out_dir / "norman_susdat_2025.csv", index=False, encoding="utf-8-sig")
    blood_out = pd.DataFrame(blood_rows)
    blood_out.to_csv(out_dir / "blood_exposome_matched.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved norman_susdat_2025.csv: {len(norman_out):,} unique InChIKey-14")
    print(f"  Saved blood_exposome_matched.csv: {len(blood_out):,} unique human-blood InChIKey-14")

    # 3. Clean EPA ExpoCast SEEM3 daily exposure table (mg/kg-bw/day)
    expo_csv = src_dir / "expocast_seem3.csv"
    print(f"Cleaning EPA ExpoCast SEEM3: {expo_csv.name} ...")
    edf = pd.read_csv(expo_csv, low_memory=False)
    std = ChemicalStandardizer()
    bad = {"", "nan", "n/a", "na", "-", "none"}

    expo_rows = []
    for _, r in edf.iterrows():
        dtx = str(r.get("DTXSID", "")).strip()
        ik = str(r.get("INCHIKEY", "")).strip().upper()
        s_qsar = str(r.get("QSAR_READY_SMILES", "")).strip()
        s_raw = str(r.get("SMILES", "")).strip()

        ik14 = ik[:14] if (len(ik) >= 14 and ik.lower() not in bad) else ""
        if not ik14:
            smi = s_qsar if s_qsar.lower() not in bad else (s_raw if s_raw.lower() not in bad else "")
            if smi:
                rec = std.standardize_one(smi)
                if rec.status == "ok" and rec.inchikey14:
                    ik14 = rec.inchikey14
        if not ik14:
            continue

        val_raw = r.get("EXPOCAST_MEDIAN_EXPOSURE_PREDICTION_MG/KG-BW/DAY")
        try:
            exp_val = float(val_raw)
            if not np.isfinite(exp_val) or exp_val <= 0:
                exp_val = np.nan
        except Exception:
            exp_val = np.nan

        nhanes_flag = str(r.get("NHANES", "")).strip().upper() in {"Y", "YES", "TRUE", "1"}
        if pd.notna(exp_val):
            expo_rows.append(
                {
                    "inchikey14": ik14,
                    "dtxsid": dtx,
                    "expocast_median_mgkgday": exp_val,
                    "nhanes_monitored": nhanes_flag,
                }
            )

    expo_clean = (
        pd.DataFrame(expo_rows)
        .sort_values("expocast_median_mgkgday", ascending=False)
        .drop_duplicates(subset=["inchikey14"])
    )
    expo_clean.to_csv(out_dir / "expocast_seem3_clean.csv", index=False, encoding="utf-8-sig")
    summary = {
        "blood_exposome_unique_cids": len(cid_counts),
        "norman_susdat_unique_ik14": len(norman_out),
        "blood_exposome_matched_ik14": len(blood_out),
        "expocast_seem3_valid_ik14": len(expo_clean),
        "expocast_median_range_mgkgday": [
            float(expo_clean["expocast_median_mgkgday"].min()),
            float(expo_clean["expocast_median_mgkgday"].median()),
            float(expo_clean["expocast_median_mgkgday"].max()),
        ],
    }
    (out_dir / "screening_indices_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
