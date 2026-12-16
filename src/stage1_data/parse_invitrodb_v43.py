"""Native streaming parser for US EPA ToxCast invitrodb v4.3 (MC5-6 + Cytotox Burst + Analytical QC).

Reads directly from the official invitrodb v4.3 Summary_Files dropped in `data/raw/toxcast/`:
- `INVITRODB_SUMMARY/mc5-6_winning_model_fits-flags_invitrodbv4_3_AUG2024.csv` (streamed in chunks)
- `assay_annotations_invitrodb_v4_3_AUG2025.xlsx`
- `cytotox_invitrodb_v4_3_AUG2025.xlsx`
- `analytical_qc_invitrodb_v4_3_AUG2025.xlsx`

Applies three publication-grade toxicology curation filters:
1. Viability/SRB/raw-channel counter-screen exclusion.
2. Official EPA Analytical QC purity filter (`t0` in {'F', 'Fc', 'Fns', 'Z'} excluded).
3. Official EPA Cytotoxicity Burst filter (Judson et al., Toxicol. Sci. 2016):
   Z = (cytotox_median_log - log10(ac50_uM)) / global_mad >= 3.0 AND ac50_uM < cytotox_lower_bound_um
   for selective mechanistic axes (exempting `er_stress_apoptosis` and `zebrafish_cardio`).
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)


def _find_first(root: Path, patterns: List[str]) -> Optional[Path]:
    for pat in patterns:
        matches = sorted(root.rglob(pat))
        if matches:
            return matches[0]
    return None


def curate_v43_assay_map(ann_path: Path, config: Dict) -> Tuple[Dict[str, str], pd.DataFrame]:
    """Map curated invitrodb v4.3 assay names (`aenm`) -> mechanistic axis name."""
    ann = pd.read_excel(ann_path)
    aenm_col = "assay_component_endpoint_name" if "assay_component_endpoint_name" in ann.columns else "assay_name"
    all_aenm = sorted(ann[aenm_col].dropna().astype(str).unique().tolist())

    tox_cfg = config["toxcast"]
    excl_rxs = [re.compile(p, re.IGNORECASE) for p in tox_cfg.get("exclude_assay_patterns", [])]
    axis_rxs = {
        axis: [re.compile(p, re.IGNORECASE) for p in pats]
        for axis, pats in tox_cfg["endpoint_assay_patterns"].items()
    }

    aenm_to_axis: Dict[str, str] = {}
    curated_rows = []
    for aenm in all_aenm:
        if any(rx.search(aenm) for rx in excl_rxs):
            continue
        for axis, rxs in axis_rxs.items():
            if any(rx.search(aenm) for rx in rxs):
                aenm_to_axis[aenm] = axis
                curated_rows.append({"aenm": aenm, "axis": axis})
                break

    curated_df = pd.DataFrame(curated_rows)
    if len(curated_df) > 0 and aenm_col in ann.columns:
        keep_meta = [c for c in [aenm_col, "organism", "tissue", "cell_short_name", "timepoint_hr", "assay_desc"] if c in ann.columns]
        meta_sub = ann[keep_meta].drop_duplicates(subset=[aenm_col]).rename(columns={aenm_col: "aenm"})
        curated_df = curated_df.merge(meta_sub, on="aenm", how="left")

    logger.info(
        "Curated %d invitrodb v4.3 assays across %d mechanistic axes.",
        len(aenm_to_axis),
        curated_df["axis"].nunique() if len(curated_df) else 0,
    )
    return aenm_to_axis, curated_df


def load_v43_qc_and_cytotox(
    tox_dir: Path, config: Dict
) -> Tuple[pd.DataFrame, set, set]:
    """Load official Cytotoxicity Burst table and Analytical QC failed spid/DTXSID sets."""
    cyto_path = _find_first(tox_dir, ["cytotox_invitrodb_v4_3*.xlsx"])
    qc_path = _find_first(tox_dir, ["analytical_qc_invitrodb_v4_3*.xlsx"])

    cyto_df = pd.DataFrame()
    if cyto_path is not None:
        cyto_df = pd.read_excel(
            cyto_path,
            usecols=lambda c: c
            in {
                "dsstox_substance_id",
                "cytotox_median_log",
                "global_mad",
                "cytotox_median_um",
                "cytotox_lower_bound_um",
            },
        ).drop_duplicates(subset=["dsstox_substance_id"])
        logger.info("Loaded Cytotox v4.3 table: %d substances.", len(cyto_df))

    fail_t0 = set(config["toxcast"].get("analytical_qc_exclude_t0", ["F", "Fc", "Fns", "Z"]))
    fail_spids: set = set()
    fail_dtxsids: set = set()
    if qc_path is not None:
        qc_df = pd.read_excel(
            qc_path,
            usecols=lambda c: c in {"dsstox_substance_id", "spid", "qc_level", "t0", "pass_or_caution"},
        )
        bad_mask = qc_df["t0"].astype(str).isin(fail_t0)
        bad_qc = qc_df[bad_mask]
        fail_spids = set(bad_qc["spid"].dropna().astype(str))
        fail_dtxsids = set(
            bad_qc.loc[bad_qc["qc_level"].astype(str).str.lower() == "substance", "dsstox_substance_id"]
            .dropna()
            .astype(str)
        )
        logger.info(
            "Loaded Analytical QC v4.3 fail filters: %d failed sample SPIDs, %d failed substance DTXSIDs.",
            len(fail_spids),
            len(fail_dtxsids),
        )

    return cyto_df, fail_spids, fail_dtxsids


def extract_invitrodb_v43_curated(
    tox_dir: Path,
    interim_dir: Path,
    config: Dict,
    chunksize: int = 250_000,
) -> Tuple[pd.DataFrame, Dict]:
    """Stream the 2.55 GB mc5-6 CSV and extract QC-filtered, Cytotox-Burst-filtered curated records."""
    interim_dir.mkdir(parents=True, exist_ok=True)
    mc5_path = _find_first(tox_dir, ["mc5-6_winning_model_fits-flags*.csv"])
    ann_path = _find_first(tox_dir, ["assay_annotations_invitrodb_v4_3*.xlsx"])
    if mc5_path is None or ann_path is None:
        raise FileNotFoundError(
            f"Could not find invitrodb v4.3 mc5-6 CSV and assay_annotations XLSX inside {tox_dir}"
        )

    aenm_to_axis, curated_assays_df = curate_v43_assay_map(ann_path, config)
    curated_assays_df.to_csv(interim_dir / "toxcast_v43_curated_assays.csv", index=False, encoding="utf-8-sig")

    cyto_df, fail_spids, fail_dtxsids = load_v43_qc_and_cytotox(tox_dir, config)
    cyto_map = cyto_df.set_index("dsstox_substance_id").to_dict(orient="index") if len(cyto_df) else {}

    tox_cfg = config["toxcast"]
    min_hitcall = float(tox_cfg.get("tcpl_min_hitcall", 0.9))
    threshold_uM = float(tox_cfg.get("active_threshold_uM", 30.0))
    burst_cfg = tox_cfg.get("cytotox_burst_filter", {})
    burst_enabled = bool(burst_cfg.get("enabled", True))
    min_zscore = float(burst_cfg.get("min_zscore", 3.0))
    req_below_lb = bool(burst_cfg.get("require_below_lower_bound", True))
    burst_exempt_axes = set(burst_cfg.get("exempt_axes", ["er_stress_apoptosis", "zebrafish_cardio"]))

    target_aenms = set(aenm_to_axis.keys())
    usecols = [
        "spid",
        "casn",
        "chnm",
        "dsstox_substance_id",
        "aenm",
        "hitc",
        "hitcall",
        "ac50",
        "conc_unit",
        "flag.length",
    ]

    logger.info("Streaming %s (filtering to %d curated assays)...", mc5_path.name, len(target_aenms))
    kept_chunks: List[pd.DataFrame] = []
    total_rows_scanned = 0
    qc_dropped_rows = 0

    for chunk in pd.read_csv(mc5_path, usecols=usecols, chunksize=chunksize, low_memory=False):
        total_rows_scanned += len(chunk)
        sub = chunk[chunk["aenm"].isin(target_aenms)].copy()
        if len(sub) == 0:
            continue
        # Drop rows without substance ID
        sub = sub[sub["dsstox_substance_id"].notna()].copy()
        if len(sub) == 0:
            continue

        # Apply Analytical QC t0 fail filter
        bad_qc_mask = sub["spid"].astype(str).isin(fail_spids) | sub["dsstox_substance_id"].astype(str).isin(fail_dtxsids)
        qc_dropped_rows += int(bad_qc_mask.sum())
        sub = sub[~bad_qc_mask].copy()
        if len(sub) > 0:
            kept_chunks.append(sub)

    raw_curated = pd.concat(kept_chunks, ignore_index=True) if kept_chunks else pd.DataFrame(columns=usecols)
    logger.info(
        "Scanned %d total mc5-6 rows -> kept %d curated rows (Analytical QC dropped: %d).",
        total_rows_scanned,
        len(raw_curated),
        qc_dropped_rows,
    )

    # Apply tcplfit2 hitcall + EPA Cytotoxicity Burst Z-score filter
    records: List[dict] = []
    burst_demoted = 0
    active_specific = 0

    for idx, r in raw_curated.iterrows():
        dtxsid = str(r["dsstox_substance_id"]).strip()
        aenm = str(r["aenm"]).strip()
        axis = aenm_to_axis[aenm]

        # Official invitrodb v4.3 tcplfit2 continuous hitcall (fallback to hitc)
        hc = r["hitcall"] if pd.notna(r["hitcall"]) else r["hitc"]
        if pd.isna(hc):
            continue
        is_hit = float(hc) >= min_hitcall

        ac50_val = float(r["ac50"]) if pd.notna(r["ac50"]) and float(r["ac50"]) > 0 else np.nan
        # Restrict active call to biologically meaningful <= threshold_uM when ac50 is finite
        if is_hit and pd.notna(ac50_val) and ac50_val > threshold_uM:
            is_hit = False

        zscore_val = np.nan
        is_burst = False
        if burst_enabled and is_hit and axis not in burst_exempt_axes and pd.notna(ac50_val):
            cinfo = cyto_map.get(dtxsid)
            if cinfo is not None:
                med_log = cinfo.get("cytotox_median_log")
                gmad = cinfo.get("global_mad")
                lb_um = cinfo.get("cytotox_lower_bound_um")
                if pd.notna(med_log) and pd.notna(gmad) and float(gmad) > 0:
                    zscore_val = (float(med_log) - math.log10(ac50_val)) / float(gmad)
                    if zscore_val < min_zscore:
                        is_burst = True
                if not is_burst and req_below_lb and pd.notna(lb_um):
                    if ac50_val >= float(lb_um):
                        is_burst = True

        if is_burst:
            burst_demoted += 1
            is_hit = False
            ac50_val = np.nan

        if is_hit:
            active_specific += 1

        records.append(
            {
                "dsstox_substance_id": dtxsid,
                "casn": str(r["casn"]) if pd.notna(r["casn"]) else "",
                "chnm": str(r["chnm"]) if pd.notna(r["chnm"]) else dtxsid,
                "axis": axis,
                "aenm": aenm,
                "hit": 1.0 if is_hit else 0.0,
                "ac50_uM": ac50_val if is_hit else np.nan,
                "p_activity": (-math.log10(ac50_val * 1e-6)) if (is_hit and pd.notna(ac50_val)) else np.nan,
                "cytotox_zscore": round(zscore_val, 3) if pd.notna(zscore_val) else np.nan,
                "cytotox_burst_demoted": is_burst,
            }
        )

    curated_df = pd.DataFrame(records)
    save_table(curated_df, interim_dir, "toxcast_v43_curated_dtxsid")

    unique_chems = (
        curated_df[["dsstox_substance_id", "casn", "chnm"]]
        .drop_duplicates(subset=["dsstox_substance_id"])
        .sort_values("dsstox_substance_id")
    )
    unique_chems.to_csv(interim_dir / "toxcast_v43_unique_dtxsids.csv", index=False, encoding="utf-8-sig")

    axis_stats = {}
    if len(curated_df) > 0:
        for ax, grp in curated_df.groupby("axis"):
            axis_stats[ax] = {
                "n_assays": int(grp["aenm"].nunique()),
                "n_substances_tested": int(grp["dsstox_substance_id"].nunique()),
                "n_specific_active_records": int((grp["hit"] == 1.0).sum()),
                "n_burst_demoted_records": int(grp["cytotox_burst_demoted"].sum()),
            }

    summary = {
        "mc5_file": mc5_path.name,
        "total_mc5_rows_scanned": int(total_rows_scanned),
        "curated_rows_after_qc": int(len(raw_curated)),
        "analytical_qc_t0_dropped": int(qc_dropped_rows),
        "cytotox_burst_demoted_hits": int(burst_demoted),
        "specific_active_hits_retained": int(active_specific),
        "unique_dtxsids": int(len(unique_chems)),
        "axis_breakdown": axis_stats,
    }
    (interim_dir / "toxcast_v43_extraction_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved ToxCast v4.3 curated extraction summary (%d unique DTXSIDs).", len(unique_chems))
    return curated_df, summary
