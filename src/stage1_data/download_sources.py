"""Automated & curated data ingestion for Stage 1 multi-scale cardiotoxicity datasets.

Supported sources:
1. TDC (hERG, hERG_Karim) via PyTDC
2. ChEMBL REST API (hERG CHEMBL240, Nav1.5 CHEMBL1980, Cav1.2 CHEMBL1940) with quantitative IC50/Ki
3. FDA DICTrank (Excel/CSV parser + direct downloader)
4. EPA ToxCast / Tox21 & Zebrafish HTS (structured local CSV/TSV parser by assay patterns)
5. Demo mode (--demo) with real drug & environmental pollutant SMILES for offline smoke testing
"""

from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)

# Canonical long-format schema returned by every downloader/parser:
LONG_COLUMNS = [
    "raw_smiles",
    "compound_name",
    "endpoint",         # Axis-level target column, e.g., "vascular_endothelial_pac50", "neurohumoral_pic50"
    "assay_id",         # Granular assay/target ID (e.g., "BSK_3C_VCAM1", "CHEMBL213") for intra-assay conflict checks
    "task_type",        # "regression_p_activity" or "classification"
    "value",            # pIC50/pAC50 for regression, 0/1/2 for classification
    "ac50_uM",          # quantitative concentration in uM (NaN for binary-only records)
    "domain_hint",      # "drug", "environmental", or "unknown"
    "source_db",
    "raw_record_id",
]


def _uM_to_p_activity(ac50_uM: float) -> float:
    """Convert concentration in micromolar (uM) to pIC50 / pAC50 (-log10(M))."""
    return -math.log10(ac50_uM * 1e-6)


def fetch_tdc_herg(raw_dir: Path) -> pd.DataFrame:
    """Download TDC hERG and hERG_Karim datasets using PyTDC."""
    try:
        from tdc.single_pred import Tox
    except ImportError as exc:
        raise ImportError(
            "PyTDC is not installed. Run `pip install PyTDC` to download TDC datasets."
        ) from exc

    tdc_dir = raw_dir / "tdc"
    tdc_dir.mkdir(parents=True, exist_ok=True)
    frames: List[pd.DataFrame] = []

    for ds_name, source_tag in [("hERG", "tdc_herg"), ("hERG_Karim", "tdc_herg_karim")]:
        logger.info("Fetching TDC dataset: %s", ds_name)
        data = Tox(name=ds_name, path=str(tdc_dir))
        df = data.get_data()
        out = pd.DataFrame(
            {
                "raw_smiles": df["Drug"].astype(str),
                "compound_name": df["Drug_ID"].astype(str),
                "endpoint": "herg_class",
                "assay_id": "CHEMBL240_herg",
                "task_type": "classification",
                "value": df["Y"].astype(float),
                "ac50_uM": np.nan,
                "domain_hint": "drug",
                "source_db": source_tag,
                "raw_record_id": df["Drug_ID"].astype(str),
            }
        )
        frames.append(out)

    combined = pd.concat(frames, ignore_index=True)
    save_table(combined, tdc_dir, "tdc_herg_long")
    logger.info("Saved %d TDC hERG records.", len(combined))
    return combined


def _make_retry_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "CardioExposome-Stage1/1.0"})
    return session


def fetch_chembl_ion_channels(raw_dir: Path, config: Dict) -> pd.DataFrame:
    """Fetch quantitative IC50/Ki records for configured ChEMBL cardiac & neurohumoral targets.

    Uses per-target caching so interrupted runs resume cleanly without re-downloading.
    """
    chembl_dir = raw_dir / "chembl"
    chembl_dir.mkdir(parents=True, exist_ok=True)
    targets_cfg = config["chembl"]["targets"]
    std_types = config["chembl"]["standard_types"]
    assay_types = set(config["chembl"]["assay_types"])
    max_records = int(config["chembl"].get("max_records_per_target", 25000))

    base_url = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    session = _make_retry_session()
    target_frames: List[pd.DataFrame] = []

    for target_key, meta in targets_cfg.items():
        cache_parquet = chembl_dir / f"chembl_{target_key}.parquet"
        cache_csv = chembl_dir / f"chembl_{target_key}.csv"
        if cache_parquet.exists():
            logger.info("Using cached ChEMBL %s from %s", target_key, cache_parquet.name)
            target_frames.append(pd.read_parquet(cache_parquet))
            continue
        if cache_csv.exists():
            logger.info("Using cached ChEMBL %s from %s", target_key, cache_csv.name)
            target_frames.append(pd.read_csv(cache_csv))
            continue

        target_id = meta["target_chembl_id"]
        axis_name = meta.get("axis", target_key)
        reg_endpoint = meta.get("regression_endpoint", f"{axis_name}_pic50")
        threshold_uM = float(meta["active_threshold_uM"])
        assay_id = f"{target_id}_{target_key}"
        logger.info("Fetching ChEMBL target %s (%s -> axis=%s, reg=%s)...", target_key, target_id, axis_name, reg_endpoint)

        offset = 0
        limit = 1000
        fetched = 0
        target_rows: List[dict] = []

        while fetched < max_records:
            params = {
                "target_chembl_id": target_id,
                "standard_type__in": ",".join(std_types),
                "standard_units": "nM",
                "limit": limit,
                "offset": offset,
            }
            resp = session.get(base_url, params=params, timeout=60)
            resp.raise_for_status()
            payload = resp.json()
            activities = payload.get("activities", [])
            if not activities:
                break

            for act in activities:
                smi = act.get("canonical_smiles")
                val = act.get("standard_value")
                rel = act.get("standard_relation")
                atype = act.get("assay_type")
                if not smi or val is None or atype not in assay_types:
                    continue
                try:
                    val_nM = float(val)
                except (TypeError, ValueError):
                    continue
                if val_nM <= 0:
                    continue

                ac50_uM = val_nM / 1000.0
                mol_id = str(act.get("molecule_chembl_id", ""))
                act_id = str(act.get("activity_id", ""))

                # Exact "=" records feed both quantitative regression (for IVIVE!) and classification
                if rel == "=":
                    target_rows.append(
                        {
                            "raw_smiles": smi,
                            "compound_name": mol_id,
                            "endpoint": reg_endpoint,
                            "assay_id": assay_id,
                            "task_type": "regression_p_activity",
                            "value": _uM_to_p_activity(ac50_uM),
                            "ac50_uM": ac50_uM,
                            "domain_hint": "drug",
                            "source_db": "chembl_curated",
                            "raw_record_id": act_id,
                        }
                    )
                    target_rows.append(
                        {
                            "raw_smiles": smi,
                            "compound_name": mol_id,
                            "endpoint": f"{axis_name}_class",
                            "assay_id": assay_id,
                            "task_type": "classification",
                            "value": 1.0 if ac50_uM <= threshold_uM else 0.0,
                            "ac50_uM": ac50_uM,
                            "domain_hint": "drug",
                            "source_db": "chembl_curated",
                            "raw_record_id": act_id,
                        }
                    )
                # Right-censored inactive records (e.g., > 10 uM or > 30 uM) safely inform classification
                elif rel in {">", ">="} and ac50_uM >= threshold_uM:
                    target_rows.append(
                        {
                            "raw_smiles": smi,
                            "compound_name": mol_id,
                            "endpoint": f"{axis_name}_class",
                            "assay_id": assay_id,
                            "task_type": "classification",
                            "value": 0.0,
                            "ac50_uM": np.nan,
                            "domain_hint": "drug",
                            "source_db": "chembl_curated",
                            "raw_record_id": act_id,
                        }
                    )
                elif rel in {"<", "<="} and ac50_uM <= threshold_uM:
                    target_rows.append(
                        {
                            "raw_smiles": smi,
                            "compound_name": mol_id,
                            "endpoint": f"{axis_name}_class",
                            "assay_id": assay_id,
                            "task_type": "classification",
                            "value": 1.0,
                            "ac50_uM": np.nan,
                            "domain_hint": "drug",
                            "source_db": "chembl_curated",
                            "raw_record_id": act_id,
                        }
                    )

            fetched += len(activities)
            offset += limit
            total_avail = payload.get("page_meta", {}).get("total_count", "?")
            logger.info("  %s progress: %d / %s raw activities...", target_key, fetched, total_avail)
            if not payload.get("page_meta", {}).get("next"):
                break
            time.sleep(0.15)

        tdf = pd.DataFrame(target_rows, columns=LONG_COLUMNS)
        save_table(tdf, chembl_dir, f"chembl_{target_key}")
        target_frames.append(tdf)
        logger.info("Finished ChEMBL %s: saved %d curated records.", target_key, len(tdf))

    df = pd.concat(target_frames, ignore_index=True) if target_frames else pd.DataFrame(columns=LONG_COLUMNS)
    save_table(df, chembl_dir, "chembl_ion_channels_long")
    return df


def load_dictrank(raw_dir: Path, config: Dict, attempt_download: bool = True) -> pd.DataFrame:
    """Load pre-resolved FDA DICTrank long table or parse/download from official FDA Excel."""
    dict_dir = raw_dir / "dictrank"
    dict_dir.mkdir(parents=True, exist_ok=True)
    # Prefer already-resolved cached table from resolve_smiles.py
    for cached in [dict_dir / "dictrank_long.parquet", dict_dir / "dictrank_long.csv"]:
        if cached.exists():
            logger.info("Using cached resolved FDA DICTrank table: %s", cached.name)
            return pd.read_parquet(cached) if cached.suffix == ".parquet" else pd.read_csv(cached)

    local_path = dict_dir / config["dictrank"]["local_filename"]

    if not local_path.exists() and attempt_download:
        url = config["dictrank"]["url"]
        logger.info("Downloading FDA DICTrank from %s ...", url)
        try:
            resp = requests.get(url, timeout=45, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            local_path.write_bytes(resp.content)
        except Exception as exc:
            logger.warning(
                "Could not auto-download FDA DICTrank (%s). "
                "Please manually place DICTrank Excel/CSV at %s.",
                exc,
                local_path,
            )
            return pd.DataFrame(columns=LONG_COLUMNS)

    if not local_path.exists():
        return pd.DataFrame(columns=LONG_COLUMNS)

    try:
        if local_path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(local_path)
        else:
            df = pd.read_csv(local_path)
    except Exception as exc:
        logger.warning(
            "Could not parse FDA DICTrank file %s (%s). "
            "It may be an HTML redirect or require `pip install openpyxl`. "
            "Remove the file and manually download the official DICTrank table from FDA.",
            local_path,
            exc,
        )
        return pd.DataFrame(columns=LONG_COLUMNS)

    # Normalize flexible FDA column names
    col_map = {c.lower().strip(): c for c in df.columns}
    smi_col = next((col_map[k] for k in col_map if "smiles" in k), None)
    rank_col = next((col_map[k] for k in col_map if "dict" in k and ("concern" in k or "rank" in k)), None)
    name_col = next((col_map[k] for k in col_map if "trade" in k or "generic" in k or "compound" in k or "name" in k), None)

    if smi_col is None or rank_col is None:
        raise ValueError(f"Unrecognized DICTrank columns: {list(df.columns)}")

    severity_map = {
        "no-dict-concern": 0.0,
        "no": 0.0,
        "less-dict-concern": 1.0,
        "less": 1.0,
        "most-dict-concern": 2.0,
        "most": 2.0,
    }

    rows: List[dict] = []
    for idx, row in df.iterrows():
        smi = str(row[smi_col]).strip()
        label_raw = str(row[rank_col]).strip().lower()
        if label_raw not in severity_map or not smi or smi.lower() == "nan":
            continue
        sev = severity_map[label_raw]
        name = str(row[name_col]) if name_col else f"DICTrank_{idx}"
        rows.append(
            {
                "raw_smiles": smi,
                "compound_name": name,
                "endpoint": "dictrank_class",
                "assay_id": "fda_dictrank_binary",
                "task_type": "classification",
                "value": 1.0 if sev >= 1.0 else 0.0,
                "ac50_uM": np.nan,
                "domain_hint": "drug",
                "source_db": "fda_dictrank",
                "raw_record_id": f"dictrank_{idx}",
            }
        )
        rows.append(
            {
                "raw_smiles": smi,
                "compound_name": name,
                "endpoint": "dictrank_severity",
                "assay_id": "fda_dictrank_severity",
                "task_type": "classification",
                "value": sev,
                "ac50_uM": np.nan,
                "domain_hint": "drug",
                "source_db": "fda_dictrank",
                "raw_record_id": f"dictrank_{idx}",
            }
        )

    out = pd.DataFrame(rows, columns=LONG_COLUMNS)
    save_table(out, dict_dir, "dictrank_long")
    logger.info("Loaded %d FDA DICTrank records.", len(out))
    return out


def load_local_toxcast_files(raw_dir: Path, config: Dict) -> pd.DataFrame:
    """Load curated EPA invitrodb v4.3 table joined with CompTox DTXSID->SMILES mapping,
    or fall back to parsing ad-hoc ToxCast CSVs containing SMILES directly.
    """
    tox_dir = raw_dir / "toxcast"
    tox_dir.mkdir(parents=True, exist_ok=True)
    interim_dir = raw_dir.parent / "interim"

    # Fast path: use pre-extracted invitrodb v4.3 curated table (already QC + Cytotox-Burst filtered!)
    v43_path = next(
        (p for p in [interim_dir / "toxcast_v43_curated_dtxsid.parquet", interim_dir / "toxcast_v43_curated_dtxsid.csv"] if p.exists()),
        None,
    )
    if v43_path is not None:
        from src.stage1_data.resolve_smiles import load_local_dtxsid_smiles_tables

        dtx_to_smi = load_local_dtxsid_smiles_tables([tox_dir, raw_dir / "screening", interim_dir])
        if dtx_to_smi:
            cur = pd.read_parquet(v43_path) if v43_path.suffix == ".parquet" else pd.read_csv(v43_path)
            cur["raw_smiles"] = cur["dsstox_substance_id"].astype(str).str.strip().map(dtx_to_smi)
            mapped = cur[cur["raw_smiles"].notna() & (cur["raw_smiles"].str.len() > 0)].copy()
            n_dtx_total = cur["dsstox_substance_id"].nunique()
            n_dtx_mapped = mapped["dsstox_substance_id"].nunique()
            logger.info(
                "Mapped %d / %d invitrodb v4.3 DTXSIDs to SMILES (%d curated rows).",
                n_dtx_mapped,
                n_dtx_total,
                len(mapped),
            )
            # Unify regression column naming with ChEMBL targets (e.g., neurohumoral -> neurohumoral_pic50)
            er_cap_uM = float(config["toxcast"].get("er_stress_max_ac50_uM", 50.0))
            axis_reg_override = {"neurohumoral": "neurohumoral_pic50"}
            rows: List[dict] = []
            er_capped_demoted = 0
            for idx, r in mapped.iterrows():
                axis = str(r["axis"])
                src = "zebrafish_hts" if axis == "zebrafish_cardio" else "toxcast_invitrodb"
                hit = float(r["hit"])
                ac50_val = float(r["ac50_uM"]) if pd.notna(r["ac50_uM"]) else np.nan
                p_act = float(r["p_activity"]) if pd.notna(r["p_activity"]) else np.nan
                # Enforce hard <= 50 uM (and finite AC50) concentration cap on er_stress_apoptosis
                if axis == "er_stress_apoptosis" and hit == 1.0:
                    if pd.isna(ac50_val) or ac50_val > er_cap_uM:
                        hit = 0.0
                        ac50_val = np.nan
                        p_act = np.nan
                        er_capped_demoted += 1
                rows.append(
                    {
                        "raw_smiles": str(r["raw_smiles"]),
                        "compound_name": str(r["chnm"]),
                        "endpoint": f"{axis}_class",
                        "assay_id": str(r["aenm"]),
                        "task_type": "classification",
                        "value": hit,
                        "ac50_uM": ac50_val if hit == 1.0 else np.nan,
                        "domain_hint": "environmental",
                        "source_db": src,
                        "raw_record_id": f"v43_{idx}",
                    }
                )
                if hit == 1.0 and pd.notna(p_act):
                    reg_ep = axis_reg_override.get(axis, f"{axis}_pac50")
                    rows.append(
                        {
                            "raw_smiles": str(r["raw_smiles"]),
                            "compound_name": str(r["chnm"]),
                            "endpoint": reg_ep,
                            "assay_id": str(r["aenm"]),
                            "task_type": "regression_p_activity",
                            "value": p_act,
                            "ac50_uM": ac50_val,
                            "domain_hint": "environmental",
                            "source_db": src,
                            "raw_record_id": f"v43_{idx}",
                        }
                    )
            out = pd.DataFrame(rows, columns=LONG_COLUMNS)
            if len(out) > 0:
                save_table(out, tox_dir, "toxcast_curated_long")
            logger.info(
                "Prepared %d long-format invitrodb v4.3 records (er_stress >%.0fuM/missing-AC50 demoted: %d).",
                len(out),
                er_cap_uM,
                er_capped_demoted,
            )
            return out
        logger.warning(
            "Found %s but no DTXSID->SMILES file in %s. "
            "Export SMILES from EPA CompTox Batch Search using data/interim/toxcast_v43_dtxsid_list.txt "
            "and save to data/raw/toxcast/comptox_dtxsid_smiles.csv.",
            v43_path.name,
            tox_dir,
        )

    csv_files = [
        p
        for p in sorted(tox_dir.glob("*.csv"))
        if not any(k in p.name.lower() for k in ["comptox_dtxsid", "toxcast_curated_long"])
    ]
    if not csv_files:
        logger.info("No local ToxCast CSV files found in %s (skipping).", tox_dir)
        return pd.DataFrame(columns=LONG_COLUMNS)

    patterns = config["toxcast"]["endpoint_assay_patterns"]
    compiled = {ep: [re.compile(p, re.IGNORECASE) for p in pats] for ep, pats in patterns.items()}
    threshold_uM = float(config["toxcast"].get("active_threshold_uM", 30.0))
    burst_cfg = config["toxcast"].get("cytotox_burst_filter", {})
    burst_enabled = bool(burst_cfg.get("enabled", True))
    min_zscore = float(burst_cfg.get("min_zscore", 3.0))
    req_below_lb = bool(burst_cfg.get("require_below_lower_bound", True))
    burst_exempt_axes = set(burst_cfg.get("exempt_axes", ["er_stress_apoptosis"]))

    rows: List[dict] = []
    burst_filtered_count = 0
    for path in csv_files:
        df = pd.read_csv(path)
        col_map = {c.lower().strip(): c for c in df.columns}
        smi_col = next((col_map[k] for k in col_map if "smiles" in k), None)
        assay_col = next((col_map[k] for k in col_map if k in {"aenm", "assay_name", "assay_component_endpoint_name"}), None)
        hit_col = next((col_map[k] for k in col_map if k in {"hitc", "hit_call", "active", "label"}), None)
        ac50_col = next((col_map[k] for k in col_map if k in {"ac50", "ac50_um", "modl_ga"}), None)
        name_col = next((col_map[k] for k in col_map if "name" in k or "chnm" in k or "dtxsid" in k), None)
        zscore_col = next((col_map[k] for k in col_map if k in {"zscore", "cytotox_zscore", "cytotoxicity_zscore"}), None)
        cyto_lb_col = next(
            (col_map[k] for k in col_map if k in {"cytotox_lower_bound_um", "cytotox_lower_bound", "cytotox_median_um"}),
            None,
        )

        if not smi_col or not assay_col:
            logger.warning("Skipping %s: missing SMILES or assay column.", path.name)
            continue

        for idx, r in df.iterrows():
            assay_name = str(r[assay_col])
            matched_ep: Optional[str] = None
            for ep, regex_list in compiled.items():
                if any(rx.search(assay_name) for rx in regex_list):
                    matched_ep = ep
                    break
            if matched_ep is None:
                continue

            smi = str(r[smi_col]).strip()
            if not smi or smi.lower() == "nan":
                continue

            cname = str(r[name_col]) if name_col else f"toxcast_{idx}"
            src = "zebrafish_hts" if matched_ep == "zebrafish_cardio" else "toxcast_invitrodb"

            ac50_val = np.nan
            if ac50_col and pd.notna(r[ac50_col]):
                try:
                    raw_val = float(r[ac50_col])
                    # ToxCast modl_ga is log10(uM); ac50 is linear uM
                    ac50_val = (10.0 ** raw_val) if ac50_col.lower() == "modl_ga" else raw_val
                except (TypeError, ValueError):
                    ac50_val = np.nan

            if hit_col and pd.notna(r[hit_col]):
                hit = 1.0 if float(r[hit_col]) >= 0.5 else 0.0
            elif pd.notna(ac50_val) and ac50_val > 0:
                hit = 1.0 if ac50_val <= threshold_uM else 0.0
            else:
                continue

            # EPA Cytotoxicity Burst filter: reject non-specific cell-death activations on selective axes
            if burst_enabled and hit == 1.0 and matched_ep not in burst_exempt_axes:
                is_burst = False
                if zscore_col and pd.notna(r[zscore_col]):
                    try:
                        if float(r[zscore_col]) < min_zscore:
                            is_burst = True
                    except (TypeError, ValueError):
                        pass
                if (
                    not is_burst
                    and req_below_lb
                    and cyto_lb_col
                    and pd.notna(r[cyto_lb_col])
                    and pd.notna(ac50_val)
                ):
                    try:
                        if ac50_val >= float(r[cyto_lb_col]):
                            is_burst = True
                    except (TypeError, ValueError):
                        pass
                if is_burst:
                    burst_filtered_count += 1
                    # Demote non-specific cytotoxicity-burst hit to 0 for specific pathway classification
                    # and exclude its AC50 from specific pathway quantitative regression.
                    hit = 0.0
                    ac50_val = np.nan

            rows.append(
                {
                    "raw_smiles": smi,
                    "compound_name": cname,
                    "endpoint": f"{matched_ep}_class",
                    "assay_id": assay_name,
                    "task_type": "classification",
                    "value": hit,
                    "ac50_uM": ac50_val if hit == 1.0 else np.nan,
                    "domain_hint": "environmental",
                    "source_db": src,
                    "raw_record_id": f"{path.stem}_{idx}",
                }
            )
            if hit == 1.0 and pd.notna(ac50_val) and ac50_val > 0:
                rows.append(
                    {
                        "raw_smiles": smi,
                        "compound_name": cname,
                        "endpoint": f"{matched_ep}_pac50",
                        "assay_id": assay_name,
                        "task_type": "regression_p_activity",
                        "value": _uM_to_p_activity(ac50_val),
                        "ac50_uM": ac50_val,
                        "domain_hint": "environmental",
                        "source_db": src,
                        "raw_record_id": f"{path.stem}_{idx}",
                    }
                )

    out = pd.DataFrame(rows, columns=LONG_COLUMNS)
    if len(out) > 0:
        save_table(out, tox_dir, "toxcast_curated_long")
    logger.info(
        "Loaded %d curated ToxCast/Zebrafish records (cytotoxicity-burst demoted: %d).",
        len(out),
        burst_filtered_count,
    )
    return out


def build_demo_dataset() -> pd.DataFrame:
    """Create a realistic mini dataset (real drugs + real environmental pollutants + edge cases)
    for offline smoke-testing standardization, PFAS/metal flagging, conflict resolution, and splits.
    """
    # (smiles, name, domain, herg_uM, mito_uM, zf_hit, dictrank_cls, source_db)
    samples = [
        # --- Drugs (classic cardiotoxicants & safe comparators, including salts & stereoisomers) ---
        ("CC(C)(C)c1ccc(C(O)CCCN2CCC(C(O)(c3ccccc3)c3ccccc3)CC2)cc1", "Terfenadine", "drug", 0.056, 12.0, 1.0, 1.0, "chembl_curated"),
        ("COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1.Cl", "Astemizole_HCl", "drug", 0.001, 8.5, 1.0, 1.0, "chembl_curated"),
        ("COc1cc(N)c(Cl)cc1C(=O)NC1CCN(CCCOc2ccc(F)cc2)CC1OC", "Cisapride", "drug", 0.0065, 25.0, 1.0, 1.0, "chembl_curated"),
        ("Cc1ccc(S(=O)(=O)N(C)CCOc2ccc(NS(C)(=O)=O)cc2)cc1", "Dofetilide_analog", "drug", 0.012, np.nan, 1.0, 1.0, "chembl_curated"),
        ("CN(C)CCC=C1c2ccccc2CCc2ccccc21.Cl", "Amitriptyline_HCl", "drug", 1.8, 15.0, 1.0, 1.0, "chembl_curated"),
        ("O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1", "Haloperidol", "drug", 0.028, 18.0, 1.0, 1.0, "chembl_curated"),
        ("COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1", "Omeprazole", "drug", 85.0, np.nan, 0.0, 0.0, "chembl_curated"),
        ("CC(=O)Oc1ccccc1C(=O)O", "Aspirin", "drug", 250.0, np.nan, 0.0, 0.0, "chembl_curated"),
        ("CN(C)C(=N)NC(=N)N.Cl", "Metformin_HCl", "drug", 500.0, np.nan, 0.0, 0.0, "chembl_curated"),
        ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", "Ibuprofen", "drug", 180.0, np.nan, 0.0, 0.0, "chembl_curated"),
        ("CC(=O)Nc1ccc(O)cc1", "Acetaminophen", "drug", 300.0, np.nan, 0.0, 0.0, "chembl_curated"),
        ("CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O", "Penicillin_G", "drug", 400.0, np.nan, 0.0, 0.0, "chembl_curated"),
        ("CCOC(=O)C1=C(C)NC(C)=C(C(=O)OC)C1c1ccccc1[N+](=O)[O-]", "Nifedipine", "drug", 45.0, np.nan, 0.0, 1.0, "chembl_curated"),
        ("COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC", "Verapamil", "drug", 0.14, 30.0, 1.0, 1.0, "chembl_curated"),
        ("CC(C)NCC(O)COc1cccc2ccccc12", "Propranolol", "drug", 3.2, 40.0, 0.0, 1.0, "chembl_curated"),
        ("Clc1ccc(C(c2ccc(Cl)cc2)n2ccnc2)cc1", "Clotrimazole_analog", "drug", 2.5, 9.0, 1.0, 0.0, "chembl_curated"),
        ("O=C1Nc2ccc(Cl)cc2C(c2ccccc2)=NC1O", "Oxazepam", "drug", 95.0, np.nan, 0.0, 0.0, "chembl_curated"),
        ("CCN(CC)CC(=O)Nc1c(C)cccc1C", "Lidocaine", "drug", 65.0, np.nan, 0.0, 1.0, "chembl_curated"),
        # --- Intentional conflict test case (same Aspirin with lower-authority conflicting label) ---
        ("CC(=O)Oc1ccccc1C(=O)O", "Aspirin_conflict_low_auth", "drug", 5.0, np.nan, np.nan, np.nan, "sider"),
        # --- Environmental Pollutants (PFAS, PAHs, bisphenols, tire additives & TP, pesticides, flame retardants) ---
        ("O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "PFOA", "environmental", 120.0, 6.2, 1.0, np.nan, "toxcast_invitrodb"),
        ("O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", "PFOS", "environmental", 80.0, 2.8, 1.0, np.nan, "toxcast_invitrodb"),
        ("CC(C)(c1ccc(O)cc1)c1ccc(O)cc1", "Bisphenol_A", "environmental", 22.0, 11.5, 1.0, np.nan, "toxcast_invitrodb"),
        ("c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34", "Benzo_a_pyrene", "environmental", 90.0, 1.5, 1.0, np.nan, "toxcast_invitrodb"),
        ("CC(C)CC(C)Nc1ccc(Nc2ccccc2)cc1", "6PPD", "environmental", 55.0, 35.0, 0.0, np.nan, "toxcast_invitrodb"),
        ("CC(C)CC(C)NC1=CC(=O)C(Nc2ccccc2)=CC1=O", "6PPD_quinone", "environmental", 8.5, 0.9, 1.0, np.nan, "toxcast_invitrodb"),
        ("CCOP(=S)(OCC)Oc1nc(Cl)c(Cl)cc1Cl", "Chlorpyrifos", "environmental", 35.0, 4.1, 1.0, np.nan, "toxcast_invitrodb"),
        ("Oc1cc(Cl)ccc1Oc1ccc(Cl)cc1Cl", "Triclosan", "environmental", 6.8, 2.1, 1.0, np.nan, "toxcast_invitrodb"),
        ("CCCCC(CC)COC(=O)c1ccccc1C(=O)OCC(CC)CCCC", "DEHP", "environmental", 150.0, 45.0, 0.0, np.nan, "toxcast_invitrodb"),
        ("Brc1ccc(Oc2ccc(Br)cc2Br)c(Br)c1", "BDE_47", "environmental", 60.0, 3.4, 1.0, np.nan, "toxcast_invitrodb"),
        ("O=P(OCCCl)(OCCCl)OCCCl", "TCEP", "environmental", 200.0, 65.0, 0.0, np.nan, "toxcast_invitrodb"),
        ("Cc1ccc(O)cc1", "p_Cresol", "environmental", 300.0, 80.0, 0.0, np.nan, "toxcast_invitrodb"),
        # --- Edge cases to test audit filtering ---
        ("[Cd+2].[Cl-].[Cl-]", "Cadmium_chloride", "environmental", 5.0, 1.0, 1.0, np.nan, "toxcast_invitrodb"),
        ("CCCC[Sn](CCCC)(CCCC)O", "Tributyltin_hydroxide", "environmental", 0.5, 0.1, 1.0, np.nan, "toxcast_invitrodb"),
        ("INVALID_SMILES###", "Bad_Entry", "environmental", 1.0, 1.0, 1.0, np.nan, "toxcast_invitrodb"),
    ]

    rows: List[dict] = []
    for i, (smi, name, dom, herg_uM, mito_uM, zf_hit, dict_cls, src) in enumerate(samples):
        if pd.notna(herg_uM):
            rows.append(
                {
                    "raw_smiles": smi,
                    "compound_name": name,
                    "endpoint": "herg_pic50",
                    "assay_id": "CHEMBL240_herg",
                    "task_type": "regression_p_activity",
                    "value": _uM_to_p_activity(herg_uM),
                    "ac50_uM": herg_uM,
                    "domain_hint": dom,
                    "source_db": src,
                    "raw_record_id": f"demo_herg_reg_{i}",
                }
            )
            rows.append(
                {
                    "raw_smiles": smi,
                    "compound_name": name,
                    "endpoint": "herg_class",
                    "assay_id": "CHEMBL240_herg",
                    "task_type": "classification",
                    "value": 1.0 if herg_uM <= 10.0 else 0.0,
                    "ac50_uM": herg_uM,
                    "domain_hint": dom,
                    "source_db": src,
                    "raw_record_id": f"demo_herg_cls_{i}",
                }
            )
        if pd.notna(mito_uM):
            rows.append(
                {
                    "raw_smiles": smi,
                    "compound_name": name,
                    "endpoint": "mito_mmp_pac50",
                    "assay_id": "TOX21_MMP_ratio_down",
                    "task_type": "regression_p_activity",
                    "value": _uM_to_p_activity(mito_uM),
                    "ac50_uM": mito_uM,
                    "domain_hint": dom,
                    "source_db": src,
                    "raw_record_id": f"demo_mito_reg_{i}",
                }
            )
            rows.append(
                {
                    "raw_smiles": smi,
                    "compound_name": name,
                    "endpoint": "mito_mmp_class",
                    "assay_id": "TOX21_MMP_ratio_down",
                    "task_type": "classification",
                    "value": 1.0 if mito_uM <= 30.0 else 0.0,
                    "ac50_uM": mito_uM,
                    "domain_hint": dom,
                    "source_db": src,
                    "raw_record_id": f"demo_mito_cls_{i}",
                }
            )
        if pd.notna(zf_hit):
            rows.append(
                {
                    "raw_smiles": smi,
                    "compound_name": name,
                    "endpoint": "zebrafish_cardio_class",
                    "assay_id": "Tanguay_ZF_120hpf_PE",
                    "task_type": "classification",
                    "value": zf_hit,
                    "ac50_uM": np.nan,
                    "domain_hint": dom,
                    "source_db": "zebrafish_hts" if dom == "environmental" else src,
                    "raw_record_id": f"demo_zf_{i}",
                }
            )
        if pd.notna(dict_cls):
            rows.append(
                {
                    "raw_smiles": smi,
                    "compound_name": name,
                    "endpoint": "dictrank_class",
                    "assay_id": "fda_dictrank_binary",
                    "task_type": "classification",
                    "value": dict_cls,
                    "ac50_uM": np.nan,
                    "domain_hint": "drug",
                    "source_db": "fda_dictrank",
                    "raw_record_id": f"demo_dict_{i}",
                }
            )

    # Multi-assay axis aggregation showcase (Layer 2/3 new axes: vascular_endothelial, inflammation_fibrosis,
    # er_stress_apoptosis, neurohumoral) - two complementary BioMAP assays for Benzo[a]pyrene & 6PPD-quinone
    # must aggregate to the most sensitive pAC50 (min AC50) rather than being flagged as a conflict.
    axis_extra = [
        # (smiles, name, endpoint, assay_id, ac50_uM, dom, src)
        ("c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34", "Benzo_a_pyrene", "vascular_endothelial", "BSK_3C_VCAM1", 12.0, "environmental", "toxcast_invitrodb"),
        ("c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34", "Benzo_a_pyrene", "vascular_endothelial", "BSK_CASM3C_uPAR", 0.8, "environmental", "toxcast_invitrodb"),
        ("CC(C)CC(C)NC1=CC(=O)C(Nc2ccccc2)=CC1=O", "6PPD_quinone", "vascular_endothelial", "BSK_3C_VCAM1", 1.2, "environmental", "toxcast_invitrodb"),
        ("CC(C)CC(C)NC1=CC(=O)C(Nc2ccccc2)=CC1=O", "6PPD_quinone", "inflammation_fibrosis", "TOX21_NFkB_BLA", 2.5, "environmental", "toxcast_invitrodb"),
        ("CC(C)CC(C)NC1=CC(=O)C(Nc2ccccc2)=CC1=O", "6PPD_quinone", "er_stress_apoptosis", "TOX21_Casp3_7", 1.8, "environmental", "toxcast_invitrodb"),
        ("CC(C)NCC(O)COc1cccc2ccccc12", "Propranolol", "neurohumoral", "CHEMBL213_adrb1", 0.005, "drug", "chembl_curated"),
        ("CC(C)NCC(O)COc1cccc2ccccc12", "Propranolol", "neurohumoral", "CHEMBL210_adrb2", 0.002, "drug", "chembl_curated"),
    ]
    for j, (smi, name, axis, aid, ac50_uM, dom, src) in enumerate(axis_extra):
        suffix = "pic50" if src == "chembl_curated" else "pac50"
        rows.append(
            {
                "raw_smiles": smi,
                "compound_name": name,
                "endpoint": f"{axis}_{suffix}",
                "assay_id": aid,
                "task_type": "regression_p_activity",
                "value": _uM_to_p_activity(ac50_uM),
                "ac50_uM": ac50_uM,
                "domain_hint": dom,
                "source_db": src,
                "raw_record_id": f"demo_axis_reg_{j}",
            }
        )
        rows.append(
            {
                "raw_smiles": smi,
                "compound_name": name,
                "endpoint": f"{axis}_class",
                "assay_id": aid,
                "task_type": "classification",
                "value": 1.0 if ac50_uM <= 30.0 else 0.0,
                "ac50_uM": ac50_uM,
                "domain_hint": dom,
                "source_db": src,
                "raw_record_id": f"demo_axis_cls_{j}",
            }
        )

    return pd.DataFrame(rows, columns=LONG_COLUMNS)
