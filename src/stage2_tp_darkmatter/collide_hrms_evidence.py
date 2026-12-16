"""InChIKey-14 Connectivity-Layer Collision against Real-World HRMS & Exposome Libraries.

Why InChIKey-14 (first block) instead of full 27-char InChIKey?
- High-resolution mass spectrometry (HRMS) suspect lists (MassBank, GNPS, NORMAN SusDat) and
  in silico TP generators frequently omit or differ in stereochemical annotations.
- Matching on `InChIKey[:14]` captures 100% of planar constitutional matches while flagging exact
  27-char stereoisomer matches separately for downstream audit.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Set, Tuple

import pandas as pd
from rdkit import Chem
from rdkit.Chem import inchi

from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)


def _extract_inchikeys_from_library(path: Path) -> Tuple[Set[str], Set[str]]:
    """Extract sets of (inchikey14, full_inchikey27) from any CSV/TSV reference library."""
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(path, sep=sep, low_memory=False)
    col_map = {c.lower().strip(): c for c in df.columns}

    ik_col = next((col_map[k] for k in col_map if "inchikey" in k), None)
    smi_col = next((col_map[k] for k in col_map if "smiles" in k), None)

    ik14_set: Set[str] = set()
    ik27_set: Set[str] = set()

    if ik_col is not None:
        for val in df[ik_col].dropna().astype(str):
            val = val.strip().upper()
            if len(val) >= 14:
                ik14_set.add(val[:14])
            if len(val) >= 27:
                ik27_set.add(val[:27])
    elif smi_col is not None:
        for smi in df[smi_col].dropna().astype(str).unique():
            mol = Chem.MolFromSmiles(smi.strip())
            if mol is None:
                continue
            try:
                ik = inchi.MolToInchiKey(mol)
                if ik and len(ik) >= 14:
                    ik14_set.add(ik[:14])
                    ik27_set.add(ik[:27])
            except Exception:
                continue
    else:
        logger.warning("Skipping reference library %s: no InChIKey or SMILES column.", path.name)

    return ik14_set, ik27_set


def collide_tps_with_hrms_libraries(
    tp_df: pd.DataFrame,
    reference_dir: Path,
    output_dir: Path,
    in_memory_references: Dict[str, Set[str]] | None = None,
) -> Tuple[pd.DataFrame, Dict]:
    """Cross-match generated TPs against real-world HRMS/Exposome libraries by InChIKey-14.

    Scans `reference_dir` for `*.csv` and `*.tsv` files (e.g., `norman_susdat.csv`,
    `blood_exposome.csv`, `massbank.csv`, `gnps.csv`, `gci_tps.csv`).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    ref_ik14_map: Dict[str, Set[str]] = {}
    ref_ik27_map: Dict[str, Set[str]] = {}

    if reference_dir.exists():
        for path in sorted(list(reference_dir.glob("*.csv")) + list(reference_dir.glob("*.tsv"))):
            lib_name = path.stem.lower()
            # Exclude exposure prediction tables & summary files from HRMS detection libraries
            if lib_name.startswith("expocast") or "summary" in lib_name:
                logger.info("Skipping non-HRMS file in reference_dir: %s", path.name)
                continue
            ik14_s, ik27_s = _extract_inchikeys_from_library(path)
            if ik14_s:
                ref_ik14_map[lib_name] = ik14_s
                ref_ik27_map[lib_name] = ik27_s
                logger.info("Loaded reference library '%s': %d unique InChIKey-14.", lib_name, len(ik14_s))

    if in_memory_references:
        for lib_name, ik14_s in in_memory_references.items():
            ref_ik14_map[lib_name] = {k[:14].upper() for k in ik14_s if len(k) >= 14}

    df = tp_df.copy()
    if len(df) == 0:
        return df, {"n_tp_edges": 0, "n_ms_detected": 0}

    matched_sources = []
    exact27_flags = []
    for _, row in df.iterrows():
        ik14 = str(row["tp_inchikey14"]).upper()
        ik27 = str(row.get("tp_inchikey", "")).upper()
        hits = [lib for lib, s in ref_ik14_map.items() if ik14 in s]
        matched_sources.append(";".join(sorted(hits)))
        exact27_flags.append(any(ik27 in ref_ik27_map.get(lib, set()) for lib in hits))

    df["ms_evidence_sources"] = matched_sources
    df["ms_evidence_count"] = [len(s.split(";")) if s else 0 for s in matched_sources]
    df["ms_detected_flag"] = df["ms_evidence_count"] > 0
    df["ms_external_hrms_flag"] = [
        any(tok not in {"", "epa_comptox_toxcast_registered"} for tok in s.split(";")) for s in matched_sources
    ]
    df["ms_exact_stereo_match"] = exact27_flags

    save_table(df, output_dir, "tp_master_with_ms_evidence")

    per_lib_counts = {
        lib: int(df["ms_evidence_sources"].str.contains(lib, na=False).sum()) for lib in sorted(ref_ik14_map.keys())
    }
    summary = {
        "n_tp_edges": int(len(df)),
        "n_unique_tp_ik14": int(df["tp_inchikey14"].nunique()),
        "origin_counts": df["tp_origin"].value_counts().to_dict(),
        "reaction_class_counts": df["reaction_class"].value_counts().to_dict(),
        "reference_libraries_loaded": sorted(ref_ik14_map.keys()),
        "per_library_matched_edges": per_lib_counts,
        "n_ms_detected_edges": int(df["ms_detected_flag"].sum()),
        "n_unique_ms_detected_tp_ik14": int(df.loc[df["ms_detected_flag"], "tp_inchikey14"].nunique()),
        "n_external_hrms_edges": int(df["ms_external_hrms_flag"].sum()),
        "n_unique_external_hrms_tp_ik14": int(df.loc[df["ms_external_hrms_flag"], "tp_inchikey14"].nunique()),
    }
    (output_dir / "tp_collision_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "InChIKey-14 collision complete: %d / %d unique TPs matched real-world reference libraries.",
        summary["n_unique_ms_detected_tp_ik14"],
        summary["n_unique_tp_ik14"],
    )
    return df, summary
