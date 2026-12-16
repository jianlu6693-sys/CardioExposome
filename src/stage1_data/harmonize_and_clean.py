"""Harmonize, deduplicate, resolve label conflicts, and pivot multi-scale cardiotoxicity data.

Key guarantees:
- Aggregates all replicates strictly by `inchikey14` (connectivity layer) to prevent stereoisomer/salt leakage.
- Resolves binary label conflicts via explicit source authority hierarchy; drops unresolved equal-authority conflicts.
- Aggregates quantitative regression values (pIC50/pAC50) via authority-filtered median and drops high-variance (>1.0 log) conflicts.
- Preserves metal/organometallic records in a dedicated `organometallic_registry.parquet` rather than silently discarding them.
- Accurately tags compound domain (`drug`, `environmental`, `dual`) so `dual` compounds never leak into Drug->Env OOD tests.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.utils.chem_standardizer import ChemicalStandardizer
from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)


def _resolve_domain(domain_series: pd.Series) -> str:
    doms = set(d for d in domain_series.dropna().astype(str) if d in {"drug", "environmental"})
    if doms == {"drug", "environmental"}:
        return "dual"
    if "drug" in doms:
        return "drug"
    if "environmental" in doms:
        return "environmental"
    return "unknown"


def harmonize_and_clean(
    long_df: pd.DataFrame,
    config: Dict,
    output_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Standardize SMILES, separate metals/rejects, resolve conflicts, and output master + wide multi-task tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    std_cfg = config["standardization"]
    conf_cfg = config["conflict_resolution"]
    authority_map: Dict[str, int] = conf_cfg["source_authority"]
    max_reg_std = float(conf_cfg.get("regression_max_std_log10", 1.0))
    drop_unresolved = bool(conf_cfg.get("drop_unresolved_conflicts", True))
    axis_agg_mode = str(conf_cfg.get("axis_aggregation_mode", "most_sensitive")).lower()

    standardizer = ChemicalStandardizer(
        keep_stereochemistry=bool(std_cfg.get("keep_stereochemistry", True)),
        canonicalize_tautomer=bool(std_cfg.get("canonicalize_tautomer", False)),
        min_heavy_atoms=int(std_cfg.get("min_heavy_atoms", 3)),
        max_mw=float(std_cfg.get("max_mw", 1200.0)),
        exclude_metals_from_qsar=bool(std_cfg.get("exclude_metals_from_qsar", True)),
        exclude_mixtures=bool(std_cfg.get("exclude_mixtures", True)),
    )

    unique_smiles = long_df["raw_smiles"].dropna().astype(str).unique().tolist()
    logger.info("Standardizing %d unique raw SMILES...", len(unique_smiles))
    std_df = standardizer.standardize_batch(unique_smiles)

    merged = long_df.merge(std_df, on="raw_smiles", how="left")

    # Audit counts of standardization outcomes
    status_counts = merged["status"].value_counts().to_dict()

    # Save metal / inorganic / organometallic records separately for reporting & metal toxicity awareness
    metal_df = merged[merged["status"].isin(["inorganic", "organometallic_or_metal"])].copy()
    if len(metal_df) > 0:
        save_table(metal_df, output_dir, "organometallic_registry")

    valid_df = merged[merged["status"] == "ok"].copy()
    valid_df["authority"] = valid_df["source_db"].map(authority_map).fillna(10).astype(int)

    # Resolve compound-level metadata & domain by inchikey14
    master_rows = []
    for ik14, grp in valid_df.groupby("inchikey14", sort=True):
        # Pick highest-authority representative structure
        rep = grp.sort_values("authority", ascending=False).iloc[0]
        master_rows.append(
            {
                "inchikey14": ik14,
                "inchikey": rep["inchikey"],
                "canonical_smiles": rep["canonical_smiles"],
                "flat_smiles": rep["flat_smiles"],
                "murcko_scaffold": rep["murcko_scaffold"],
                "compound_name": rep["compound_name"],
                "domain": _resolve_domain(grp["domain_hint"]),
                "is_pfas_candidate": bool(grp["is_pfas_candidate"].any()),
                "has_metal": bool(grp["has_metal"].any()),
                "mw": float(rep["mw"]),
                "logp": float(rep["logp"]),
                "tpsa": float(rep["tpsa"]),
                "hbd": int(rep["hbd"]),
                "hba": int(rep["hba"]),
                "rotatable_bonds": int(rep["rotatable_bonds"]),
                "heavy_atoms": int(rep["heavy_atoms"]),
                "fluorine_count": int(rep["fluorine_count"]),
                "halogen_count": int(rep["halogen_count"]),
                "sources": ";".join(sorted(grp["source_db"].dropna().unique().tolist())),
            }
        )
    compounds_master = pd.DataFrame(master_rows)

    if "assay_id" not in valid_df.columns:
        valid_df["assay_id"] = valid_df["endpoint"]
    else:
        valid_df["assay_id"] = valid_df["assay_id"].fillna(valid_df["endpoint"]).astype(str)

    # Step A: Intra-assay replicate conflict resolution per (inchikey14, endpoint, assay_id)
    # Different assays within the same mechanistic axis represent complementary biological markers
    # (e.g., BSK_3C_VCAM1 vs BSK_CASM3C_uPAR) and must NOT be treated as replicate conflicts.
    assay_resolved_records = []
    conflict_log = []

    for (ik14, endpoint, assay_id), grp in valid_df.groupby(
        ["inchikey14", "endpoint", "assay_id"], sort=False
    ):
        task_type = grp["task_type"].iloc[0]
        max_auth = grp["authority"].max()
        top_grp = grp[grp["authority"] == max_auth]

        if task_type == "classification":
            unique_vals = sorted(top_grp["value"].dropna().unique().tolist())
            all_unique_vals = sorted(grp["value"].dropna().unique().tolist())
            if len(unique_vals) == 1:
                resolved_val = float(unique_vals[0])
                if len(all_unique_vals) > 1:
                    conflict_log.append(
                        {
                            "inchikey14": ik14,
                            "endpoint": endpoint,
                            "assay_id": assay_id,
                            "task_type": task_type,
                            "resolution": "resolved_by_authority",
                            "all_values": all_unique_vals,
                            "chosen_value": resolved_val,
                            "chosen_authority": int(max_auth),
                        }
                    )
                assay_resolved_records.append(
                    {
                        "inchikey14": ik14,
                        "endpoint": endpoint,
                        "assay_id": assay_id,
                        "task_type": task_type,
                        "value": resolved_val,
                    }
                )
            else:
                conflict_log.append(
                    {
                        "inchikey14": ik14,
                        "endpoint": endpoint,
                        "assay_id": assay_id,
                        "task_type": task_type,
                        "resolution": "dropped_equal_authority_conflict" if drop_unresolved else "kept_max",
                        "all_values": unique_vals,
                        "chosen_value": None if drop_unresolved else float(max(unique_vals)),
                        "chosen_authority": int(max_auth),
                    }
                )
                if not drop_unresolved:
                    assay_resolved_records.append(
                        {
                            "inchikey14": ik14,
                            "endpoint": endpoint,
                            "assay_id": assay_id,
                            "task_type": task_type,
                            "value": float(max(unique_vals)),
                        }
                    )
        else:
            # Regression (pIC50 / pAC50) within the same assay
            vals = top_grp["value"].dropna().astype(float).values
            if len(vals) == 0:
                continue
            std_val = float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0
            if std_val > max_reg_std and drop_unresolved:
                conflict_log.append(
                    {
                        "inchikey14": ik14,
                        "endpoint": endpoint,
                        "assay_id": assay_id,
                        "task_type": task_type,
                        "resolution": "dropped_high_variance_regression",
                        "std_log10": round(std_val, 4),
                        "n_replicates": int(len(vals)),
                    }
                )
                continue
            assay_resolved_records.append(
                {
                    "inchikey14": ik14,
                    "endpoint": endpoint,
                    "assay_id": assay_id,
                    "task_type": task_type,
                    "value": float(np.median(vals)),
                }
            )

    # Step B: Inter-assay axis aggregation per (inchikey14, endpoint)
    assay_resolved_df = pd.DataFrame(assay_resolved_records)
    resolved_records = []
    if len(assay_resolved_df) > 0:
        for (ik14, endpoint), grp in assay_resolved_df.groupby(["inchikey14", "endpoint"], sort=False):
            task_type = grp["task_type"].iloc[0]
            vals = grp["value"].astype(float).values
            if task_type == "classification":
                # Conservative axis-level binary call: active if any high-confidence assay in the axis is active
                agg_val = float(np.max(vals))
            else:
                if axis_agg_mode == "median":
                    agg_val = float(np.median(vals))
                else:
                    # Default "most_sensitive": max(pAC50) == min(AC50 in uM), conservative for IVIVE
                    agg_val = float(np.max(vals))
            resolved_records.append({"inchikey14": ik14, "endpoint": endpoint, "value": agg_val})

    resolved_df = pd.DataFrame(resolved_records)
    if len(resolved_df) > 0:
        wide_endpoints = resolved_df.pivot(index="inchikey14", columns="endpoint", values="value").reset_index()
        multitask_df = compounds_master.merge(wide_endpoints, on="inchikey14", how="left")
    else:
        multitask_df = compounds_master.copy()

    save_table(compounds_master, output_dir, "compounds_master")
    save_table(multitask_df, output_dir, "cardiotox_multitask")

    conflict_df = pd.DataFrame(conflict_log)
    if len(conflict_df) > 0:
        conflict_df.to_csv(output_dir / "conflict_audit_log.csv", index=False)

    summary = {
        "n_raw_rows": int(len(long_df)),
        "n_unique_raw_smiles": int(len(unique_smiles)),
        "standardization_status_counts": status_counts,
        "n_organometallic_or_inorganic_rows": int(len(metal_df)),
        "n_unique_clean_compounds_ik14": int(len(compounds_master)),
        "domain_counts": compounds_master["domain"].value_counts().to_dict(),
        "n_pfas_candidates": int(compounds_master["is_pfas_candidate"].sum()),
        "n_conflicts_logged": int(len(conflict_log)),
        "endpoints": [c for c in multitask_df.columns if c not in compounds_master.columns],
    }
    (output_dir / "harmonization_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Harmonized %d unique clean compounds (domains=%s, PFAS=%d, conflicts=%d).",
        summary["n_unique_clean_compounds_ik14"],
        summary["domain_counts"],
        summary["n_pfas_candidates"],
        summary["n_conflicts_logged"],
    )
    return compounds_master, multitask_df, summary
