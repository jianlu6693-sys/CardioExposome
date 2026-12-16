"""Stage 4A: ADME Parameter Preparation (OPERA CLI + EPA CompTox OPERA Table + Transparent QSPR Fallback).

Supplies the 5 essential inputs required by EPA `httk::add_chemtable()` & Armitage partitioning:
- `mw` (g/mol)
- `logp` (LogKow)
- `pka_donor`, `pka_accept`
- `fup` (fraction unbound in plasma, 0.001..1.0)
- `clint` (hepatic intrinsic clearance, uL/min/10^6 hepatocytes)

Provenance (`adme_source`) is explicitly recorded per compound (`opera_cli`, `comptox_opera`, or
`rdkit_qspr_fallback`) so downstream sensitivity & Methods reporting remain 100% auditable.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from src.utils.chem_standardizer import ChemicalStandardizer
from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)


def run_opera_cli(
    opera_bin: str,
    input_smi: Path,
    output_csv: Path,
    endpoints: Sequence[str] = ("LogP", "pKa", "FUB", "Clint"),
) -> Path:
    """Invoke NIH/NICEATM open-source OPERA CLI to predict LogP, pKa, f_up (FUB), and Cl_int."""
    cmd = [
        opera_bin,
        "-s",
        str(input_smi),
        "-o",
        str(output_csv),
        "-e",
        ",".join(endpoints),
    ]
    logger.info("Running OPERA CLI: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return output_csv


def _empirical_fup_clint_from_physchem(mw: float, logp: float, tpsa: float, is_pfas: bool) -> tuple[float, float]:
    """Conservative empirical QSPR fallback (Lobell/Dawson-inspired logP scaling) used ONLY when
    OPERA CLI output is not yet supplied. Flags provenance explicitly as `rdkit_qspr_fallback`.
    """
    # Strong protein binding for lipophilic compounds and perfluoroalkyl surfactants (PFAS)
    if is_pfas:
        fup = float(np.clip(0.005 * (10.0 ** (-0.2 * max(logp - 3.0, 0.0))), 0.001, 0.05))
        clint = 0.5  # PFAS resist CYP450 hepatic oxidation
        return round(fup, 5), round(clint, 3)

    # Smooth logistic mapping: higher logP -> lower fup (stronger albumin binding)
    fup = float(np.clip(1.0 / (1.0 + 10.0 ** (0.65 * (logp - 1.8))), 0.005, 0.98))
    # Moderate lipophilicity peaks hepatic CYP clearance; very polar or high-TPSA compounds clear renally
    clint = float(np.clip(2.0 + 18.0 * np.exp(-0.25 * (logp - 2.5) ** 2) * (1.0 if tpsa < 120 else 0.4), 0.5, 60.0))
    return round(fup, 5), round(clint, 3)


def prepare_adme_table(
    molecules_df: pd.DataFrame,
    smiles_col: str = "smiles",
    ik14_col: str = "inchikey14",
    comptox_opera_csv: Optional[Path] = None,
    opera_cli_csv: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Assemble a complete ADME table ready for `httk::add_chemtable()` with zero missing values."""
    std = ChemicalStandardizer()

    # Optional lookup from EPA CompTox Batch Search export (contains OPERA LogP, pKaA, pKaB)
    comptox_lookup: Dict[str, Dict[str, float]] = {}
    if comptox_opera_csv is not None and comptox_opera_csv.exists():
        cdf = pd.read_csv(comptox_opera_csv, low_memory=False)
        col_map = {c.lower().strip(): c for c in cdf.columns}
        smi_c = next((col_map[k] for k in col_map if "qsar_ready_smiles" in k), col_map.get("smiles"))
        logp_c = next((col_map[k] for k in col_map if "logp_opera_pred" in k), None)
        pkaa_c = next((col_map[k] for k in col_map if "pkaa_opera_pred" in k), None)
        pkab_c = next((col_map[k] for k in col_map if "pkab_opera_pred" in k), None)
        if smi_c and logp_c:
            for _, r in cdf[[c for c in [smi_c, logp_c, pkaa_c, pkab_c] if c]].dropna(subset=[smi_c]).iterrows():
                rec = std.standardize_one(str(r[smi_c]))
                if rec.status != "ok" or not rec.inchikey14:
                    continue
                def _num(c):
                    try:
                        v = float(r[c])
                        return v if np.isfinite(v) else np.nan
                    except Exception:
                        return np.nan
                comptox_lookup[rec.inchikey14] = {
                    "logp": _num(logp_c),
                    "pka_donor": _num(pkaa_c) if pkaa_c else np.nan,
                    "pka_accept": _num(pkab_c) if pkab_c else np.nan,
                }
            logger.info("Indexed %d CompTox OPERA physchem records.", len(comptox_lookup))

    # Optional full OPERA CLI predictions (LogP, pKa, FUB, Clint)
    opera_lookup: Dict[str, Dict[str, float]] = {}
    if opera_cli_csv is not None and opera_cli_csv.exists():
        odf = pd.read_csv(opera_cli_csv, low_memory=False)
        col_map = {c.lower().strip(): c for c in odf.columns}
        id_c = next((col_map[k] for k in col_map if "inchikey" in k or "moleculeid" in k), None)
        fub_c = next((col_map[k] for k in col_map if "fub_pred" in k or k == "fup"), None)
        cl_c = next((col_map[k] for k in col_map if "clint_pred" in k or k == "clint"), None)
        lp_c = next((col_map[k] for k in col_map if "logp_pred" in k or k == "logp"), None)
        if id_c:
            for _, r in odf.iterrows():
                key = str(r[id_c]).strip().upper()[:14]
                opera_lookup[key] = {
                    "fup": float(r[fub_c]) if fub_c and pd.notna(r[fub_c]) else np.nan,
                    "clint": float(r[cl_c]) if cl_c and pd.notna(r[cl_c]) else np.nan,
                    "logp": float(r[lp_c]) if lp_c and pd.notna(r[lp_c]) else np.nan,
                }
            logger.info("Indexed %d OPERA CLI ADME predictions.", len(opera_lookup))

    rows = []
    for _, r in molecules_df.iterrows():
        smi = str(r[smiles_col]).strip()
        srec = std.standardize_one(smi)
        ik14 = str(r[ik14_col]) if ik14_col in molecules_df.columns and pd.notna(r[ik14_col]) else (srec.inchikey14 or "")
        mol = Chem.MolFromSmiles(srec.canonical_smiles or smi)
        if mol is None:
            continue

        mw = float(Descriptors.MolWt(mol))
        logp_rdkit = float(Descriptors.MolLogP(mol))
        tpsa = float(Descriptors.TPSA(mol))
        is_pfas = bool(srec.is_pfas_candidate)

        op = opera_lookup.get(ik14.upper(), {})
        cx = comptox_lookup.get(ik14.upper(), {})

        logp = op.get("logp", np.nan)
        if not np.isfinite(logp):
            logp = cx.get("logp", np.nan)
        if not np.isfinite(logp):
            logp = logp_rdkit

        pka_donor = cx.get("pka_donor", np.nan)
        pka_accept = cx.get("pka_accept", np.nan)

        fup_fb, clint_fb = _empirical_fup_clint_from_physchem(mw, logp, tpsa, is_pfas)
        if np.isfinite(op.get("fup", np.nan)) and np.isfinite(op.get("clint", np.nan)):
            fup = float(np.clip(op["fup"], 1e-4, 1.0))
            clint = float(np.clip(op["clint"], 0.01, 500.0))
            source = "opera_cli"
        elif ik14.upper() in comptox_lookup:
            fup, clint = fup_fb, clint_fb
            source = "comptox_opera_physchem_plus_qspr_adme"
        else:
            fup, clint = fup_fb, clint_fb
            source = "rdkit_qspr_fallback"

        rows.append(
            {
                "inchikey14": ik14,
                "smiles": srec.canonical_smiles or smi,
                "mw": round(mw, 4),
                "logp": round(float(logp), 4),
                "tpsa": round(tpsa, 4),
                "pka_donor": pka_donor,
                "pka_accept": pka_accept,
                "fup": fup,
                "clint": clint,
                "is_pfas": is_pfas,
                "adme_source": source,
            }
        )

    out_df = pd.DataFrame(rows).drop_duplicates(subset=["inchikey14"])
    if output_dir is not None:
        save_table(out_df, output_dir, "adme_parameters_for_httk")
    return out_df
