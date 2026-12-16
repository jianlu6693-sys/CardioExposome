"""Stage 2 CLI Runner: Generate Environmental/Hepatic TPs + InChIKey-14 HRMS Collision.

Examples:
    # Offline smoke test on representative high-priority environmental parents (6PPD, Chlorpyrifos, BPA, DEHP, BaP)
    python scripts/run_stage2_tp_pipeline.py --demo

    # Run on a real screening parent table placed in data/raw/screening/parents.csv
    python scripts/run_stage2_tp_pipeline.py --parents-csv data/raw/screening/parents.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage2_tp_darkmatter.collide_hrms_evidence import collide_tps_with_hrms_libraries
from src.stage2_tp_darkmatter.generate_tps import generate_curated_tps
from src.utils.chem_standardizer import ChemicalStandardizer


def _build_demo_parents_and_refs():
    parents = pd.DataFrame(
        [
            {"compound_name": "6PPD", "canonical_smiles": "CC(C)CC(C)Nc1ccc(Nc2ccccc2)cc1", "is_high_freq": True},
            {"compound_name": "Chlorpyrifos", "canonical_smiles": "CCOP(=S)(OCC)Oc1nc(Cl)c(Cl)cc1Cl", "is_high_freq": True},
            {"compound_name": "Bisphenol_A", "canonical_smiles": "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1", "is_high_freq": True},
            {"compound_name": "DEHP", "canonical_smiles": "CCCCC(CC)COC(=O)c1ccccc1C(=O)OCC(CC)CCCC", "is_high_freq": True},
            {"compound_name": "Benzo_a_pyrene", "canonical_smiles": "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34", "is_high_freq": True},
            {"compound_name": "Hydroquinone", "canonical_smiles": "Oc1ccc(O)cc1", "is_high_freq": True},
        ]
    )
    # Build realistic in-memory HRMS reference hits (6PPD-quinone, Chlorpyrifos-oxon, MEHP, p-Benzoquinone)
    std = ChemicalStandardizer()
    known_detected = [
        "CC(C)CC(C)NC1=CC(=O)C(Nc2ccccc2)=CC1=O",            # 6PPD-quinone (environmental)
        "CCOP(=O)(OCC)Oc1nc(Cl)c(Cl)cc1Cl",                  # Chlorpyrifos-oxon (hepatic/env)
        "CCCCC(CC)COC(=O)c1ccccc1C(=O)O",                    # MEHP (phthalate monoester metabolite)
        "O=C1C=CC(=O)C=C1",                                  # p-Benzoquinone (2-step oxidation)
    ]
    ref_iks = {std.standardize_one(s).inchikey14 for s in known_detected}
    return parents, {"norman_susdat_demo": ref_iks}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run Stage 2 Transformation Product & InChIKey-14 Collision pipeline.")
    parser.add_argument("--demo", action="store_true", help="Run offline demo on high-priority environmental parents.")
    parser.add_argument("--parents-csv", type=Path, default=None, help="CSV/Parquet with parent SMILES.")
    parser.add_argument("--smiles-col", type=str, default="canonical_smiles")
    parser.add_argument("--reference-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "screening")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "stage2_tps")
    args = parser.parse_args()

    in_mem_refs = None
    if args.demo:
        parents_df, in_mem_refs = _build_demo_parents_and_refs()
        out_dir = args.output_dir / "demo"
        high_freq_col = "is_high_freq"
    else:
        if args.parents_csv is None or not args.parents_csv.exists():
            raise FileNotFoundError("Please pass --parents-csv <path> or run with --demo.")
        parents_df = (
            pd.read_parquet(args.parents_csv)
            if args.parents_csv.suffix.lower() == ".parquet"
            else pd.read_csv(args.parents_csv)
        )
        out_dir = args.output_dir
        high_freq_col = "is_high_freq" if "is_high_freq" in parents_df.columns else None

    tp_df = generate_curated_tps(
        parents_df,
        smiles_col=args.smiles_col,
        high_freq_col=high_freq_col,
        enable_targeted_step2=True,
    )
    _, summary = collide_tps_with_hrms_libraries(
        tp_df,
        reference_dir=args.reference_dir,
        output_dir=out_dir,
        in_memory_references=in_mem_refs,
    )
    print("\n================ STAGE 2 TP COLLISION SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
