"""End-to-end Stage 1 pipeline runner: download -> standardize & harmonize -> anti-leakage splits.

Examples:
    # Offline smoke test with real drug & environmental pollutant SMILES
    python scripts/run_stage1_pipeline.py --demo

    # Fetch live open-source TDC + ChEMBL + FDA DICTrank + local ToxCast CSVs
    python scripts/run_stage1_pipeline.py --sources tdc chembl dictrank toxcast
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

# Ensure repository root is importable when invoked as `python scripts/run_stage1_pipeline.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1_data.build_splits import build_anti_leakage_splits
from src.stage1_data.download_sources import (
    build_demo_dataset,
    fetch_chembl_ion_channels,
    fetch_tdc_herg,
    load_dictrank,
    load_local_toxcast_files,
)
from src.stage1_data.harmonize_and_clean import harmonize_and_clean


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 1 multi-scale cardiotoxicity data pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "stage1_config.yaml",
        help="Path to Stage 1 YAML config file.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline smoke test using built-in real drug & environmental pollutant mini dataset.",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["tdc", "chembl", "dictrank", "toxcast"],
        default=["tdc", "chembl", "dictrank", "toxcast"],
        help="Live data sources to ingest (ignored when --demo is passed).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    raw_dir = REPO_ROOT / config["paths"]["raw_dir"]
    processed_dir = REPO_ROOT / config["paths"]["processed_dir"]
    if args.demo:
        processed_dir = processed_dir / "demo"

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    if args.demo:
        logging.info("Running in --demo mode (offline real-SMILES smoke test).")
        frames.append(build_demo_dataset())
    else:
        if "tdc" in args.sources:
            frames.append(fetch_tdc_herg(raw_dir))
        if "chembl" in args.sources:
            frames.append(fetch_chembl_ion_channels(raw_dir, config))
        if "dictrank" in args.sources:
            frames.append(load_dictrank(raw_dir, config, attempt_download=True))
        if "toxcast" in args.sources:
            frames.append(load_local_toxcast_files(raw_dir, config))

    non_empty = [f for f in frames if f is not None and len(f) > 0]
    if not non_empty:
        raise RuntimeError("No data records were loaded. Check network access or run with --demo.")

    long_df = pd.concat(non_empty, ignore_index=True)
    logging.info("Total raw long-format records collected: %d", len(long_df))

    _, multitask_df, harm_summary = harmonize_and_clean(long_df, config, processed_dir)
    _, audit_report = build_anti_leakage_splits(multitask_df, config, processed_dir)

    print("\n================ STAGE 1 PIPELINE SUMMARY ================")
    print(json.dumps({"harmonization": harm_summary, "split_audit": audit_report}, indent=2, ensure_ascii=False))
    print(f"\nArtifacts written to: {processed_dir}")


if __name__ == "__main__":
    main()
