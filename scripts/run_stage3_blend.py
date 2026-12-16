"""CLI runner for Stage 3 Validation-Tuned Deep+Tree Hybrid Ensemble."""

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

from src.stage3_modeling.blend_ensemble import run_deep_tree_blend


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv")
    parser.add_argument("--split", type=str, default="split_scaffold")
    parser.add_argument("--baseline-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_baseline")
    parser.add_argument("--gnn-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_dual_stream")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_blend")
    args = parser.parse_args()

    df = pd.read_parquet(args.data) if args.data.suffix == ".parquet" else pd.read_csv(args.data, low_memory=False)
    res = run_deep_tree_blend(df, args.split, args.baseline_dir, args.gnn_dir, args.output_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
