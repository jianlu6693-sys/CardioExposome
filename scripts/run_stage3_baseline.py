"""Stage 3 Baseline CLI Runner (Morgan FP + 24 RDKit Descriptors -> XGBoost/LightGBM/HistGB + Conformal)."""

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

from src.stage3_modeling.train_baseline import train_and_evaluate_baseline


def _load_splits_table(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    alt = path.with_suffix(".csv" if path.suffix.lower() == ".parquet" else ".parquet")
    if alt.exists():
        return pd.read_parquet(alt) if alt.suffix.lower() == ".parquet" else pd.read_csv(alt)
    raise FileNotFoundError(f"Could not find splits table at {path} or {alt}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train Stage 3 tree baselines with Split Conformal Prediction.")
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.parquet",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="split_scaffold",
        choices=["split_scaffold", "split_drug_to_env_ood", "split_drug_bridge_to_env_ood"],
    )
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "xgboost", "lightgbm", "sklearn_hgb"])
    parser.add_argument("--alpha", type=float, default=0.10, help="Conformal miscoverage rate (0.10 -> 90% coverage).")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_baseline")
    args = parser.parse_args()

    df = _load_splits_table(args.data)
    res = train_and_evaluate_baseline(
        df,
        split_col=args.split,
        output_dir=args.output_dir,
        backend=args.backend,
        alpha=args.alpha,
    )
    print("\n================ STAGE 3 BASELINE SUMMARY ================")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
