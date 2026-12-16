"""Stage 3 Dual-Stream D-MPNN CLI Runner (RTX 4090 GPU-Ready + Split Conformal Ensemble).

Examples:
    # Cloud RTX 4090 full training (5-model ensemble, 40 epochs, AMP mixed precision)
    python scripts/run_stage3_dual_stream.py --split split_scaffold --n-ensembles 5 --epochs 40 --batch-size 128

    # Fast local CPU smoke run on a subset
    python scripts/run_stage3_dual_stream.py --max-rows 500 --n-ensembles 2 --epochs 3 --device cpu
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage3_modeling.train_dual_stream_gnn import train_dual_stream_ensemble


def _load_splits_table(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    alt = path.with_suffix(".csv" if path.suffix.lower() == ".parquet" else ".parquet")
    if alt.exists():
        return pd.read_parquet(alt) if alt.suffix.lower() == ".parquet" else pd.read_csv(alt)
    raise FileNotFoundError(f"Could not find splits table at {path} or {alt}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train Stage 3 Hybrid Dual-Stream D-MPNN Ensemble.")
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.parquet",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "stage1_config.yaml",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="split_scaffold",
        choices=["split_scaffold", "split_drug_to_env_ood", "split_drug_bridge_to_env_ood"],
    )
    parser.add_argument("--n-ensembles", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--graph-hidden", type=int, default=256)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max-rows", type=int, default=None, help="Optional stratified row cap for quick smoke test.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_dual_stream")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    layer_taxonomy = cfg.get("cardiotoxome_layers", {})

    df = _load_splits_table(args.data)
    if args.max_rows is not None and len(df) > args.max_rows:
        # Preserve split proportions when subsampling for smoke tests
        df = (
            df.groupby(args.split, group_keys=False)
            .apply(lambda g: g.sample(max(int(round(args.max_rows * len(g) / len(df))), min(len(g), 10)), random_state=42))
            .reset_index(drop=True)
        )

    metrics = train_dual_stream_ensemble(
        splits_df=df,
        split_col=args.split,
        layer_taxonomy=layer_taxonomy,
        output_dir=args.output_dir,
        n_ensembles=args.n_ensembles,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        graph_hidden=args.graph_hidden,
        depth=args.depth,
        alpha=args.alpha,
        device_str=args.device,
    )
    print("\n================ STAGE 3 DUAL-STREAM D-MPNN SUMMARY ================")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
