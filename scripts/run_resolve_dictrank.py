"""Resolve FDA DICTrank drug names -> SMILES and prepare 1-click DTXSID list for CompTox Batch Search."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1_data.resolve_smiles import resolve_dictrank_smiles
from src.utils.io_utils import save_table


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    dict_xlsx = REPO_ROOT / "data" / "raw" / "dictrank" / "dictrank_dataset_508.xlsx"
    cache_csv = REPO_ROOT / "data" / "interim" / "dictrank_smiles_cache.csv"
    long_df = resolve_dictrank_smiles(dict_xlsx, cache_csv, max_workers=8)
    save_table(long_df, REPO_ROOT / "data" / "raw" / "dictrank", "dictrank_long")
    print(f"FDA DICTrank resolved long records: {len(long_df)} ({len(long_df)//2} unique drug rows)")

    # Write clean 1-column DTXSID list for 10-second EPA CompTox Batch Search export
    dtx_csv = REPO_ROOT / "data" / "interim" / "toxcast_v43_unique_dtxsids.csv"
    if dtx_csv.exists():
        dtx_df = pd.read_csv(dtx_csv)
        txt_path = REPO_ROOT / "data" / "interim" / "toxcast_v43_dtxsid_list.txt"
        txt_path.write_text("\n".join(dtx_df["dsstox_substance_id"].dropna().astype(str).tolist()), encoding="utf-8")
        print(f"Wrote {len(dtx_df)} DTXSIDs to {txt_path} for instant EPA CompTox Batch Search.")


if __name__ == "__main__":
    main()
