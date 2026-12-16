"""Attach `split_drug_bridge_to_env_ood` (train on drug+dual pharmaceutical space -> test on
4,465 pure environmental pollutants with ZERO shared inchikey14 and ZERO shared murcko_scaffold)
to the existing processed splits table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1_data.build_splits import _greedy_scaffold_split, audit_leakage
from src.utils.io_utils import save_table


def main() -> None:
    proc_dir = REPO_ROOT / "data" / "processed"
    in_path = proc_dir / "cardiotox_multitask_splits.csv"
    df = pd.read_csv(in_path, low_memory=False)

    col = "split_drug_bridge_to_env_ood"
    df[col] = "excluded"

    # Train + Val: all pharmaceutical-domain compounds (drug + dual drugs tested in ToxCast)
    pharma_df = df[df["domain"].isin(["drug", "dual"])].copy()
    pharma_splits = _greedy_scaffold_split(pharma_df, ratios=(0.85, 0.15, 0.0), seed=42).replace({"test": "val"})
    df.loc[pharma_df.index, col] = pharma_splits

    pharma_iks = set(df.loc[df[col].isin(["train", "val"]), "inchikey14"])
    pharma_scafs = set(df.loc[df[col].isin(["train", "val"]), "murcko_scaffold"])

    pure_env = df[df["domain"] == "environmental"].copy()
    n_scaf_excl = 0
    for idx, r in pure_env.iterrows():
        if r["inchikey14"] in pharma_iks or r["murcko_scaffold"] in pharma_scafs:
            df.loc[idx, col] = "excluded_scaffold_overlap"
            n_scaf_excl += 1
        else:
            df.loc[idx, col] = "test"

    audit = audit_leakage(df, col)
    audit["excluded_env_scaffold_overlap"] = n_scaf_excl
    save_table(df, proc_dir, "cardiotox_multitask_splits")
    (proc_dir / "bridge_ood_audit_report.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
