"""Anti-leakage dataset splitting and chemical space shift auditing.

Builds two strict evaluation benchmarks:
1. `split_scaffold`: Internal Murcko Scaffold Split (80/10/10) grouped strictly by Bemis-Murcko scaffold & inchikey14.
2. `split_drug_to_env_ood`: Cross-domain OOD benchmark trained purely on `drug` molecules and tested purely on
   `environmental` molecules with ZERO shared `inchikey14` and ZERO shared `murcko_scaffold`.

Also computes nearest-neighbor Morgan Tanimoto similarity (OOD test -> train) for Figure 1 domain-shift plots
and asserts zero data leakage.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

try:
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:
    rdFingerprintGenerator = None

from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)


def _greedy_scaffold_split(
    df: pd.DataFrame,
    ratios: Tuple[float, float, float],
    seed: int = 42,
) -> pd.Series:
    """Deterministic Bemis-Murcko scaffold split (larger scaffolds placed into train,
    smaller/diverse scaffolds distributed across val/test to maintain target sizes).
    """
    train_r, val_r, test_r = ratios
    if not np.isclose(train_r + val_r + test_r, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    n_total = len(df)
    target_train = int(round(n_total * train_r))
    target_val = int(round(n_total * val_r))

    rng = np.random.default_rng(seed)
    scaf_groups: List[Tuple[str, List[int]]] = []
    for scaf, grp in df.groupby("murcko_scaffold", sort=True):
        scaf_groups.append((scaf, grp.index.tolist()))

    # Shuffle before sorting by group size descending so equal-size scaffolds break ties reproducibly
    order = rng.permutation(len(scaf_groups))
    scaf_groups = [scaf_groups[i] for i in order]
    scaf_groups.sort(key=lambda x: len(x[1]), reverse=True)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for _, indices in scaf_groups:
        if len(train_idx) + len(indices) <= target_train:
            train_idx.extend(indices)
        elif len(val_idx) + len(indices) <= target_val:
            val_idx.extend(indices)
        else:
            test_idx.extend(indices)

    # Edge-case guard for tiny datasets: guarantee non-empty val/test if >= 3 unique scaffolds exist
    if len(scaf_groups) >= 3:
        if len(val_idx) == 0 and len(test_idx) > 1:
            last_scaf_indices = scaf_groups[-1][1]
            for idx in last_scaf_indices:
                if idx in test_idx:
                    test_idx.remove(idx)
                    val_idx.append(idx)

    split_col = pd.Series(index=df.index, dtype="object")
    split_col.loc[train_idx] = "train"
    split_col.loc[val_idx] = "val"
    split_col.loc[test_idx] = "test"
    return split_col


def _compute_nn_tanimoto(train_smiles: List[str], test_smiles: List[str]) -> Dict[str, float]:
    """Compute summary statistics of nearest-neighbor Morgan (r=2, 2048-bit) Tanimoto similarity."""
    gen = (
        rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        if rdFingerprintGenerator is not None
        else None
    )

    def _to_fp(mol: Chem.Mol):
        if gen is not None:
            return gen.GetFingerprint(mol)
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

    train_fps = []
    for s in train_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            train_fps.append(_to_fp(m))

    nn_sims = []
    for s in test_smiles:
        m = Chem.MolFromSmiles(s)
        if m is None or not train_fps:
            continue
        fp = _to_fp(m)
        sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
        nn_sims.append(float(max(sims)))

    if not nn_sims:
        return {"n_test": 0}
    arr = np.array(nn_sims)
    return {
        "n_test": int(len(arr)),
        "mean_nn_tanimoto": round(float(arr.mean()), 4),
        "median_nn_tanimoto": round(float(np.median(arr)), 4),
        "p90_nn_tanimoto": round(float(np.percentile(arr, 90)), 4),
        "max_nn_tanimoto": round(float(arr.max()), 4),
        "frac_low_sim_lt_0_4": round(float((arr < 0.4).mean()), 4),
    }


def audit_leakage(df: pd.DataFrame, split_col: str) -> Dict:
    """Strictly verify zero inchikey14 and zero murcko_scaffold overlap across train/val/test."""
    sub = df[df[split_col].isin(["train", "val", "test"])].copy()
    splits = ["train", "val", "test"]
    ik_sets = {s: set(sub.loc[sub[split_col] == s, "inchikey14"]) for s in splits}
    scaf_sets = {s: set(sub.loc[sub[split_col] == s, "murcko_scaffold"]) for s in splits}

    overlaps = {}
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            ik_ov = len(ik_sets[s1] & ik_sets[s2])
            scaf_ov = len(scaf_sets[s1] & scaf_sets[s2])
            overlaps[f"{s1}_vs_{s2}"] = {
                "inchikey14_overlap": ik_ov,
                "murcko_scaffold_overlap": scaf_ov,
            }
            if ik_ov > 0 or scaf_ov > 0:
                raise AssertionError(
                    f"DATA LEAKAGE DETECTED in {split_col} ({s1} vs {s2}): "
                    f"inchikey14_overlap={ik_ov}, murcko_scaffold_overlap={scaf_ov}"
                )

    train_smiles = sub.loc[sub[split_col] == "train", "canonical_smiles"].tolist()
    test_smiles = sub.loc[sub[split_col] == "test", "canonical_smiles"].tolist()

    return {
        "split_column": split_col,
        "counts": sub[split_col].value_counts().to_dict(),
        "overlaps": overlaps,
        "leakage_passed": True,
        "test_to_train_similarity": _compute_nn_tanimoto(train_smiles, test_smiles),
    }


def build_anti_leakage_splits(
    multitask_df: pd.DataFrame,
    config: Dict,
    output_dir: Path,
) -> Tuple[pd.DataFrame, Dict]:
    """Attach both `split_scaffold` and `split_drug_to_env_ood` columns and write leakage audit."""
    output_dir.mkdir(parents=True, exist_ok=True)
    split_cfg = config["splits"]
    seed = int(split_cfg.get("random_seed", 42))
    r = split_cfg["scaffold_split_ratios"]
    ood_val_ratio = float(split_cfg.get("ood_val_ratio_of_drugs", 0.15))

    df = multitask_df.copy()

    # 1. Internal Murcko Scaffold Split over all clean compounds
    df["split_scaffold"] = _greedy_scaffold_split(
        df, ratios=(float(r["train"]), float(r["val"]), float(r["test"])), seed=seed
    )

    # 2. Cross-domain Drug -> Environmental Pollutant OOD Split
    df["split_drug_to_env_ood"] = "excluded"

    pure_drugs = df[df["domain"] == "drug"].copy()
    if len(pure_drugs) > 0:
        drug_train_r = 1.0 - ood_val_ratio
        # Split pure drugs into train / val by Murcko scaffold (0 test here; test is environmental!)
        drug_splits = _greedy_scaffold_split(
            pure_drugs, ratios=(drug_train_r, ood_val_ratio, 0.0), seed=seed
        )
        # If any drug scaffold landed in "test" due to greedy rounding, fold back into val
        drug_splits = drug_splits.replace({"test": "val"})
        df.loc[pure_drugs.index, "split_drug_to_env_ood"] = drug_splits

    drug_iks = set(df.loc[df["split_drug_to_env_ood"].isin(["train", "val"]), "inchikey14"])
    drug_scafs = set(df.loc[df["split_drug_to_env_ood"].isin(["train", "val"]), "murcko_scaffold"])

    pure_env = df[df["domain"] == "environmental"].copy()
    excluded_env_scaf_overlap = 0
    for idx, row in pure_env.iterrows():
        if row["inchikey14"] in drug_iks or row["murcko_scaffold"] in drug_scafs:
            df.loc[idx, "split_drug_to_env_ood"] = "excluded_scaffold_overlap"
            excluded_env_scaf_overlap += 1
        else:
            df.loc[idx, "split_drug_to_env_ood"] = "test"

    # Run strict zero-leakage audits on both splits
    audit_report = {
        "internal_scaffold_split": audit_leakage(df, "split_scaffold"),
        "drug_to_env_ood_split": audit_leakage(df, "split_drug_to_env_ood"),
        "ood_excluded_dual_domain": int((df["domain"] == "dual").sum()),
        "ood_excluded_env_scaffold_overlap": int(excluded_env_scaf_overlap),
    }

    save_table(df, output_dir, "cardiotox_multitask_splits")
    (output_dir / "split_audit_report.json").write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Anti-leakage splits built and audited successfully.")
    return df, audit_report
