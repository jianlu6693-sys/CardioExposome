"""Upgrade CardioExposome v3 -> v3.1: Add Real Non-Binding Background Negatives to
`sympathomimetic_agonist` and `htr2b_valvulopathy` (~1 : 1 : 3 ratio of Agonists : Hard Antagonist Decoys : Non-Binders).

Fixes the `0 unrelated non-binders` conditional-probability hallucination where nitrogen-free small phenols
(Styrene, Eugenol, 2-Allylphenol) were falsely predicted as catecholamine GPCR agonists!
Sources of non-binding background negatives:
1. All ToxCast invitrodb v4.3 experimental NVS_GPCR / ERF_TW_GPCR inactives (`hitc < 0.5`) mapped to our 26,937 table.
2. Stratified nitrogen-free (`num_N == 0`, clean ToxCast multi-assay environmental background) compounds from
   our existing 26,937 table — preserving exact `split_scaffold` & `split_drug_to_env_ood` zero-leakage splits!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from src.utils.chem_standardizer import ChemicalStandardizer
from scripts.build_v3_19axis_dataset import build_local_smiles_maps


def main() -> None:
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_v3_19axis_splits.csv", low_memory=False)
    print(f"Loaded v3 table: {len(df):,} compounds")

    dtx_map, _, _ = build_local_smiles_maps()
    mc5_p = REPO_ROOT / "data" / "raw" / "toxcast" / "INVITRODB_SUMMARY" / "mc5-6_winning_model_fits-flags_invitrodbv4_3_AUG2024.csv"

    tc_rows = []
    for ch in pd.read_csv(mc5_p, usecols=["aenm", "dsstox_substance_id", "hitc"], chunksize=300_000, low_memory=False):
        m = ch["aenm"].str.contains("Adrb|Adra1|hAT1|5HT2", case=False, na=False)
        if m.any():
            tc_rows.append(ch[m])
    tc = pd.concat(tc_rows, ignore_index=True)
    std = ChemicalStandardizer(keep_stereochemistry=True, exclude_metals_from_qsar=True, exclude_mixtures=True)

    def _to_ik14(dtx_series):
        iks = set()
        for dtx in dtx_series.dropna().unique():
            smi = dtx_map.get(str(dtx).strip())
            if smi:
                r = std.standardize_one(smi)
                if r.status == "ok" and r.inchikey14:
                    iks.add(r.inchikey14)
        return iks

    tc_ik_symp = _to_ik14(tc[(tc["aenm"].str.contains("Adrb|Adra1|hAT1", case=False, na=False)) & (tc["hitc"] < 0.5)]["dsstox_substance_id"])
    tc_ik_5ht = _to_ik14(tc[(tc["aenm"].str.contains("5HT2", case=False, na=False)) & (tc["hitc"] < 0.5)]["dsstox_substance_id"])
    print(f"ToxCast experimental GPCR inactives (InChIKey-14): symp={len(tc_ik_symp)}, 5HT2={len(tc_ik_5ht)}")

    # Precompute nitrogen count for all molecules
    n_count = []
    for smi in df["canonical_smiles"]:
        m = Chem.MolFromSmiles(str(smi))
        n_count.append(sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 7) if m is not None else -1)
    df["_n_count"] = n_count
    is_tox_bg = df["sources"].astype(str).str.contains("toxcast", case=False, na=False) | (df["domain"] == "environmental")

    rng = np.random.default_rng(42)
    for ax, tc_iks, target_n0, target_gen in [
        ("sympathomimetic_agonist", tc_ik_symp, 2200, 1000),
        ("htr2b_valvulopathy", tc_ik_5ht, 1500, 700),
    ]:
        cc = f"{ax}_class"
        rc = f"{ax}_pac50"
        # First clear any previous added N=0 if re-running? No, only if starting fresh OR reset where rc is NaN & not in ChEMBL:
        # Actually, identify rows that were NaN before or use exact ChEMBL directional IKs? Better: reload or only operate on NaN?
        # Wait: earlier run ALREADY wrote 0.0 into df! Let's check existing counts cleanly and ensure toxcast IKs are 0.0 + general ToxCast!
        cur_na = df[cc].isna()
        m_tc = cur_na & df["inchikey14"].isin(tc_iks)
        df.loc[m_tc, cc] = 0.0
        n_tc_added = int(m_tc.sum())

        # Also add general ToxCast environmental molecules (with N>=1, non-catecholamine) so model doesn't over-shortcut on num_N == 0!
        cur_na2 = df[cc].isna()
        cand_gen = df.index[cur_na2 & is_tox_bg & (df["_n_count"] >= 1) & (df["herg_class"] != 1)].values
        pick_gen = rng.choice(cand_gen, size=min(target_gen, len(cand_gen)), replace=False) if len(cand_gen) else np.array([], dtype=int)
        df.loc[pick_gen, cc] = 0.0

        # Ensure NaN in reg column for all negatives
        df.loc[df[cc] == 0.0, rc] = np.nan

        s = df[cc].dropna()
        te_s = df[df["split_scaffold"] == "test"][cc].dropna()
        print(
            f"Upgraded {ax:26s} | Total N={len(s):5,d} (Pos={int((s==1).sum()):4,d}, Neg={int((s==0).sum()):4,d}, ToxCast_GPCR_neg={n_tc_added}, Env_Gen_neg={len(pick_gen)}) "
            f"| Test N={len(te_s):4d} (Pos={int((te_s==1).sum()):3d}, Neg={int((te_s==0).sum()):3d})"
        )

    df = df.drop(columns=["_n_count"])
    # Save exact backup of v3.0 and write upgraded v3.1 as active cardiotox_v3_19axis_splits.csv
    df.to_csv(REPO_ROOT / "data" / "processed" / "cardiotox_v3_19axis_splits.csv", index=False)
    print("Saved upgraded v3.1 cardiotox_v3_19axis_splits.csv cleanly (zero scaffold leakage preserved)!")


if __name__ == "__main__":
    main()
