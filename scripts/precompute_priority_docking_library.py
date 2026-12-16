"""Batch-precompute Layer-1 instant-open 3D docking complexes balanced across all 9 human receptors.

Selects up to 3 diverse high-priority bioactivated pairs per receptor (covering Tier-1 SusDat
and Tier-2 Watchlist in_tanimoto_ad==True entries with RotBonds <= 8) and docks them at unified
Publication-Grade `exhaustiveness=16`. Saves compact MODEL-1 poses + strict >=120 deg H-bonds to:
  outputs/stage3_structural_docking_v31/precomputed_priority_library.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage3_modeling.live_docking import (
    AXIS_TO_RECEPTOR,
    RECEPTOR_CATALOG,
    _dock_ligand_against_receptor,
    analyze_pose_interactions,
    resolve_target_for_compound,
)


def main() -> None:
    t_start = time.time()
    out_path = REPO_ROOT / "outputs" / "stage3_structural_docking_v31" / "precomputed_priority_library.json"

    t1 = pd.read_csv(REPO_ROOT / "outputs" / "stage4_v3_19axis_84k" / "v3_full84k_tier1_suspect_amplified.csv")
    t2 = pd.read_csv(REPO_ROOT / "outputs" / "stage4_v3_19axis_84k" / "v3_full84k_tier2_unmonitored_top100.csv")
    t1["tier_tag"] = "Tier-1 Suspect"
    t2["tier_tag"] = "Tier-2 Watchlist"
    both = pd.concat([t1, t2], ignore_index=True)
    both = both[(both["in_tanimoto_ad"] == True) & (both["top_amplified_axis"].isin(AXIS_TO_RECEPTOR))].copy()
    both = both.sort_values(["max_delta_pac50", "seem3_u95_mgkgday"], ascending=[False, False])

    # Balance: up to 3 diverse complexes per direct molecular receptor (covering all 9 receptors!)
    per_rec_cap: Dict[str, int] = {k: 0 for k in RECEPTOR_CATALOG}
    candidates: List[pd.Series] = []
    seen_parents = set()

    for _, row in both.iterrows():
        ax = str(row["top_amplified_axis"])
        rkey = AXIS_TO_RECEPTOR[ax]
        if per_rec_cap[rkey] >= 3:
            continue
        p_smi = str(row["parent_smiles"])
        tp_smi = str(row["tp_smiles"])
        mol_p = Chem.MolFromSmiles(p_smi)
        mol_t = Chem.MolFromSmiles(tp_smi)
        if mol_p is None or mol_t is None:
            continue
        if Descriptors.MolWt(mol_t) > 650 or rdMolDescriptors.CalcNumRotatableBonds(mol_t) > 8:
            continue
        p_key = str(row.get("parent_inchikey14", p_smi[:20]))
        if p_key in seen_parents:
            continue
        seen_parents.add(p_key)
        candidates.append(row)
        per_rec_cap[rkey] += 1

    print(f"Selected {len(candidates)} receptor-balanced priority pairs for exh=16 precomputation: {per_rec_cap}", flush=True)
    records: List[Dict] = []

    for idx, row in enumerate(candidates):
        p_smi = str(row["parent_smiles"])
        tp_smi = str(row["tp_smiles"])
        ax = str(row["top_amplified_axis"])
        rec_cfg, routing_note, pheno_warn = resolve_target_for_compound("auto", top_axis=ax)
        rkey = rec_cfg["key"]
        p_name = str(row.get("parent_name", "")) or p_smi[:18]
        rxn = str(row.get("reaction_class", "bioactivation"))
        label = f"{p_name} ({rxn.replace('_', ' ')})"
        print(f"  [{idx+1}/{len(candidates)}] {label} -> {rkey}...", flush=True)

        try:
            p_m1, dg_p, _, _ = _dock_ligand_against_receptor(p_smi, rec_cfg, exhaustiveness=16, num_modes=3, cpu=6)
            t_m1, dg_t, _, _ = _dock_ligand_against_receptor(tp_smi, rec_cfg, exhaustiveness=16, num_modes=3, cpu=6)
        except Exception as exc:
            print(f"    Skipped due to error: {exc}", flush=True)
            continue

        pts = []
        for ln in t_m1.splitlines():
            if ln.startswith(("ATOM", "HETATM")):
                try:
                    pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                except ValueError:
                    pass
        pose_center = np.mean(pts, axis=0) if pts else np.array(rec_cfg["center"], dtype=float)
        rec_path = REPO_ROOT / rec_cfg["receptor_path"]
        p_hb, _, _, _, p_hyd = analyze_pose_interactions(rec_path, p_m1, pose_center)
        t_hb, t_det, hbonds_3d, anchors, t_hyd = analyze_pose_interactions(rec_path, t_m1, pose_center)

        records.append({
            "pair_label": label,
            "tier": str(row.get("tier_tag", "Priority")),
            "parent_name": p_name,
            "parent_smiles": p_smi,
            "tp_smiles": tp_smi,
            "target_cryoem": rkey,
            "target_label": rec_cfg["label"],
            "reaction_class": rxn,
            "predicted_axis": ax,
            "routing_note": routing_note,
            "phenotypic_warning": pheno_warn,
            "exhaustiveness": 16,
            "vina_dg_parent_kcal": round(float(dg_p), 2),
            "vina_dg_tp_kcal": round(float(dg_t), 2),
            "vina_ddg_tp_minus_parent": round(float(dg_t - dg_p), 2),
            "strict_parent_hbonds": int(p_hb),
            "strict_tp_hbonds": int(t_hb),
            "strict_tp_hb_details": t_det,
            "parent_hydrophobic_res": int(p_hyd),
            "tp_hydrophobic_res": int(t_hyd),
            "hbonds_3d": hbonds_3d,
            "anchor_residues": anchors,
            "parent_pdbqt_m1": p_m1,
            "tp_pdbqt_m1": t_m1,
        })
        print(f"    dG: {dg_p:.2f} -> {dg_t:.2f} | HB: {p_hb} -> {t_hb} | elapsed {time.time()-t_start:.1f}s", flush=True)

    out_path.write_text(json.dumps({"n_complexes": len(records), "complexes": records}), encoding="utf-8")
    print(f"Saved {len(records)} precomputed complexes to {out_path} ({out_path.stat().st_size/1024:.1f} KB) in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
