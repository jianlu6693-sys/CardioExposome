"""Extract Exact Binding-Pocket Sequences & Residue Coordinates for All 9 Human Receptors
(7CN1, 8WE8, 6UZ3, 4LDO, 6DRX, 4ASD, 2PRG, 3GWS, 7ZUB) for v4.0 ESM-2 Pocket Cross-Attention.

Parses each receptor's cleaned PDBQT/PDB structure, extracts:
1. Full contiguous protein sequence per chain (for faithful ESM-2 contextual residue embeddings).
2. Exact pocket residue indices (residues with any heavy atom within 10.0 A of the verified active-site center),
   capped at the top-48 closest pocket residues sorted by distance to pocket center.
3. Residue-level physicochemical & geometric features (distance to center, relative 3D unit vector,
   hydrophobicity, formal charge, H-bond donor/acceptor, aromaticity) as a deterministic structural
   complement to ESM-2 embeddings.

Output: data/processed/v4_9receptors_pocket_metadata.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C", "MSE": "M",
}

# Kyte-Doolittle hydropathy, formal charge at pH 7.4, HBD, HBA, aromatic, volume_norm
AA_PHYS = {
    "A": (1.8, 0.0, 0.0, 0.0, 0.0, 0.39), "R": (-4.5, 1.0, 1.0, 1.0, 0.0, 0.76),
    "N": (-3.5, 0.0, 1.0, 1.0, 0.0, 0.50), "D": (-3.5, -1.0, 0.0, 1.0, 0.0, 0.49),
    "C": (2.5, 0.0, 1.0, 0.0, 0.0, 0.48), "Q": (-3.5, 0.0, 1.0, 1.0, 0.0, 0.63),
    "E": (-3.5, -1.0, 0.0, 1.0, 0.0, 0.61), "G": (-0.4, 0.0, 0.0, 0.0, 0.0, 0.26),
    "H": (-3.2, 0.5, 1.0, 1.0, 1.0, 0.67), "I": (4.5, 0.0, 0.0, 0.0, 0.0, 0.73),
    "L": (3.8, 0.0, 0.0, 0.0, 0.0, 0.73), "K": (-3.9, 1.0, 1.0, 0.0, 0.0, 0.74),
    "M": (1.9, 0.0, 0.0, 0.0, 0.0, 0.71), "F": (2.8, 0.0, 0.0, 0.0, 1.0, 0.83),
    "P": (-1.6, 0.0, 0.0, 0.0, 0.0, 0.49), "S": (-0.8, 0.0, 1.0, 1.0, 0.0, 0.39),
    "T": (-0.7, 0.0, 1.0, 1.0, 0.0, 0.51), "W": (-0.9, 0.0, 1.0, 0.0, 1.0, 1.00),
    "Y": (-1.3, 0.0, 1.0, 1.0, 1.0, 0.85), "V": (4.2, 0.0, 0.0, 0.0, 0.0, 0.61),
}


def _compute_brl_center_2prg() -> Tuple[float, float, float]:
    p = REPO_ROOT / "outputs" / "stage3_structural_docking_v31" / "2PRG.pdb"
    pts = []
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("HETATM") and ln[17:20].strip() == "BRL" and ln[21].strip() == "A":
            pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    c = np.mean(pts, axis=0)
    return (round(float(c[0]), 2), round(float(c[1]), 2), round(float(c[2]), 2))


def parse_pdb_chains_and_pocket(
    pdb_path: Path, center: Tuple[float, float, float], radius: float = 10.5, max_pocket_res: int = 48
) -> Dict:
    center_arr = np.array(center, dtype=np.float64)
    # Collect per-(chain, resseq) atoms
    res_atoms: Dict[Tuple[str, int], Tuple[str, List[np.ndarray]]] = {}
    for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith("ATOM  "):
            continue
        resname = ln[17:20].strip().upper()
        if resname not in AA3_TO_1:
            continue
        chain = ln[21].strip() or "A"
        try:
            resseq = int(ln[22:26].strip())
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
        except ValueError:
            continue
        key = (chain, resseq)
        if key not in res_atoms:
            res_atoms[key] = (AA3_TO_1[resname], [xyz])
        else:
            res_atoms[key][1].append(xyz)

    # Identify pocket residues within radius of pocket center
    pocket_candidates = []
    for (ch, rseq), (aa, pts) in res_atoms.items():
        pts_arr = np.stack(pts, axis=0)
        dists = np.linalg.norm(pts_arr - center_arr[None, :], axis=1)
        min_d = float(dists.min())
        if min_d <= radius:
            centroid = pts_arr.mean(axis=0)
            rel = centroid - center_arr
            rel_norm = float(np.linalg.norm(rel)) + 1e-6
            pocket_candidates.append({
                "chain": ch,
                "resseq": rseq,
                "aa": aa,
                "res_label": f"{aa}{rseq}:{ch}",
                "min_dist_A": round(min_d, 3),
                "centroid_dist_A": round(rel_norm, 3),
                "rel_unit_vec": [round(float(x / rel_norm), 4) for x in rel],
                "phys": list(AA_PHYS.get(aa, (0.0, 0.0, 0.0, 0.0, 0.0, 0.5))),
            })

    # If few residues at 10.5 A, widen automatically to 13.5 A
    if len(pocket_candidates) < 16:
        return parse_pdb_chains_and_pocket(pdb_path, center, radius=13.5, max_pocket_res=max_pocket_res)

    pocket_candidates.sort(key=lambda x: x["min_dist_A"])
    pocket_selected = pocket_candidates[:max_pocket_res]

    # Build contiguous chain sequences only for chains containing pocket residues
    pocket_chains = sorted(set(r["chain"] for r in pocket_selected))
    chain_seqs: Dict[str, str] = {}
    chain_pos_map: Dict[Tuple[str, int], int] = {}

    for ch in pocket_chains:
        ch_res = sorted([(rseq, res_atoms[(ch, rseq)][0]) for (c, rseq) in res_atoms if c == ch], key=lambda x: x[0])
        # ESM-2 has max sequence length 1022; if a giant ion-channel chain > 950 aa, slice a +/-400 aa window centered on pocket residues!
        p_rseqs = [r["resseq"] for r in pocket_selected if r["chain"] == ch]
        if len(ch_res) > 950:
            p_min, p_max = min(p_rseqs), max(p_rseqs)
            mid = (p_min + p_max) // 2
            ch_res_win = [x for x in ch_res if abs(x[0] - mid) <= 450]
            if len(ch_res_win) > 950:
                ch_res_win = ch_res_win[:950]
            # Guarantee every pocket residue is included
            win_set = {x[0] for x in ch_res_win}
            for rseq, aa in ch_res:
                if rseq in p_rseqs and rseq not in win_set:
                    ch_res_win.append((rseq, aa))
            ch_res = sorted(ch_res_win, key=lambda x: x[0])[:980]

        seq = "".join(aa for _, aa in ch_res)
        chain_seqs[ch] = seq
        for pos_idx, (rseq, _) in enumerate(ch_res):
            chain_pos_map[(ch, rseq)] = pos_idx

    valid_pocket = []
    for r in pocket_selected:
        key = (r["chain"], r["resseq"])
        if key in chain_pos_map:
            r["seq_pos_idx"] = chain_pos_map[key]
            valid_pocket.append(r)

    return {
        "pdb_path": str(pdb_path.relative_to(REPO_ROOT)),
        "center": list(center),
        "n_pocket_residues": len(valid_pocket),
        "pocket_chains": pocket_chains,
        "chain_sequences": chain_seqs,
        "pocket_residues": valid_pocket,
    }


def main() -> None:
    center_2prg = _compute_brl_center_2prg()
    print(f"Computed PPARg 2PRG BRL co-crystal pocket center: {center_2prg}", flush=True)

    receptors = [
        ("herg", "hERG_7CN1", "7CN1", "outputs/stage3_structural_docking/receptor_hERG_7CN1.pdbqt", (142.00, 140.79, 166.31)),
        ("cav12", "Cav1.2_8WE8", "8WE8", "outputs/stage3_structural_docking/receptor_Cav1.2_8WE8.pdbqt", (150.39, 168.14, 151.41)),
        ("nav15", "Nav1.5_6UZ3", "6UZ3", "outputs/stage3_structural_docking/receptor_Nav1.5_6UZ3.pdbqt", (142.72, 128.27, 140.64)),
        ("sympathomimetic_agonist", "ADRB2_4LDO", "4LDO", "outputs/stage3_structural_docking_v31/receptor_4LDO.pdbqt", (-1.35, -12.35, -48.59)),
        ("htr2b_valvulopathy", "5HT2B_6DRX", "6DRX", "outputs/stage3_structural_docking_v31/receptor_6DRX.pdbqt", (-22.66, -15.46, 7.74)),
        ("vegfr_angiogenesis", "VEGFR2_4ASD", "4ASD", "outputs/stage3_structural_docking_v31/receptor_4ASD.pdbqt", (-29.23, -3.24, -4.71)),
        ("pparg_agonist", "PPARg_2PRG", "2PRG", "outputs/stage3_structural_docking_v31/receptor_2PRG.pdbqt", center_2prg),
        ("thyroid_endocrine_cardiac", "TRbeta_3GWS", "3GWS", "outputs/stage3_structural_docking_v31/receptor_3GWS.pdbqt", (6.74, 19.53, 28.44)),
        ("ahr", "AhR_7ZUB", "7ZUB", "outputs/stage3_structural_docking/receptor_AhR_7ZUB.pdbqt", (160.71, 164.15, 159.72)),
    ]

    out = {}
    for axis, rkey, pdb_id, rel_p, center in receptors:
        p = REPO_ROOT / rel_p
        assert p.exists(), f"Missing receptor file: {p}"
        info = parse_pdb_chains_and_pocket(p, center)
        info["axis"] = axis
        info["receptor_key"] = rkey
        info["pdb_id"] = pdb_id
        out[axis] = info
        top5 = [r["res_label"] for r in info["pocket_residues"][:6]]
        seq_lens = {c: len(s) for c, s in info["chain_sequences"].items()}
        print(f"  {axis:26s} | {rkey:12s} | Pocket={info['n_pocket_residues']:2d} res | Chains={seq_lens} | Top6={top5}", flush=True)

    out_path = REPO_ROOT / "data" / "processed" / "v4_9receptors_pocket_metadata.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved 9-receptor pocket metadata to {out_path}!", flush=True)


if __name__ == "__main__":
    main()
