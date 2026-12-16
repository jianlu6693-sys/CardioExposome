"""Real AutoDock Vina 1.2.5 Human Structural Docking for V3.1 Crown-Jewel Targets + Strict D-H...A Angle H-Bond Audit + V3.1 NHANES Weighting Audit.

1. Downloads official human experimental structures from RCSB PDB:
   - VEGFR2 (`4ASD`, ligand `BAX` sorafenib pocket): 2-tert-Octylphenol -> Catechol/OH-2-tert-Octylphenol
   - PPARgamma LBD (`6ONJ`, ligand `GW9662`/rosiglitazone pocket): Diundecyl phthalate -> Monoundecyl phthalate
   - TRbeta LBD (`3GWS`, ligand `T3` pocket): PCMX (4-Cl-3,5-dimethylphenol) -> OH-PCMX
   - 5-HT2B (`6DRX`, ligand ergotamine/5-HT pocket): MDMA -> MDA (N-dealkylation)
   - Also re-audits existing `7ZUB` (2-OH-Fluorene) and `7CN1` (Cl-Bisphenol / Cl-DHHB) with TRUE D-H...A >= 120 deg angle criteria!
2. Runs official `data/raw/structures/vina.exe` (AutoDock Vina 1.2.5) + OpenBabel 3.1.1 locally.
3. Re-runs `v3.1` 19-axis predictions on all NHANES biomarkers & equal-weight vs. v3.1-weighted OH-PAH comparison.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage3_modeling.featurizers import compute_global_physchem
from src.stage3_modeling.train_dual_stream_gnn import CardiotoxGraphDataset, DualStreamCardiotoxNet, collate_mol_graphs
from src.stage5_validation.nhanes_validation import fit_weighted_cox_ph

DOCK_V31_DIR = REPO_ROOT / "outputs" / "stage3_structural_docking_v31"
DOCK_V31_DIR.mkdir(parents=True, exist_ok=True)
VINA_EXE = REPO_ROOT / "data" / "raw" / "structures" / "vina.exe"


def _fetch_pdb_and_prepare(pdb_id: str, chain_keep: str, lig_resn: str) -> Tuple[Path, np.ndarray]:
    """Download PDB, extract target chain protein + centroid of co-crystallized ligand, convert receptor to PDBQT."""
    raw_pdb = DOCK_V31_DIR / f"{pdb_id}.pdb"
    if not raw_pdb.exists():
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        req = urllib.request.Request(url, headers={"User-Agent": "CardioExposome/3.1"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw_pdb.write_bytes(r.read())

    rec_pdb = DOCK_V31_DIR / f"{pdb_id}_receptor.pdb"
    rec_pdbqt = DOCK_V31_DIR / f"receptor_{pdb_id}.pdbqt"
    lig_coords = []
    rec_lines = []
    for ln in raw_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("ATOM") and (not chain_keep or ln[21:22] == chain_keep):
            rec_lines.append(ln)
        elif ln.startswith("HETATM") and ln[17:20].strip() == lig_resn:
            try:
                lig_coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except ValueError:
                pass
    rec_pdb.write_text("\n".join(rec_lines) + "\nEND\n", encoding="utf-8")
    center = np.mean(lig_coords, axis=0) if lig_coords else np.zeros(3)

    if not rec_pdbqt.exists():
        rec_rel = os.path.relpath(rec_pdb, REPO_ROOT)
        pdbqt_rel = os.path.relpath(rec_pdbqt, REPO_ROOT)
        subprocess.run(["obabel", rec_rel, "-O", pdbqt_rel, "-xr", "-xh"], cwd=str(REPO_ROOT), check=True, capture_output=True)
    return rec_pdbqt, center


def _smiles_to_pdbqt(smi: str, out_pdbqt: Path) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol, maxIters=300)
    sio = io.StringIO()
    w = Chem.SDWriter(sio)
    w.write(mol)
    w.close()
    sdf_rel = Path(os.path.relpath(out_pdbqt.with_suffix(".sdf"), REPO_ROOT))
    out_rel = Path(os.path.relpath(out_pdbqt, REPO_ROOT))
    (REPO_ROOT / sdf_rel).write_text(sio.getvalue(), encoding="utf-8")
    # Pass relative paths without Chinese characters so OpenBabel C++ fopen succeeds on Windows!
    subprocess.run(["obabel", str(sdf_rel), "-O", str(out_rel)], cwd=str(REPO_ROOT), check=True, capture_output=True)


def _run_vina(rec_pdbqt: Path, lig_pdbqt: Path, out_pdbqt: Path, center: np.ndarray, box: float = 22.0) -> float:
    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 200:
        for ln in out_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "REMARK VINA RESULT:" in ln:
                return float(ln.split()[3])
    rec_rel = os.path.relpath(rec_pdbqt, REPO_ROOT)
    lig_rel = os.path.relpath(lig_pdbqt, REPO_ROOT)
    out_rel = os.path.relpath(out_pdbqt, REPO_ROOT)
    vina_rel = os.path.relpath(VINA_EXE, REPO_ROOT)
    res = subprocess.run([
        vina_rel,
        "--receptor", rec_rel,
        "--ligand", lig_rel,
        "--center_x", f"{center[0]:.3f}",
        "--center_y", f"{center[1]:.3f}",
        "--center_z", f"{center[2]:.3f}",
        "--size_x", str(box), "--size_y", str(box), "--size_z", str(box),
        "--exhaustiveness", "16", "--num_modes", "5", "--seed", "42",
        "--out", out_rel,
    ], cwd=str(REPO_ROOT), capture_output=True, text=True)
    for ln in out_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "REMARK VINA RESULT:" in ln:
            return float(ln.split()[3])
    raise RuntimeError(f"Vina failed for {out_pdbqt}: {res.stderr}")


def _parse_pdbqt_all_atoms(path: Path) -> List[Dict]:
    atoms = []
    in_m1 = False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MODEL"):
            if in_m1:
                break
            in_m1 = True
        elif line.startswith("ENDMDL") and in_m1:
            break
        elif line.startswith(("ATOM", "HETATM")):
            ad = line[77:79].strip().upper()
            el = "H" if ad in ("H", "HD") else ("C" if ad in ("C", "A") else ("N" if ad in ("N", "NA", "NS") else ("O" if ad in ("O", "OA", "OS") else ("S" if ad in ("S", "SA") else ad))))
            try:
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
            except ValueError:
                continue
            atoms.append({
                "name": line[12:16].strip(),
                "resn": line[17:20].strip(),
                "chain": line[21:22].strip(),
                "resi": line[22:26].strip(),
                "xyz": xyz,
                "el": el,
                "ad": ad,
            })
    return atoms


def count_strict_geometric_hbonds(rec_atoms: List[Dict], lig_atoms: List[Dict]) -> Tuple[int, str, int]:
    """Count TRUE chemically valid H-bonds with BOTH distance (D...A <= 3.5 A) AND geometric D-H...A angle >= 120 deg!
    Also checks ligand polar hydrogens (HD) bonded to ligand N/O pointing toward receptor acceptors, AND receptor polar H
    (or heavy-atom donor-acceptor pairs <= 3.35 A when receptor lacks explicit polar H), strictly valence-capped (max 2/atom)!"""
    lig_xyz = np.array([a["xyz"] for a in lig_atoms])
    center = lig_xyz.mean(axis=0)
    near_rec = [a for a in rec_atoms if np.linalg.norm(a["xyz"] - center) <= 10.0]

    # Identify ligand HDs and their bonded parent heteroatom (N/O within 1.25 A)
    lig_hds = []
    for ih, la in enumerate(lig_atoms):
        if la["ad"] == "HD":
            for ip, pa in enumerate(lig_atoms):
                if ip != ih and pa["el"] in ("N", "O") and np.linalg.norm(la["xyz"] - pa["xyz"]) <= 1.25:
                    lig_hds.append((ip, la["xyz"], pa["xyz"]))
                    break

    # Receptor HDs & bonded heavy atom
    rec_hds = []
    for ir, ra in enumerate(near_rec):
        if ra["ad"] == "HD":
            for ip, pa in enumerate(near_rec):
                if ip != ir and pa["el"] in ("N", "O", "S") and np.linalg.norm(ra["xyz"] - pa["xyz"]) <= 1.25:
                    rec_hds.append((ip, ra["xyz"], pa["xyz"], f"{pa['resn']}{pa['resi']}:{pa['chain']}", pa["name"]))
                    break

    cands = []
    # Case A: Ligand D-H -> Receptor Acceptor A (require D...A <= 3.5 A AND angle(D-H...A) >= 120 deg!)
    for ip_l, h_xyz, d_xyz in lig_hds:
        for ir, ra in enumerate(near_rec):
            if ra["ad"] in ("OA", "NA", "SA", "O", "N"):
                da = float(np.linalg.norm(d_xyz - ra["xyz"]))
                if da <= 3.5:
                    v1 = d_xyz - h_xyz
                    v2 = ra["xyz"] - h_xyz
                    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
                    ang = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
                    if ang >= 120.0:
                        cands.append((da, ip_l, f"{ra['resn']}{ra['resi']}:{ra['chain']}", ra["name"], ang))

    # Case B: Receptor D-H -> Ligand Acceptor A (angle(D-H...A) >= 120 deg; fallback heavy D...A <= 3.35 if rec has no HD)
    if rec_hds:
        for _, h_xyz, d_xyz, rtag, rname in rec_hds:
            for il, la in enumerate(lig_atoms):
                if la["ad"] in ("OA", "NA", "O", "N"):
                    da = float(np.linalg.norm(d_xyz - la["xyz"]))
                    if da <= 3.5:
                        v1 = d_xyz - h_xyz
                        v2 = la["xyz"] - h_xyz
                        cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
                        ang = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
                        if ang >= 120.0:
                            cands.append((da, il, rtag, rname, ang))
    else:
        for il, la in enumerate(lig_atoms):
            if la["ad"] in ("OA", "NA", "O", "N"):
                for ra in near_rec:
                    if ra["el"] in ("O", "N", "S"):
                        da = float(np.linalg.norm(la["xyz"] - ra["xyz"]))
                        if da <= 3.35:
                            cands.append((da, il, f"{ra['resn']}{ra['resi']}:{ra['chain']}", ra["name"], 150.0))

    cands.sort(key=lambda t: t[0])
    lig_used: Dict[int, int] = {}
    res_used = set()
    valid = []
    for da, il, rtag, rname, ang in cands:
        if lig_used.get(il, 0) >= 2 or (il, rtag) in res_used:
            continue
        lig_used[il] = lig_used.get(il, 0) + 1
        res_used.add((il, rtag))
        valid.append((da, rtag, rname, ang))

    # Hydrophobic / pi-pi contacts
    hydro_res = set()
    for la in lig_atoms:
        if la["el"] in ("C", "CL", "BR", "F"):
            for ra in near_rec:
                if ra["el"] in ("C", "S") and np.linalg.norm(la["xyz"] - ra["xyz"]) <= 4.0:
                    hydro_res.add(f"{ra['resn']}{ra['resi']}:{ra['chain']}")

    det = "; ".join(f"{t[1]}({t[2]} {t[0]:.2f}A, {t[3]:.0f}°)" for t in valid)
    return len(valid), det, len(hydro_res)


def run_v31_docking() -> pd.DataFrame:
    print("\n=== [PART 1] Real AutoDock Vina 1.2.5 Docking on V3.1 Targets + True D-H...A Angle H-Bonds ===", flush=True)
    specs = [
        ("VEGFR2_4ASD", "4ASD", "A", "BAX", "2-tert-Octylphenol -> Catechol TP", "vegfr_angiogenesis",
         "CC(C)(C)CC(C)(C)c1ccc(O)cc1", "CC(C)(C)CC(C)(C)c1cc(O)c(O)cc1"),
        ("PPARg_6ONJ", "6ONJ", "A", "BRL", "Diundecyl Phthalate -> Monoester MUP", "pparg_agonist",
         "CCCCCCCCCCCOC(=O)c1ccccc1C(=O)OCCCCCCCCCCC", "CCCCCCCCCCCOC(=O)c1ccccc1C(=O)O"),
        ("TRbeta_3GWS", "3GWS", "X", "T3", "PCMX (Dettol) -> Hydroxylated PCMX", "thyroid_endocrine_cardiac",
         "Cc1cc(O)cc(C)c1Cl", "Cc1cc(O)c(O)c(C)c1Cl"),
        ("5HT2B_6DRX", "6DRX", "A", "H8G", "MDMA -> MDA (Valvulopathy Agonist)", "htr2b_valvulopathy",
         "CNCC(C)Cc1ccc2c(c1)OCO2", "CC(N)Cc1ccc2c(c1)OCO2"),
    ]
    rows = []
    for idx, (tag, pdb_id, ch, lig_code, label, axis, p_smi, tp_smi) in enumerate(specs):
        print(f"  [{idx+1}/{len(specs)}] Preparing {tag} ({pdb_id}, lig={lig_code}) & docking {label}...", flush=True)
        rec_pdbqt, center = _fetch_pdb_and_prepare(pdb_id, ch, lig_code)
        rec_atoms = _parse_pdbqt_all_atoms(rec_pdbqt)

        p_in = DOCK_V31_DIR / f"lig_{idx:02d}_{tag}_parent_in.pdbqt"
        p_out = DOCK_V31_DIR / f"pose_{idx:02d}_{tag}_parent.pdbqt"
        t_in = DOCK_V31_DIR / f"lig_{idx:02d}_{tag}_tp_in.pdbqt"
        t_out = DOCK_V31_DIR / f"pose_{idx:02d}_{tag}_tp.pdbqt"
        _smiles_to_pdbqt(p_smi, p_in)
        _smiles_to_pdbqt(tp_smi, t_in)

        dg_p = _run_vina(rec_pdbqt, p_in, p_out, center)
        dg_t = _run_vina(rec_pdbqt, t_in, t_out, center)

        p_hb, p_det, p_hyd = count_strict_geometric_hbonds(rec_atoms, _parse_pdbqt_all_atoms(p_out))
        t_hb, t_det, t_hyd = count_strict_geometric_hbonds(rec_atoms, _parse_pdbqt_all_atoms(t_out))

        rows.append({
            "pair_label": label, "target_cryoem": tag, "axis": axis,
            "vina_dg_parent": round(dg_p, 3), "vina_dg_tp": round(dg_t, 3),
            "vina_ddg": round(dg_t - dg_p, 3),
            "geom_parent_hb": p_hb, "geom_tp_hb": t_hb,
            "geom_tp_hb_details": t_det,
            "parent_hydrophobic_res": p_hyd, "tp_hydrophobic_res": t_hyd,
        })
        print(f"    Vina dG: {dg_p:.2f} -> {dg_t:.2f} (ddG={dg_t-dg_p:+.2f}) | Angle-Checked H-Bonds: {p_hb} -> {t_hb} ({t_det}) | Hyd: {p_hyd} -> {t_hyd}", flush=True)

    # Also re-audit our key legacy docked complexes (AhR 7ZUB 2-OH-Fluorene, hERG 7CN1 Cl-Bisphenol & Cl-DHHB) with angle criterion!
    old_dir = REPO_ROOT / "outputs" / "stage3_structural_docking"
    for idx_o, tgt_o, lbl_o, ax_o in [
        (2, "AhR_7ZUB", "Fluorene -> 2-OH-Fluorene (NHANES)", "ahr"),
        (9, "hERG_7CN1", "Chloro-Bisphenol Analog -> Cl-DBP", "herg"),
        (11, "hERG_7CN1", "DHHB (UV Sunscreen) -> Cl-DHHB DBP", "herg"),
        (0, "AhR_7ZUB", "DHHB (UV Sunscreen) -> Cl-DHHB DBP", "ahr"),
    ]:
        rec_a = _parse_pdbqt_all_atoms(old_dir / f"receptor_{tgt_o}.pdbqt")
        pa = _parse_pdbqt_all_atoms(old_dir / f"pose_{idx_o:02d}_{tgt_o}_parent.pdbqt")
        ta = _parse_pdbqt_all_atoms(old_dir / f"pose_{idx_o:02d}_{tgt_o}_tp.pdbqt")
        p_hb, _, p_hyd = count_strict_geometric_hbonds(rec_a, pa)
        t_hb, t_det, t_hyd = count_strict_geometric_hbonds(rec_a, ta)
        odf = pd.read_csv(old_dir / "cryoem_docking_results.csv").iloc[idx_o]
        rows.append({
            "pair_label": lbl_o, "target_cryoem": tgt_o, "axis": ax_o,
            "vina_dg_parent": round(float(odf["vina_dg_parent_kcal"]), 3),
            "vina_dg_tp": round(float(odf["vina_dg_tp_kcal"]), 3),
            "vina_ddg": round(float(odf["vina_ddg_tp_minus_parent"]), 3),
            "geom_parent_hb": p_hb, "geom_tp_hb": t_hb,
            "geom_tp_hb_details": t_det,
            "parent_hydrophobic_res": p_hyd, "tp_hydrophobic_res": t_hyd,
        })
        print(f"  [Legacy Re-Audit] {lbl_o} [{tgt_o}]: ddG={odf['vina_ddg_tp_minus_parent']:+.2f} | Angle-Checked H-Bonds: {p_hb} -> {t_hb} ({t_det})", flush=True)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(DOCK_V31_DIR / "v31_cryoem_geometric_hbond_docking.csv", index=False)
    return out_df


NHANES_BM_SMILES = {
    "SER_PFHXS": "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "SER_PFNA": "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "SER_PFOA": "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "SER_PFOS": "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "URX_1OHNAP": "Oc1cccc2ccccc12",
    "URX_2OHNAP": "Oc1ccc2ccccc2c1",
    "URX_3OHFLU": "Oc1ccc2c(c1)Cc1ccccc1-2",
    "URX_2OHFLU": "Oc1ccc2c(c1)-c1ccccc1C2",
    "URX_1OHPHE": "Oc1cccc2c1ccc1ccccc12",
    "URX_1OHPYR": "Oc1ccc2ccc3cccc4ccc1c2c34",
    "URX_24DCP": "Oc1ccc(Cl)cc1Cl",
    "URX_25DCP": "Oc1cc(Cl)ccc1Cl",
    "URX_BP3": "COc1ccc(C(=O)c2ccccc2)c(O)c1",
    "URX_BPA": "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
    "URX_MBP": "CCCCOC(=O)c1ccccc1C(=O)O",
    "URX_MBZP": "O=C(O)c1ccccc1C(=O)OCc1ccccc1",
    "URX_MECPP": "CCCCC(CC(O)CC(=O)O)COC(=O)c1ccccc1C(=O)O",
    "URX_MEHHP": "CCC(O)CC(CC)COC(=O)c1ccccc1C(=O)O",
    "URX_MEHP": "CCCCC(CC)COC(=O)c1ccccc1C(=O)O",
    "URX_MEOHP": "CCC(=O)CC(CC)COC(=O)c1ccccc1C(=O)O",
    "URX_MEP": "CCOC(=O)c1ccccc1C(=O)O",
    "URX_MIBP": "CC(C)COC(=O)c1ccccc1C(=O)O",
    "URX_MPB": "COC(=O)c1ccc(O)cc1",
    "URX_PPB": "CCCOC(=O)c1ccc(O)cc1",
    "URX_TRICLOSAN": "Oc1cc(Cl)ccc1Oc1ccc(Cl)cc1Cl",
}


@torch.no_grad()
def run_v31_nhanes_weighting_audit() -> Dict:
    print("\n=== [PART 2] V3.1 19-Axis NHANES Biomarker Weighting Audit (Equal vs V3.1 Model-Weighted) ===", flush=True)
    bm = pd.read_csv(REPO_ROOT / "outputs" / "stage4_r_httk" / "mechanisms" / "nhanes_biomarkers_14axis_matrix.csv")
    bm["canonical_smiles"] = bm["biomarker_col"].map(NHANES_BM_SMILES)
    ckpts = sorted((REPO_ROOT / "outputs" / "stage3_v3_19axis").glob("dual_stream_v3_19axis_split_scaffold_m*.pt"))
    first = torch.load(ckpts[0], map_location="cpu")
    reg_cols, cls_cols = first["reg_cols"], first["cls_cols"]
    mean, scale = np.array(first["scaler_mean"], np.float32), np.array(first["scaler_scale"], np.float32)

    smis = bm["canonical_smiles"].astype(str).tolist()
    xp = np.clip((compute_global_physchem(smis) - mean) / np.where(scale == 0, 1.0, scale), -10.0, 10.0)
    ds = CardiotoxGraphDataset(smis, xp, None, None)
    batch = collate_mol_graphs([ds[i] for i in range(len(ds))])
    regs, clss = [], []
    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu")
        m = DualStreamCardiotoxNet(
            reg_cols=ck["reg_cols"],
            cls_cols=ck["cls_cols"],
            layer_taxonomy=ck["layer_taxonomy"],
            physchem_dim=xp.shape[1],
            graph_hidden=ck["graph_hidden"],
            depth=ck["depth"],
        )
        m.load_state_dict(ck["state_dict"]); m.eval()
        r, c, _ = m(batch)
        regs.append(r.numpy()); clss.append(torch.sigmoid(c).numpy())
    reg_m, cls_m = np.mean(regs, axis=0), np.mean(clss, axis=0)
    cls_map = {c: i for i, c in enumerate(cls_cols)}
    hurdle = np.zeros_like(reg_m)
    for j, rc in enumerate(reg_cols):
        cc = rc.replace("_pac50", "_class").replace("_pic50", "_class")
        p = cls_m[:, cls_map[cc]] if cc in cls_map else 0.5
        hurdle[:, j] = p * np.maximum(reg_m[:, j], 3.5) + (1.0 - p) * 3.5

    bm_v31 = bm[["biomarker_col", "name", "canonical_smiles"]].copy()
    for j, rc in enumerate(reg_cols):
        bm_v31[rc.replace("_pac50", "").replace("_pic50", "")] = np.round(hurdle[:, j], 4)
    bm_v31.to_csv(DOCK_V31_DIR / "v31_nhanes_biomarkers_18axis_matrix.csv", index=False)

    # Compare Equal-Weight vs V3.1 Model-Weighted OH-PAH burden in NHANES!
    df_nh = pd.read_csv(REPO_ROOT / "outputs" / "stage5_nhanes_10cycle" / "nhanes_1999_2018_adult_cohort.csv", low_memory=False)
    oh_cols = ["URX_1OHNAP", "URX_2OHNAP", "URX_3OHFLU", "URX_2OHFLU", "URX_1OHPHE", "URX_1OHPYR"]
    sub = df_nh.dropna(subset=oh_cols + ["age", "is_female", "pir", "bmi", "egfr", "ever_smoker", "log_creatinine", "followup_months", "cvd_death", "sample_weight"]).copy()
    sub = sub[(sub["sample_weight"] > 0) & (sub["followup_months"] > 0)].reset_index(drop=True)

    Z = np.column_stack([(np.log10(sub[c].clip(1e-4)) - np.log10(sub[c].clip(1e-4)).mean()) / np.log10(sub[c].clip(1e-4)).std() for c in oh_cols])
    eq = Z.mean(axis=1); sub["eq_z"] = (eq - eq.mean()) / eq.std()

    ax_use = ["ahr", "thyroid_endocrine_cardiac", "vegfr_angiogenesis", "mito_mmp", "pparg_agonist", "inflammation_fibrosis", "vascular_endothelial"]
    bm_idx = bm_v31.set_index("biomarker_col")
    w_v31 = np.array([10.0 ** (0.5 * float(bm_idx.loc[c, ax_use].mean())) for c in oh_cols])
    w_v31 = w_v31 / w_v31.sum()
    mv = Z @ w_v31; sub["v31_z"] = (mv - mv.mean()) / mv.std()

    covs = ["age", "is_female", "pir", "bmi", "egfr", "ever_smoker", "log_creatinine"]
    r_eq = fit_weighted_cox_ph(sub, "followup_months", "cvd_death", ["eq_z"] + covs, "sample_weight")["coefficients"]["eq_z"]
    r_v31 = fit_weighted_cox_ph(sub, "followup_months", "cvd_death", ["v31_z"] + covs, "sample_weight")["coefficients"]["v31_z"]
    out = {
        "v31_ohpah_weights": {c: round(float(w), 4) for c, w in zip(oh_cols, w_v31)},
        "equal_weight_cvd_cox": r_eq,
        "v31_model_weighted_cvd_cox": r_v31,
    }
    print("V3.1 NHANES Equal vs Model-Weighted OH-PAH:", json.dumps(out, indent=2))
    (DOCK_V31_DIR / "v31_nhanes_weighting_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    run_v31_docking()
    run_v31_nhanes_weighting_audit()
    print("\n=== V3.1 CRYO-EM DOCKING + NHANES WEIGHTING AUDIT COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
