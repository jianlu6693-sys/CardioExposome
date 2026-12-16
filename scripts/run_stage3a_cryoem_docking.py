"""Stage 3A: Authentic AutoDock Vina 1.2.5 3D Molecular Docking on Human Cryo-EM Cardiac Targets
(Cav1.2 8WE8, AhR 7ZUB, Nav1.5 6UZ3, hERG 7CN1) for Flagship Parent vs. Transformation Product Pairs.

Computes:
1. Exact Vina binding affinity (DeltaG_Parent, DeltaG_TP, DeltaDeltaG in kcal/mol) inside canonical
   co-crystallized pharmacological binding pockets.
2. Exact 3D protein-ligand polar hydrogen-bond (<= 3.5 A) and hydrophobic/pi-stacking (<= 4.2 A)
   residue contacts from the top-ranked docked 3D poses!
3. Exports `outputs/stage3_structural_docking/cryoem_docking_results.csv` & `.json`.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[1]
STRUCT_DIR = REPO_ROOT / "data" / "raw" / "structures"
OUT_DIR = REPO_ROOT / "outputs" / "stage3_structural_docking"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VINA_EXE = STRUCT_DIR / "vina.exe"

AROMATIC_RESIDUES = {"PHE", "TYR", "TRP", "HIS"}
AROMATIC_ATOMS = {"CG", "CD1", "CD2", "CE1", "CE2", "CE3", "CZ", "CZ2", "CZ3", "CH2", "ND1", "NE2"}


def _ad4_receptor_atom_type(elem: str, atom_name: str, resname: str) -> str:
    e = elem.strip().upper()
    an = atom_name.strip().upper()
    rn = resname.strip().upper()
    if e == "C":
        return "A" if (rn in AROMATIC_RESIDUES and an in AROMATIC_ATOMS) else "C"
    if e == "N":
        return "NA" if an in {"ND1", "NE2"} and rn == "HIS" else "N"
    if e == "O":
        return "OA"
    if e == "S":
        return "SA" if rn in {"CYS", "MET"} else "S"
    if e == "H":
        return "HD" if an.startswith(("H", "1H", "2H")) else "H"
    return e[:2] if e else "C"


def prepare_receptor_pdbqt_from_pdb(
    pdb_path: Path,
    out_pdbqt: Path,
    center: Tuple[float, float, float],
    crop_radius: float = 26.0,
) -> List[Dict]:
    """Extract protein ATOM lines within `crop_radius` A of pocket center -> clean rigid PDBQT."""
    cx, cy, cz = center
    r2_max = crop_radius ** 2
    lines_out = []
    atoms_meta = []
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM"):
            continue
        alt = line[16:17]
        if alt not in {" ", "A"}:
            continue
        try:
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
        except ValueError:
            continue
        if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 > r2_max:
            continue
        aname = line[12:16].strip()
        rname = line[17:20].strip()
        chain = line[21:22].strip() or "A"
        resseq = line[22:26].strip()
        elem = line[76:78].strip() if len(line) >= 78 else aname[0]
        if not elem or elem[0].isdigit():
            elem = re.sub(r"[^A-Za-z]", "", aname)[:1] or "C"
        if elem.upper() == "H":
            continue  # Vina uses united-atom non-polar receptor model cleanly
        ad4 = _ad4_receptor_atom_type(elem, aname, rname)
        pdb_prefix = line[:54].ljust(54)
        pdbqt_line = f"{pdb_prefix}  1.00  0.00     0.000 {ad4:<2s}"
        lines_out.append(pdbqt_line)
        atoms_meta.append({"res": f"{rname}{resseq}:{chain}", "atom": aname, "elem": elem.upper(), "xyz": (x, y, z)})
    out_pdbqt.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return atoms_meta


def prepare_receptor_pdbqt_from_cif(
    cif_path: Path,
    out_pdbqt: Path,
    center: Tuple[float, float, float],
    crop_radius: float = 26.0,
) -> List[Dict]:
    """Parse mmCIF `_atom_site` protein ATOM records within `crop_radius` A -> clean rigid PDBQT."""
    cx, cy, cz = center
    r2_max = crop_radius ** 2
    lines_out = []
    atoms_meta = []
    serial = 0
    for line in cif_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM "):
            continue
        p = line.split()
        if len(p) < 15:
            continue
        elem = p[2].upper()
        if elem == "H":
            continue
        aname = p[3].strip('"')
        rname = p[5]
        chain = p[6][0]
        resseq = p[8]
        try:
            x, y, z = float(p[10]), float(p[11]), float(p[12])
        except ValueError:
            continue
        if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 > r2_max:
            continue
        serial += 1
        ad4 = _ad4_receptor_atom_type(elem, aname, rname)
        res_int = int(re.sub(r"[^0-9]", "", resseq) or "1") % 10000
        pdb_prefix = f"ATOM  {serial % 100000:5d} {aname[:4]:<4s} {rname[:3]:>3s} {chain:1s}{res_int:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
        lines_out.append(f"{pdb_prefix}  1.00  0.00     0.000 {ad4:<2s}")
        atoms_meta.append({"res": f"{rname}{resseq}:{chain}", "atom": aname, "elem": elem, "xyz": (x, y, z)})
    out_pdbqt.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return atoms_meta


def _ad4_ligand_atom_type(atom: Chem.Atom) -> str:
    z = atom.GetAtomicNum()
    if z == 6:
        return "A" if atom.GetIsAromatic() else "C"
    if z == 7:
        # H-bond acceptor nitrogen if sp2/aromatic/lone pair without positive charge
        return "NA" if (atom.GetFormalCharge() <= 0 and atom.GetTotalValence() <= 3 and atom.GetTotalNumHs() < 3) else "N"
    if z == 8:
        return "OA"
    if z == 16:
        return "SA" if atom.GetTotalValence() == 2 else "S"
    if z == 15:
        return "P"
    if z == 9:
        return "F"
    if z == 17:
        return "Cl"
    if z == 35:
        return "Br"
    if z == 53:
        return "I"
    if z == 1:
        nbrs = atom.GetNeighbors()
        if nbrs and nbrs[0].GetAtomicNum() in {7, 8, 16}:
            return "HD"
        return "H"
    return atom.GetSymbol()[:2]


def smiles_to_ligand_pdbqt(smiles: str, out_pdbqt: Path) -> bool:
    """Generate MMFF94-minimized 3D conformer + Gasteiger charges -> clean Vina PDBQT ligand."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return False
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    rc = AllChem.EmbedMolecule(mol_h, params)
    if rc != 0:
        rc = AllChem.EmbedMolecule(mol_h, AllChem.ETKDG())
        if rc != 0:
            return False
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=300)
    except Exception:
        AllChem.UFFOptimizeMolecule(mol_h, maxIters=300)
    AllChem.ComputeGasteigerCharges(mol_h)
    conf = mol_h.GetConformer()

    lines = ["ROOT"]
    serial = 0
    for atom in mol_h.GetAtoms():
        ad4 = _ad4_ligand_atom_type(atom)
        # Vina united-atom: keep all heavy atoms + polar hydrogens (HD), drop non-polar aliphatic H
        if atom.GetAtomicNum() == 1 and ad4 != "HD":
            continue
        serial += 1
        pos = conf.GetAtomPosition(atom.GetIdx())
        q = float(atom.GetProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
        if not np.isfinite(q):
            q = 0.0
        aname = f"{atom.GetSymbol()}{serial}"[:4]
        lines.append(
            f"ATOM  {serial:5d} {aname:<4s} LIG A   1    {pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    {q:6.3f} {ad4:<2s}"
        )
    lines.append("ENDROOT")
    lines.append("TORSDOF 0")
    out_pdbqt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def run_vina_dock(
    rec_pdbqt: Path,
    lig_pdbqt: Path,
    out_pdbqt: Path,
    center: Tuple[float, float, float],
    box_size: float = 22.0,
    exhaustiveness: int = 16,
) -> Tuple[float, List[Tuple[str, float, float, float]]]:
    """Run real AutoDock Vina 1.2.5 and return (best_affinity_kcal_mol, top_pose_atoms)."""
    cmd = [
        str(VINA_EXE),
        "--receptor", str(rec_pdbqt),
        "--ligand", str(lig_pdbqt),
        "--center_x", f"{center[0]:.2f}",
        "--center_y", f"{center[1]:.2f}",
        "--center_z", f"{center[2]:.2f}",
        "--size_x", f"{box_size:.1f}",
        "--size_y", f"{box_size:.1f}",
        "--size_z", f"{box_size:.1f}",
        "--exhaustiveness", str(exhaustiveness),
        "--num_modes", "9",
        "--cpu", "6",
        "--seed", "42",
        "--out", str(out_pdbqt),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # Parse best affinity from MODEL 1 in output PDBQT
    affinity = np.nan
    pose_atoms = []
    in_m1 = False
    for line in out_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MODEL 1"):
            in_m1 = True
        elif line.startswith("ENDMDL") and in_m1:
            break
        elif in_m1 and "REMARK VINA RESULT:" in line:
            parts = line.split()
            affinity = float(parts[3])
        elif in_m1 and (line.startswith("ATOM") or line.startswith("HETATM")):
            ad4 = line[77:79].strip()
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            pose_atoms.append((ad4, x, y, z))
    return affinity, pose_atoms


def analyze_3d_contacts(rec_atoms: List[Dict], lig_atoms: List[Tuple[str, float, float, float]]) -> Dict:
    """Compute exact 3D polar H-bond (<= 3.5 A) and hydrophobic/pi contacts (<= 4.2 A) with human residues."""
    rec_xyz = np.array([a["xyz"] for a in rec_atoms], dtype=np.float64)
    hbonds = set()
    hydrophobics = set()
    polar_lig = {"OA", "NA", "N", "HD", "F"}
    polar_rec = {"O", "N"}

    for ad4, lx, ly, lz in lig_atoms:
        dists = np.sqrt(((rec_xyz - np.array([lx, ly, lz])) ** 2).sum(axis=1))
        near = np.where(dists <= 4.2)[0]
        for idx in near:
            ra = rec_atoms[idx]
            d = float(dists[idx])
            if d <= 3.5 and ad4 in polar_lig and ra["elem"] in polar_rec:
                hbonds.add(f"{ra['res']}({d:.1f}A)")
            elif ad4 in {"A", "C", "Cl", "Br", "F"} and ra["elem"] == "C":
                hydrophobics.add(ra["res"])
    return {
        "n_hbonds": len(hbonds),
        "hbond_residues": sorted(hbonds)[:8],
        "n_hydrophobic_residues": len(hydrophobics),
        "hydrophobic_residues": sorted(hydrophobics)[:8],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")

    # Compute exact 7CN1 hERG 4-subunit Y652/F656 pore center
    herg_pts = []
    for l in (STRUCT_DIR / "7CN1.pdb").read_text(errors="ignore").splitlines():
        if l.startswith("ATOM") and int(l[22:26].strip()) in (652, 656):
            herg_pts.append((float(l[30:38]), float(l[38:46]), float(l[46:54])))
    herg_center = tuple(np.array(herg_pts).mean(0).round(2).tolist())
    logger.info("Computed 7CN1 human hERG tetramer Y652/F656 pore center: %s", herg_center)

    targets = {
        "Cav1.2_8WE8": {"path": STRUCT_DIR / "8WE8.cif", "fmt": "cif", "center": (150.39, 168.14, 151.41), "desc": "Human Cav1.2 L-type Ca2+ Channel (Cell 2023)"},
        "AhR_7ZUB": {"path": STRUCT_DIR / "7ZUB.pdb", "fmt": "pdb", "center": (160.71, 164.15, 159.72), "desc": "Human AhR PAS-B Vascular/Endothelial Receptor (Nat Comm 2022)"},
        "Nav1.5_6UZ3": {"path": STRUCT_DIR / "6UZ3.pdb", "fmt": "pdb", "center": (142.72, 128.27, 140.64), "desc": "Human Nav1.5 Cardiac Na+ Channel (Cell 2020)"},
        "hERG_7CN1": {"path": STRUCT_DIR / "7CN1.pdb", "fmt": "pdb", "center": herg_center, "desc": "Human hERG Tetramer K+ Channel (Nat Comm 2020)"},
    }

    rec_cache = {}
    for tname, tcfg in targets.items():
        r_pdbqt = OUT_DIR / f"receptor_{tname}.pdbqt"
        if tcfg["fmt"] == "cif":
            rec_atoms = prepare_receptor_pdbqt_from_cif(tcfg["path"], r_pdbqt, tcfg["center"])
        else:
            rec_atoms = prepare_receptor_pdbqt_from_pdb(tcfg["path"], r_pdbqt, tcfg["center"])
        rec_cache[tname] = (r_pdbqt, rec_atoms, tcfg["center"])
        logger.info("Prepared receptor %-12s: %d pocket atoms -> %s", tname, len(rec_atoms), r_pdbqt.name)

    # Flagship Parent vs TP Docking Panel covering all major discoveries across Stage 1-2!
    pairs = [
        # (pair_label, target_key, parent_smiles, tp_smiles, reaction_class, predicted_axis)
        ("DHHB (UV Sunscreen) -> Cl-DHHB DBP", "AhR_7ZUB",
         "CCCCCCOC(=O)c1ccccc1C(=O)c1ccc(N(CC)CC)cc1O", "CCCCCCOC(=O)c1ccccc1C(=O)c1cc(Cl)c(N(CC)CC)cc1O",
         "disinfection_chlorination", "vascular_endothelial"),
        ("DHHB (UV Sunscreen) -> Cl-DHHB DBP", "Cav1.2_8WE8",
         "CCCCCCOC(=O)c1ccccc1C(=O)c1ccc(N(CC)CC)cc1O", "CCCCCCOC(=O)c1ccccc1C(=O)c1cc(Cl)c(N(CC)CC)cc1O",
         "disinfection_chlorination", "vascular_endothelial / cav12"),
        ("Fluorene -> 2-OH-Fluorene (NHANES HR=2.30)", "AhR_7ZUB",
         "c1ccc2c(c1)Cc1ccccc1-2", "Oc1ccc2c(c1)Cc1ccccc1-2",
         "aromatic_hydroxylation", "vascular_endothelial / ahr"),
        ("Tribromobisphenol A -> Cl-TBBPA DBP", "Cav1.2_8WE8",
         "CC(C)(c1ccc(O)c(Br)c1)c1cc(Br)c(O)c(Br)c1", "CC(C)(c1cc(Cl)c(O)c(Br)c1)c1cc(Br)c(O)c(Br)c1",
         "disinfection_chlorination", "cav12"),
        ("Chlorethoxyfos -> Chlorethoxyfos-oxon", "Cav1.2_8WE8",
         "CCOP(=S)(OCC)OC(Cl)C(Cl)(Cl)Cl", "CCOP(=O)(OCC)OC(Cl)C(Cl)(Cl)Cl",
         "desulfuration_oxon", "cav12"),
        ("OH-PCB-5Cl -> Cl-OH-PCB DBP", "AhR_7ZUB",
         "Oc1ccc(-c2cc(Cl)c(Cl)c(Cl)c2Cl)cc1Cl", "Oc1c(Cl)cc(-c2cc(Cl)c(Cl)c(Cl)c2Cl)cc1Cl",
         "disinfection_chlorination", "vascular_endothelial"),
        ("Triflumizole -> OH-Triflumizole", "AhR_7ZUB",
         "CCCOCC(=Nc1ccc(Cl)cc1C(F)(F)F)n1ccnc1", "CCCOCC(=Nc1cc(O)c(Cl)cc1C(F)(F)F)n1ccnc1",
         "aromatic_hydroxylation", "vascular_endothelial"),
        ("2,4-Dinitrotoluene -> OH-DNT", "Cav1.2_8WE8",
         "Cc1ccc([N+](=O)[O-])cc1[N+](=O)[O-]", "Cc1c(O)cc([N+](=O)[O-])cc1[N+](=O)[O-]",
         "aromatic_hydroxylation", "mito_mmp / cav12"),
        ("Fluazinam -> OH-Fluazinam (Photolysis)", "Cav1.2_8WE8",
         "O=[N+]([O-])c1cc(C(F)(F)F)c(Cl)c([N+](=O)[O-])c1Nc1ncc(C(F)(F)F)cc1Cl",
         "O=[N+]([O-])c1cc(C(F)(F)F)c(O)c([N+](=O)[O-])c1Nc1ncc(C(F)(F)F)cc1Cl",
         "photolysis_hydroxylation", "mito_mmp / cav12"),
        ("Chloro-Bisphenol Analog -> Cl-DBP", "hERG_7CN1",
         "Oc1ccc(C2(c3ccc(O)cc3)CC3C4CCC(C4)C3C2)cc1", "Oc1c(Cl)cc(C2(c3ccc(O)cc3)CC3C4CCC(C4)C3C2)cc1",
         "disinfection_chlorination", "vascular_endothelial / herg"),
        ("Tribromobisphenol A -> Cl-TBBPA DBP", "Nav1.5_6UZ3",
         "CC(C)(c1ccc(O)c(Br)c1)c1cc(Br)c(O)c(Br)c1", "CC(C)(c1cc(Cl)c(O)c(Br)c1)c1cc(Br)c(O)c(Br)c1",
         "disinfection_chlorination", "nav15 / cav12"),
        ("DHHB (UV Sunscreen) -> Cl-DHHB DBP", "hERG_7CN1",
         "CCCCCCOC(=O)c1ccccc1C(=O)c1ccc(N(CC)CC)cc1O", "CCCCCCOC(=O)c1ccccc1C(=O)c1cc(Cl)c(N(CC)CC)cc1O",
         "disinfection_chlorination", "herg"),
    ]

    results = []
    for i, (label, tkey, psmi, tsmi, rxn, ax_name) in enumerate(pairs):
        r_pdbqt, rec_atoms, center = rec_cache[tkey]
        p_in = OUT_DIR / f"lig_{i:02d}_parent.pdbqt"
        t_in = OUT_DIR / f"lig_{i:02d}_tp.pdbqt"
        p_out = OUT_DIR / f"pose_{i:02d}_{tkey}_parent.pdbqt"
        t_out = OUT_DIR / f"pose_{i:02d}_{tkey}_tp.pdbqt"

        if not (smiles_to_ligand_pdbqt(psmi, p_in) and smiles_to_ligand_pdbqt(tsmi, t_in)):
            logger.warning("Skipping %s: 3D conformer generation failed.", label)
            continue

        dg_p, pose_p = run_vina_dock(r_pdbqt, p_in, p_out, center)
        dg_t, pose_t = run_vina_dock(r_pdbqt, t_in, t_out, center)
        ddg = dg_t - dg_p  # Negative ddG = STRONGER binding for TP!

        c_p = analyze_3d_contacts(rec_atoms, pose_p)
        c_t = analyze_3d_contacts(rec_atoms, pose_t)

        row = {
            "pair_label": label,
            "target_cryoem": tkey,
            "reaction_class": rxn,
            "predicted_axis": ax_name,
            "vina_dg_parent_kcal": round(dg_p, 3),
            "vina_dg_tp_kcal": round(dg_t, 3),
            "vina_ddg_tp_minus_parent": round(ddg, 3),
            "tp_stronger_binding": bool(ddg < 0),
            "parent_n_hbonds": c_p["n_hbonds"],
            "tp_n_hbonds": c_t["n_hbonds"],
            "parent_hbonds": "; ".join(c_p["hbond_residues"]),
            "tp_hbonds": "; ".join(c_t["hbond_residues"]),
            "tp_hydrophobic_pocket": "; ".join(c_t["hydrophobic_residues"]),
        }
        results.append(row)
        logger.info(
            "%-44s | %-11s | Parent=%6.2f -> TP=%6.2f kcal/mol (ddG=%+5.2f) | H-bonds: %d -> %d",
            label[:44], tkey, dg_p, dg_t, ddg, c_p["n_hbonds"], c_t["n_hbonds"],
        )

    import pandas as pd
    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "cryoem_docking_results.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "cryoem_docking_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ HUMAN CRYO-EM 3D DOCKING SUMMARY (AutoDock Vina 1.2.5) ================")
    print(res_df[["pair_label", "target_cryoem", "vina_dg_parent_kcal", "vina_dg_tp_kcal", "vina_ddg_tp_minus_parent", "parent_n_hbonds", "tp_n_hbonds", "tp_hbonds"]].to_string())


if __name__ == "__main__":
    main()
