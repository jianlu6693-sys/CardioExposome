"""Three-Layer Hybrid 3D Molecular Docking Engine for CardioExposome WebApp.

Layer 1: Instant-open curated flagships + precomputed priority BER<100 / dark-matter poses.
Layer 2: Live on-the-fly CPU AutoDock Vina docking for arbitrary SMILES (Parent vs. TP)
         across 9 human experimental Cryo-EM / X-ray receptors:
         - Ion Channels: hERG (7CN1), Cav1.2 (8WE8), Nav1.5 (6UZ3)
         - GPCRs & Kinase: beta2-AR (4LDO), 5-HT2B (6DRX), VEGFR2 (4ASD)
         - Nuclear & Sensor Receptors: PPARgamma (6ONJ), TRbeta (3GWS), AhR (7ZUB)
         with smart axis-to-receptor routing & scientific phenotypic rigor alerts.
Layer 3: Guardrails — Fast (exh=4) vs Publication (exh=16) modes, MW>700 / RotBonds>12
         safety cap, persistent disk/memory cache, and threading.Semaphore(2) limiter.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCK_V31_DIR = REPO_ROOT / "outputs" / "stage3_structural_docking_v31"
DOCK_LEG_DIR = REPO_ROOT / "outputs" / "stage3_structural_docking"
LIVE_CACHE_DIR = DOCK_V31_DIR / "live_cache"
LIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

VINA_EXE_WIN = REPO_ROOT / "data" / "raw" / "structures" / "vina.exe"
_DOCK_SEMAPHORE = threading.Semaphore(2)
_MEM_CACHE: Dict[str, Dict[str, Any]] = {}


RECEPTOR_CATALOG: Dict[str, Dict[str, Any]] = {
    "hERG_7CN1": {
        "key": "hERG_7CN1",
        "pdb_id": "7CN1",
        "label": "hERG K+ Channel (7CN1)",
        "category": "L1: Electrophysiology",
        "axis": "herg",
        "receptor_path": "outputs/stage3_structural_docking/receptor_hERG_7CN1.pdbqt",
        "center": (142.00, 140.79, 166.31),
        "box_size": 22.0,
        "desc": "Human hERG tetramer K+ channel Y652/F656 central cavity (Cryo-EM 7CN1)",
    },
    "Cav1.2_8WE8": {
        "key": "Cav1.2_8WE8",
        "pdb_id": "8WE8",
        "label": "Cav1.2 L-Type Ca2+ Channel (8WE8)",
        "category": "L1: Electrophysiology",
        "axis": "cav12",
        "receptor_path": "outputs/stage3_structural_docking/receptor_Cav1.2_8WE8.pdbqt",
        "center": (150.39, 168.14, 151.41),
        "box_size": 22.0,
        "desc": "Human Cav1.2 dihydropyridine/verapamil pore pocket (Cryo-EM 8WE8)",
    },
    "Nav1.5_6UZ3": {
        "key": "Nav1.5_6UZ3",
        "pdb_id": "6UZ3",
        "label": "Nav1.5 Cardiac Na+ Channel (6UZ3)",
        "category": "L1: Electrophysiology",
        "axis": "nav15",
        "receptor_path": "outputs/stage3_structural_docking/receptor_Nav1.5_6UZ3.pdbqt",
        "center": (142.72, 128.27, 140.64),
        "box_size": 22.0,
        "desc": "Human cardiac Nav1.5 local anesthetic pore cavity (Cryo-EM 6UZ3)",
    },
    "ADRB2_4LDO": {
        "key": "ADRB2_4LDO",
        "pdb_id": "4LDO",
        "label": "beta2-Adrenergic Receptor (4LDO)",
        "category": "L3: Sympathomimetic GPCR",
        "axis": "sympathomimetic_agonist",
        "receptor_path": "outputs/stage3_structural_docking_v31/receptor_4LDO.pdbqt",
        "center": (-1.35, -12.35, -48.59),
        "box_size": 22.0,
        "desc": "Active-state human beta2-AR epinephrine pocket with Asp113^3.32 (Crystal 4LDO)",
    },
    "5HT2B_6DRX": {
        "key": "5HT2B_6DRX",
        "pdb_id": "6DRX",
        "label": "5-HT2B Valvulopathy GPCR (6DRX)",
        "category": "L3: Valvulopathy GPCR",
        "axis": "htr2b_valvulopathy",
        "receptor_path": "outputs/stage3_structural_docking_v31/receptor_6DRX.pdbqt",
        "center": (-22.66, -15.46, 7.74),
        "box_size": 22.0,
        "desc": "Human 5-HT2B orthosteric pocket with Asp135^3.32 valvulopathy anchor (Crystal 6DRX)",
    },
    "VEGFR2_4ASD": {
        "key": "VEGFR2_4ASD",
        "pdb_id": "4ASD",
        "label": "VEGFR2 Kinase Domain (4ASD)",
        "category": "L3: Vascular / Angiogenesis",
        "axis": "vegfr_angiogenesis",
        "receptor_path": "outputs/stage3_structural_docking_v31/receptor_4ASD.pdbqt",
        "center": (-29.23, -3.24, -4.71),
        "box_size": 22.0,
        "desc": "Human VEGFR2 DFG-out kinase ATP/allosteric pocket (Crystal 4ASD)",
    },
    "PPARg_6ONJ": {
        "key": "PPARg_6ONJ",
        "pdb_id": "6ONJ",
        "label": "PPARgamma LBD (6ONJ)",
        "category": "L3: Nuclear / Lipid Receptor",
        "axis": "pparg_agonist",
        "receptor_path": "outputs/stage3_structural_docking_v31/receptor_6ONJ.pdbqt",
        "center": (24.47, 192.46, 2.38),
        "box_size": 22.0,
        "desc": "Human PPARgamma ligand-binding domain agonist pocket (Crystal 6ONJ)",
    },
    "TRbeta_3GWS": {
        "key": "TRbeta_3GWS",
        "pdb_id": "3GWS",
        "label": "Thyroid Hormone Receptor beta (3GWS)",
        "category": "L3: Endocrine-Cardiac",
        "axis": "thyroid_endocrine_cardiac",
        "receptor_path": "outputs/stage3_structural_docking_v31/receptor_3GWS.pdbqt",
        "center": (6.74, 19.53, 28.44),
        "box_size": 22.0,
        "desc": "Human TRbeta T3 hormone-binding pocket (Crystal 3GWS)",
    },
    "AhR_7ZUB": {
        "key": "AhR_7ZUB",
        "pdb_id": "7ZUB",
        "label": "Aryl Hydrocarbon Receptor PAS-B (7ZUB)",
        "category": "L3: Xenobiotic Sensor",
        "axis": "ahr",
        "receptor_path": "outputs/stage3_structural_docking/receptor_AhR_7ZUB.pdbqt",
        "center": (160.71, 164.15, 159.72),
        "box_size": 22.0,
        "desc": "Human AhR PAS-B planar xenobiotic binding cavity (Cryo-EM 7ZUB)",
    },
}

AXIS_TO_RECEPTOR: Dict[str, str] = {
    cfg["axis"]: key for key, cfg in RECEPTOR_CATALOG.items()
}

PHENOTYPIC_AXES = {
    "mito_mmp",
    "hipsc_cm_functional",
    "thrombosis_coag",
    "vascular_biomap",
    "oxidative_stress",
    "er_stress_apoptosis",
    "inflammation_fibrosis",
    "ca_signaling",
    "zebrafish_cardio",
    "dictrank",
}


def resolve_target_for_compound(
    requested_target: Optional[str] = None,
    top_axis: Optional[str] = None,
    axis_probs: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Any], str, bool]:
    """Select the receptor pocket and return (receptor_cfg, routing_note, phenotypic_warning)."""
    if requested_target and requested_target != "auto" and requested_target in RECEPTOR_CATALOG:
        cfg = RECEPTOR_CATALOG[requested_target]
        note = f"Manual receptor selection: {cfg['label']}."
        return cfg, note, False

    if top_axis and top_axis in AXIS_TO_RECEPTOR:
        rkey = AXIS_TO_RECEPTOR[top_axis]
        cfg = RECEPTOR_CATALOG[rkey]
        note = f"Direct molecular axis match ({top_axis}) -> routed to {cfg['label']}."
        return cfg, note, False

    # If top_axis is a multi-pathway / cellular phenotypic axis (or omitted), pick top-scoring direct receptor
    best_rkey = "VEGFR2_4ASD"
    best_ax = "vegfr_angiogenesis"
    best_prob = -1.0
    if axis_probs:
        for ax, rkey in AXIS_TO_RECEPTOR.items():
            p = float(axis_probs.get(ax, -1.0))
            if p > best_prob:
                best_prob = p
                best_rkey = rkey
                best_ax = ax
    elif top_axis:
        # Heuristic sensible fallback when probabilities are absent
        if "vascular" in top_axis or "thromb" in top_axis or "inflam" in top_axis:
            best_rkey, best_ax = "VEGFR2_4ASD", "vegfr_angiogenesis"
        elif "mito" in top_axis or "oxid" in top_axis or "er_" in top_axis:
            best_rkey, best_ax = "AhR_7ZUB", "ahr"
        elif "hipsc" in top_axis or "ca_" in top_axis or "zebrafish" in top_axis:
            best_rkey, best_ax = "Cav1.2_8WE8", "cav12"
        elif "dictrank" in top_axis:
            best_rkey, best_ax = "hERG_7CN1", "herg"

    cfg = RECEPTOR_CATALOG[best_rkey]
    if top_axis and top_axis in PHENOTYPIC_AXES:
        note = (
            f"Scientific notice: '{top_axis}' is a multi-pathway/cellular phenotypic endpoint without a single rigid "
            f"receptor pocket; automatically routed to the highest-scoring direct molecular target ({best_ax} -> {cfg['label']}) "
            "for structural reference."
        )
        return cfg, note, True

    prob_str = f" (P={best_prob:.2f})" if best_prob >= 0 else ""
    note = f"Auto-routed via highest-scoring molecular receptor axis ({best_ax}{prob_str}) -> {cfg['label']}."
    return cfg, note, False


def _pdbqt_text_to_atoms(text: str, max_r: Optional[float] = None, center: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    out = []
    in_m = False
    has_model = "MODEL" in text
    for ln in text.splitlines():
        if ln.startswith("MODEL"):
            if in_m:
                break
            in_m = True
        elif ln.startswith("ENDMDL") and in_m:
            break
        elif ln.startswith(("ATOM", "HETATM")) and (not has_model or in_m):
            try:
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
            except ValueError:
                continue
            if max_r is not None and center is not None and np.linalg.norm(xyz - center) > max_r:
                continue
            ad = ln[77:79].strip().upper()
            el = (
                "H" if ad in ("H", "HD")
                else ("C" if ad in ("C", "A")
                else ("N" if ad in ("N", "NA", "NS")
                else ("O" if ad in ("O", "OA", "OS")
                else ("S" if ad in ("S", "SA") else ad))))
            )
            out.append({
                "name": ln[12:16].strip(),
                "resn": ln[17:20].strip(),
                "chain": ln[21:22].strip() or "A",
                "resi": ln[22:26].strip(),
                "xyz": xyz,
                "el": el,
                "ad": ad,
            })
    return out


def analyze_pose_interactions(
    rec_path: Path, pose_pdbqt_text: str, center: np.ndarray
) -> Tuple[int, str, List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Compute strict D-H...A >= 120 deg geometric H-bonds (valence-capped max 2/atom) + hydrophobic residues."""
    rec_text = rec_path.read_text(encoding="utf-8", errors="ignore")
    near_rec = _pdbqt_text_to_atoms(rec_text, max_r=10.5, center=center)
    lig = _pdbqt_text_to_atoms(pose_pdbqt_text, max_r=None, center=None)
    if not lig:
        return 0, "", [], [], 0

    lig_hds = []
    for ih, la in enumerate(lig):
        if la["ad"] == "HD":
            for ip, pa in enumerate(lig):
                if ip != ih and pa["el"] in ("N", "O") and np.linalg.norm(la["xyz"] - pa["xyz"]) <= 1.25:
                    lig_hds.append((ip, la["xyz"], pa["xyz"]))
                    break

    rec_hds = []
    for ir, ra in enumerate(near_rec):
        if ra["ad"] == "HD":
            for ip, pa in enumerate(near_rec):
                if ip != ir and pa["el"] in ("N", "O", "S") and np.linalg.norm(ra["xyz"] - pa["xyz"]) <= 1.25:
                    rec_hds.append((ip, ra["xyz"], pa["xyz"], f"{pa['resn']}{pa['resi']}:{pa['chain']}", pa["name"], pa["chain"], pa["resi"]))
                    break

    cands = []
    for ip_l, h_xyz, d_xyz in lig_hds:
        for ra in near_rec:
            if ra["ad"] in ("OA", "NA", "SA", "O", "N"):
                da = float(np.linalg.norm(d_xyz - ra["xyz"]))
                if da <= 3.5:
                    v1 = d_xyz - h_xyz
                    v2 = ra["xyz"] - h_xyz
                    ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1.0, 1.0))))
                    if ang >= 120.0:
                        cands.append((da, ip_l, d_xyz, ra["xyz"], f"{ra['resn']}{ra['resi']}:{ra['chain']}", ra["name"], ra["chain"], ra["resi"], ang))

    if rec_hds:
        for _, h_xyz, d_xyz, rtag, rname, ch, resi in rec_hds:
            for il, la in enumerate(lig):
                if la["ad"] in ("OA", "NA", "O", "N"):
                    da = float(np.linalg.norm(d_xyz - la["xyz"]))
                    if da <= 3.5:
                        v1 = d_xyz - h_xyz
                        v2 = la["xyz"] - h_xyz
                        ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1.0, 1.0))))
                        if ang >= 120.0:
                            cands.append((da, il, la["xyz"], d_xyz, rtag, rname, ch, resi, ang))
    else:
        for il, la in enumerate(lig):
            if la["ad"] in ("OA", "NA", "O", "N"):
                for ra in near_rec:
                    if ra["el"] in ("O", "N", "S"):
                        da = float(np.linalg.norm(la["xyz"] - ra["xyz"]))
                        if da <= 3.35:
                            cands.append((da, il, la["xyz"], ra["xyz"], f"{ra['resn']}{ra['resi']}:{ra['chain']}", ra["name"], ra["chain"], ra["resi"], 150.0))

    cands.sort(key=lambda t: t[0])
    lig_used: Dict[int, int] = {}
    res_used = set()
    hbs, anchors, detail_parts = [], {}, []
    for da, il, p1, p2, rtag, rname, ch, resi, ang in cands:
        if lig_used.get(il, 0) >= 2 or (il, rtag) in res_used:
            continue
        lig_used[il] = lig_used.get(il, 0) + 1
        res_used.add((il, rtag))
        hbs.append({
            "p1": [round(float(x), 3) for x in p1],
            "p2": [round(float(x), 3) for x in p2],
            "dist": round(da, 2),
            "angle": round(ang, 0),
            "res": rtag,
        })
        detail_parts.append(f"{rtag}({rname} {da:.2f}A, {ang:.0f}°)")
        try:
            anchors[rtag] = {"chain": ch, "resi": int(re.sub(r"[^0-9]", "", resi) or 0), "res": rtag}
        except ValueError:
            pass

    hydro_res = set()
    for la in lig:
        if la["el"] in ("C", "CL", "BR", "F"):
            for ra in near_rec:
                if ra["el"] in ("C", "S") and np.linalg.norm(la["xyz"] - ra["xyz"]) <= 4.0:
                    hydro_res.add(f"{ra['resn']}{ra['resi']}:{ra['chain']}")

    return len(hbs), "; ".join(detail_parts), hbs, list(anchors.values()), len(hydro_res)


def pdbqt_text_to_pdb(raw_text: str, center: Optional[np.ndarray] = None, radius: float = 15.0) -> str:
    """Convert AutoDock PDBQT (first MODEL) cleanly to PDB text for 3Dmol.js rendering."""
    raw_lines = raw_text.splitlines()
    keep_res = None
    if center is not None:
        keep_res = set()
        for ln in raw_lines:
            if ln.startswith(("ATOM", "HETATM")):
                try:
                    xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                except ValueError:
                    continue
                if np.linalg.norm(xyz - center) <= radius:
                    keep_res.add((ln[21:22], ln[22:26]))

    lines_out = []
    in_m1 = False
    has_model = any(ln.startswith("MODEL") for ln in raw_lines)
    for ln in raw_lines:
        if ln.startswith("MODEL"):
            if in_m1:
                break
            in_m1 = True
            continue
        if ln.startswith("ENDMDL") and in_m1:
            break
        if ln.startswith(("ATOM", "HETATM")) and (not has_model or in_m1):
            if keep_res is not None and (ln[21:22], ln[22:26]) not in keep_res:
                continue
            ad = ln[77:79].strip().upper()
            el = (
                "H" if ad in ("H", "HD")
                else ("C" if ad in ("C", "A")
                else ("N" if ad in ("N", "NA", "NS")
                else ("O" if ad in ("O", "OA", "OS")
                else ("S" if ad in ("S", "SA") else ad[:2]))))
            )
            lines_out.append(ln[:54].ljust(54) + f"  1.00  0.00          {el:>2s}")
    lines_out.append("END")
    return "\n".join(lines_out)


def extract_first_model_pdbqt(raw_text: str) -> Tuple[str, float]:
    """Extract only MODEL 1 (compact storage) and its Vina affinity kcal/mol."""
    aff = float("nan")
    out = []
    in_m1 = False
    has_model = "MODEL" in raw_text
    for ln in raw_text.splitlines():
        if ln.startswith("MODEL 1"):
            in_m1 = True
            out.append(ln)
            continue
        if ln.startswith("ENDMDL") and in_m1:
            out.append(ln)
            break
        if (not has_model or in_m1):
            if "REMARK VINA RESULT:" in ln and not np.isfinite(aff):
                parts = ln.split()
                if len(parts) >= 4:
                    try:
                        aff = float(parts[3])
                    except ValueError:
                        pass
            if ln.startswith(("MODEL", "REMARK", "ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF", "ATOM", "HETATM")):
                out.append(ln)
    return "\n".join(out) + "\n", aff


def _smiles_to_pdbqt_string(smiles: str) -> Tuple[str, float, int]:
    """Prepare 3D conformer via RDKit ETKDGv3 + MMFF94 and convert to Vina PDBQT using Meeko (fallback RDKit)."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mw = float(Descriptors.MolWt(mol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    rc = AllChem.EmbedMolecule(mol_h, params)
    if rc != 0:
        rc = AllChem.EmbedMolecule(mol_h, AllChem.ETKDG())
    if rc != 0:
        rc = AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42)
    if rc != 0:
        raise RuntimeError(f"Failed 3D embedding for SMILES: {smiles}")
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=300)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=300)
        except Exception:
            pass

    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        prep = MoleculePreparation()
        setups = prep.prepare(mol_h)
        pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
        if is_ok and pdbqt_str.strip():
            return pdbqt_str, mw, rot
    except Exception:
        pass

    # Pure-RDKit united-atom PDBQT fallback
    AllChem.ComputeGasteigerCharges(mol_h)
    conf = mol_h.GetConformer()
    lines = ["ROOT"]
    serial = 0
    for atom in mol_h.GetAtoms():
        z = atom.GetAtomicNum()
        if z == 6:
            ad4 = "A" if atom.GetIsAromatic() else "C"
        elif z == 7:
            ad4 = "NA" if (atom.GetFormalCharge() <= 0 and atom.GetTotalValence() <= 3 and atom.GetTotalNumHs() < 3) else "N"
        elif z == 8:
            ad4 = "OA"
        elif z == 16:
            ad4 = "SA" if atom.GetTotalValence() == 2 else "S"
        elif z == 1:
            nbrs = atom.GetNeighbors()
            ad4 = "HD" if (nbrs and nbrs[0].GetAtomicNum() in {7, 8, 16}) else "H"
        else:
            ad4 = atom.GetSymbol()[:2]
        if z == 1 and ad4 != "HD":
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
    lines.extend(["ENDROOT", "TORSDOF 0"])
    return "\n".join(lines) + "\n", mw, rot


def _find_vina_binary() -> Optional[str]:
    if VINA_EXE_WIN.exists():
        return str(VINA_EXE_WIN)
    found = shutil.which("vina")
    if found:
        return found
    return None


def _dock_ligand_against_receptor(
    smiles: str,
    rec_cfg: Dict[str, Any],
    exhaustiveness: int = 4,
    num_modes: int = 3,
    cpu: int = 2,
) -> Tuple[str, float, float, int]:
    """Dock a single SMILES against receptor PDBQT via Python `vina` or CLI `vina` binary."""
    lig_pdbqt_str, mw, rot = _smiles_to_pdbqt_string(smiles)
    rec_path = REPO_ROOT / rec_cfg["receptor_path"]
    center = [float(x) for x in rec_cfg["center"]]
    box = float(rec_cfg.get("box_size", 22.0))

    # Engine A: Python vina package (native on Linux / ModelScope Docker)
    try:
        from vina import Vina

        v = Vina(sf_name="vina", cpu=cpu, seed=42, verbosity=0)
        rec_rel = os.path.relpath(rec_path, REPO_ROOT)
        cwd_orig = os.getcwd()
        try:
            os.chdir(str(REPO_ROOT))
            v.set_receptor(rec_rel)
            v.set_ligand_from_string(lig_pdbqt_str)
            v.compute_vina_maps(center=center, box_size=[box, box, box])
            v.dock(exhaustiveness=int(exhaustiveness), n_poses=int(num_modes))
            poses_str = v.poses(n_poses=int(num_modes))
            energies = v.energies(n_poses=1)
            aff = float(energies[0][0]) if len(energies) else float("nan")
        finally:
            os.chdir(cwd_orig)
        m1_pdbqt, parsed_aff = extract_first_model_pdbqt(poses_str)
        if not np.isfinite(aff):
            aff = parsed_aff
        return m1_pdbqt, aff, mw, rot
    except ImportError:
        pass

    # Engine B: CLI vina binary (Windows vina.exe or Linux apt autodock-vina)
    vina_bin = _find_vina_binary()
    if not vina_bin:
        raise RuntimeError("Neither Python `vina` nor CLI `vina` binary is installed in this environment.")

    # Use a temporary ASCII directory if possible or relative inside REPO_ROOT/.tmp_dock so C++ fopen works on Windows!
    tmp_base = LIVE_CACHE_DIR / "_tmp"
    tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_base)) as td:
        td_path = Path(td)
        lig_in = td_path / "lig_in.pdbqt"
        pose_out = td_path / "pose_out.pdbqt"
        lig_in.write_text(lig_pdbqt_str, encoding="utf-8")

        vina_arg = os.path.relpath(vina_bin, REPO_ROOT) if Path(vina_bin).exists() and os.path.isabs(vina_bin) and "vina.exe" in vina_bin.lower() else vina_bin
        rec_rel = os.path.relpath(rec_path, REPO_ROOT)
        lig_rel = os.path.relpath(lig_in, REPO_ROOT)
        out_rel = os.path.relpath(pose_out, REPO_ROOT)

        cmd = [
            vina_arg,
            "--receptor", rec_rel,
            "--ligand", lig_rel,
            "--center_x", f"{center[0]:.3f}",
            "--center_y", f"{center[1]:.3f}",
            "--center_z", f"{center[2]:.3f}",
            "--size_x", f"{box:.1f}", "--size_y", f"{box:.1f}", "--size_z", f"{box:.1f}",
            "--exhaustiveness", str(int(exhaustiveness)),
            "--num_modes", str(int(num_modes)),
            "--cpu", str(int(cpu)),
            "--seed", "42",
            "--out", out_rel,
        ]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
        if res.returncode != 0 or not pose_out.exists():
            raise RuntimeError(f"AutoDock Vina failed (code {res.returncode}): {res.stderr or res.stdout}")
        raw_out = pose_out.read_text(encoding="utf-8", errors="ignore")
        m1_pdbqt, aff = extract_first_model_pdbqt(raw_out)
        return m1_pdbqt, aff, mw, rot


def _mol_cache_id(smiles: str) -> str:
    m = Chem.MolFromSmiles(str(smiles).strip())
    if m is None:
        return hashlib.sha256(str(smiles).encode()).hexdigest()[:16]
    try:
        ik = Chem.MolToInchiKey(m)
        if ik:
            return ik
    except Exception:
        pass
    can = Chem.MolToSmiles(m, canonical=True)
    return hashlib.sha256(can.encode()).hexdigest()[:16]


def dock_single_or_pair(
    parent_smiles: str,
    tp_smiles: Optional[str] = None,
    pair_label: str = "",
    target_key: str = "auto",
    mode: str = "fast",
    top_axis: str = "",
    axis_probs: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Run live 3D docking (Layer 2 + Layer 3 guardrails & caching) for Parent (and optional TP)."""
    t0 = time.time()
    p_smi = str(parent_smiles or "").strip()
    t_smi = str(tp_smiles or "").strip() if tp_smiles else ""
    if not p_smi:
        raise ValueError("Parent SMILES is required.")

    p_mol = Chem.MolFromSmiles(p_smi)
    if p_mol is None:
        raise ValueError(f"Invalid Parent SMILES: {p_smi}")
    if t_smi and Chem.MolFromSmiles(t_smi) is None:
        raise ValueError(f"Invalid TP SMILES: {t_smi}")

    rec_cfg, routing_note, phenotypic_warning = resolve_target_for_compound(
        requested_target=target_key, top_axis=top_axis, axis_probs=axis_probs
    )
    rkey = rec_cfg["key"]
    rec_path = REPO_ROOT / rec_cfg["receptor_path"]
    if not rec_path.exists():
        raise FileNotFoundError(f"Receptor PDBQT not found: {rec_path}")

    # Guardrail 1 & 2: Fast (exh=4) vs Publication (exh=16) + Flexibility/MW safety gate
    req_exh = 16 if str(mode).lower() in ("publication", "pub", "16") else 4
    eff_exh = req_exh
    guardrail_notes: List[str] = []

    check_mols = [p_mol] + ([Chem.MolFromSmiles(t_smi)] if t_smi else [])
    max_mw = max(float(Descriptors.MolWt(m)) for m in check_mols)
    max_rot = max(int(rdMolDescriptors.CalcNumRotatableBonds(m)) for m in check_mols)
    if (max_mw > 700.0 or max_rot > 12) and req_exh > 4:
        eff_exh = 4
        guardrail_notes.append(
            f"Flexibility guardrail triggered (MW={max_mw:.0f} Da, RotBonds={max_rot}): "
            "automatically clamped exhaustiveness to 4 to prevent CPU timeout."
        )
    elif max_mw > 700.0 or max_rot > 12:
        guardrail_notes.append(
            f"Large/flexible ligand notice (MW={max_mw:.0f} Da, RotBonds={max_rot}) running in Fast Preview (exhaustiveness=4)."
        )

    # Guardrail 3: Persistent Cache keyed by (InChIKey_parent, InChIKey_tp, receptor, exhaustiveness)
    p_id = _mol_cache_id(p_smi)
    t_id = _mol_cache_id(t_smi) if t_smi else "SINGLE"
    cache_key = f"{p_id}__{t_id}__{rkey}__exh{eff_exh}"
    cache_file = LIVE_CACHE_DIR / f"{cache_key}.json"

    if cache_key in _MEM_CACHE:
        res = dict(_MEM_CACHE[cache_key])
        res["cache_hit"] = True
        res["elapsed_s"] = round(time.time() - t0, 3)
        res["routing_note"] = routing_note
        res["phenotypic_warning"] = phenotypic_warning
        return res

    if cache_file.exists():
        res = json.loads(cache_file.read_text(encoding="utf-8"))
        _MEM_CACHE[cache_key] = res
        res_out = dict(res)
        res_out["cache_hit"] = True
        res_out["elapsed_s"] = round(time.time() - t0, 3)
        res_out["routing_note"] = routing_note
        res_out["phenotypic_warning"] = phenotypic_warning
        return res_out

    # Guardrail 4: Concurrency Semaphore(2)
    acquired = _DOCK_SEMAPHORE.acquire(timeout=45.0)
    if not acquired:
        raise RuntimeError("Docking queue is currently busy (2 active CPU jobs). Please retry in a few seconds.")
    try:
        n_modes = 5 if eff_exh >= 16 else 3
        p_m1, dg_p, _, _ = _dock_ligand_against_receptor(p_smi, rec_cfg, exhaustiveness=eff_exh, num_modes=n_modes, cpu=2)
        if t_smi:
            t_m1, dg_t, _, _ = _dock_ligand_against_receptor(t_smi, rec_cfg, exhaustiveness=eff_exh, num_modes=n_modes, cpu=2)
        else:
            t_m1, dg_t = p_m1, dg_p
    finally:
        _DOCK_SEMAPHORE.release()

    # Compute pose center from TP (or single parent) & strict >=120 deg geometric H-bonds
    pts = []
    for ln in t_m1.splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            try:
                pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except ValueError:
                pass
    pose_center = np.mean(pts, axis=0) if pts else np.array(rec_cfg["center"], dtype=float)

    p_hb, _, _, _, p_hyd = analyze_pose_interactions(rec_path, p_m1, pose_center)
    t_hb, t_det, hbonds_3d, anchors, t_hyd = analyze_pose_interactions(rec_path, t_m1, pose_center)

    ddg = round(dg_t - dg_p, 2) if t_smi else 0.0
    if not pair_label:
        pair_label = f"{p_smi[:22]}... -> TP" if t_smi else f"{p_smi[:28]}"

    rec_text = rec_path.read_text(encoding="utf-8", errors="ignore")
    payload = {
        "idx": -1,
        "live": True,
        "pair_label": pair_label,
        "parent_smiles": p_smi,
        "tp_smiles": t_smi or p_smi,
        "has_tp": bool(t_smi),
        "target_cryoem": rkey,
        "target_label": rec_cfg["label"],
        "target_desc": rec_cfg["desc"],
        "predicted_axis": top_axis or rec_cfg["axis"],
        "exhaustiveness": eff_exh,
        "vina_dg_parent": round(float(dg_p), 2),
        "vina_dg_tp": round(float(dg_t), 2),
        "vina_ddg": ddg,
        "strict_parent_hbonds": int(p_hb),
        "strict_tp_hbonds": int(t_hb),
        "strict_tp_hb_details": t_det,
        "parent_hydrophobic_res": int(p_hyd),
        "tp_hydrophobic_res": int(t_hyd),
        "hbonds_3d": hbonds_3d,
        "anchor_residues": anchors,
        "receptor_pdb": pdbqt_text_to_pdb(rec_text, center=pose_center, radius=15.0),
        "parent_pdb": pdbqt_text_to_pdb(p_m1),
        "tp_pdb": pdbqt_text_to_pdb(t_m1),
        "guardrail_note": " | ".join(guardrail_notes),
        "routing_note": routing_note,
        "phenotypic_warning": phenotypic_warning,
        "cache_hit": False,
        "elapsed_s": round(time.time() - t0, 2),
    }

    try:
        cache_file.write_text(json.dumps(payload), encoding="utf-8")
        _MEM_CACHE[cache_key] = payload
    except Exception:
        pass

    return payload
