"""CardioExposome Interactive Nature Companion WebApp (Flask Backend).

Real-time scientific platform powered directly by our trained models and audited outputs:
1. Live 5-Ensemble Dual-Stream D-MPNN v2 Inference (14 Cardiovascular Axes + Two-Stage Hurdle pAC50)
   + RDKit 2D Atom-Occlusion Saliency SVG
   + Live Split-Route IVIVE & QSAR-ADME-Aware 2,000-Draw Monte Carlo BER Calculator
   + Live 20-SMARTS In Silico Bioactivation Simulator (Environmental & Hepatic CYP450 TPs)
2. Searchable 84,511-Edge Dark-Matter Explorer (13,064 Bioactivated Edges + Tier-1 & Tier-2 HRMS Watchlist)
3. Interactive 3D Human Cryo-EM Pocket Viewer API (Real .pdbqt AhR/hERG/Cav1.2/Nav1.5 + Strict H-Bonds)
4. NHANES 2001-2018 Epidemiology & Objective Serum Cotinine Dashboard API
5. SOTA Benchmark, OOD Label-Siloing Audit, Zebrafish Zero-Shot Audit, & 20 SMARTS Rules API
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from flask import Flask, Response, jsonify, render_template, request
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage2_tp_darkmatter.generate_tps import CURATED_REACTION_RULES
from src.stage3_modeling.featurizers import compute_global_physchem
from src.stage3_modeling.live_docking import (
    RECEPTOR_CATALOG,
    dock_single_or_pair,
    pdbqt_text_to_pdb,
)
from src.stage3_modeling.train_dual_stream_gnn import (
    CardiotoxGraphDataset,
    DualStreamCardiotoxNet,
    collate_mol_graphs,
)

app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))


@app.after_request
def _disable_cache(resp):
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    return resp

PROTON_MASS = 1.007276466812

AXIS_META = {
    "herg": ("hERG K+ Channel", "L1: Electrophysiology", False),
    "nav15": ("Nav1.5 Na+ Channel", "L1: Electrophysiology", False),
    "cav12": ("Cav1.2 Ca2+ Channel", "L1: Electrophysiology", False),
    "ca_signaling": ("Ca2+ Signaling", "L1: Electrophysiology", False),
    "hipsc_cm_functional": ("Human hiPSC-CM Function", "L2: Cardiomyocyte & Stress", False),
    "mito_mmp": ("Mitochondrial MMP (Proxy)", "L2: Cardiomyocyte & Stress", True),
    "oxidative_stress": ("Oxidative Stress (ARE)", "L2: Cardiomyocyte & Stress", False),
    "er_stress_apoptosis": ("ER Stress / Apoptosis", "L2: Cardiomyocyte & Stress", False),
    "vascular_endothelial": ("Vascular Adhesion (BioMAP)", "L3: Vascular/Thromb/Endo", False),
    "thrombosis_coagulation": ("Thrombosis / Coagulation", "L3: Vascular/Thromb/Endo", True),
    "vegfr_angiogenesis": ("VEGFR2 / Angiogenesis", "L3: Vascular/Thromb/Endo", False),
    "htr2b_valvulopathy": ("5-HT2B Valvulopathy Agonist", "L3: Vascular/Thromb/Endo", False),
    "inflammation_fibrosis": ("Inflam. / Fibrosis", "L3: Vascular/Thromb/Endo", True),
    "ahr": ("AhR Activation", "L3: Vascular/Thromb/Endo", False),
    "pparg_agonist": ("PPARγ Agonist (HF Risk)", "L3: Vascular/Thromb/Endo", False),
    "thyroid_endocrine_cardiac": ("Thyroid-Cardiac Axis", "L3: Vascular/Thromb/Endo", False),
    "sympathomimetic_agonist": ("Sympathomimetic Agonist", "L3: Vascular/Thromb/Endo", False),
    "zebrafish_cardio": ("Zebrafish Edema", "L4: In Vivo / Clinical", False),
    "dictrank": ("Human Clinical DICTrank", "L4: In Vivo / Clinical", False),
}

PRESET_MOLECULES = [
    {"name": "Internal Rediscovery: 4-Methoxyphenol", "badge": "env", "smiles": "COc1ccc(O)cc1", "exposure": 0.45, "origin": "environmental", "primary": True},
    {"name": "Industrial Priority: N-Methylaniline", "badge": "consumer", "smiles": "CNc1ccccc1", "exposure": 0.28, "origin": "human_hepatic", "primary": True},
    {"name": "PAH→NHANES Bridge: 2-Methylnaphthalene", "badge": "nhanes", "smiles": "Cc1ccc2ccccc2c1", "exposure": 0.12, "origin": "human_hepatic", "primary": True},
    {"name": "Negative Ctrl: Metoprolol", "badge": "ctrl", "smiles": "COCCc1ccc(OCC(O)CNC(C)C)cc1", "exposure": 0.001, "origin": "environmental", "primary": True},
    {"name": "Env. Discovery: 2-tert-Octylphenol", "badge": "env", "smiles": "CC(C)(C)CC(C)(C)c1ccc(O)cc1", "exposure": 0.385, "origin": "human_hepatic", "primary": False},
    {"name": "Consumer Antimicrobial: PCMX", "badge": "consumer", "smiles": "Cc1cc(O)cc(C)c1Cl", "exposure": 5.5, "origin": "environmental", "primary": False},
    {"name": "Pharma Benchmark: MDMA → MDA", "badge": "pharma", "smiles": "CNCC(C)Cc1ccc2c(c1)OCO2", "exposure": 0.0005, "origin": "human_hepatic", "primary": False},
    {"name": "Clinical Catecholamine: Bamethan", "badge": "pharma", "smiles": "CCCCNCC(O)c1ccc(O)cc1", "exposure": 0.005, "origin": "human_hepatic", "primary": False},
]

# Lazy singletons
_MODELS: Optional[List[DualStreamCardiotoxNet]] = None
_SCALER_MEAN: Optional[np.ndarray] = None
_SCALER_SCALE: Optional[np.ndarray] = None
_REG_COLS: List[str] = []
_CLS_COLS: List[str] = []
_AMP_DF: Optional[pd.DataFrame] = None
_T2_WATCH_DF: Optional[pd.DataFrame] = None
_DOCK_DF: Optional[pd.DataFrame] = None
_COMPILED_RULES: Optional[List[Tuple[Any, Any]]] = None
_AD_INDEX: Optional[Dict[str, Any]] = None
_REG_BENCH: Optional[Dict[str, Dict[str, Any]]] = None
_ZF_DF: Optional[pd.DataFrame] = None


def _load_ensemble() -> None:
    global _MODELS, _SCALER_MEAN, _SCALER_SCALE, _REG_COLS, _CLS_COLS
    if _MODELS is not None:
        return
    # Compatibility shim for checkpoints saved under NumPy 2.x loaded on NumPy 1.x
    if "numpy._core" not in sys.modules:
        sys.modules["numpy._core"] = np.core
        sys.modules["numpy._core.multiarray"] = np.core.multiarray
    ckpt_dir = REPO_ROOT / "outputs" / "stage3_v3_19axis"
    ckpt_paths = sorted(ckpt_dir.glob("dual_stream_v3_19axis_split_scaffold_m*.pt"))
    if not ckpt_paths:
        ckpt_dir = REPO_ROOT / "outputs" / "stage3_dual_stream"
        ckpt_paths = sorted(ckpt_dir.glob("dual_stream_split_scaffold_m*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError("No ensemble checkpoints found.")
    models = []
    for i, cp in enumerate(ckpt_paths):
        ck = torch.load(cp, map_location="cpu")
        if i == 0:
            _REG_COLS = list(ck["reg_cols"])
            _CLS_COLS = list(ck["cls_cols"])
            _SCALER_MEAN = np.asarray(ck["scaler_mean"], dtype=np.float32)
            _SCALER_SCALE = np.asarray(ck["scaler_scale"], dtype=np.float32)
        m = DualStreamCardiotoxNet(
            reg_cols=ck["reg_cols"],
            cls_cols=ck["cls_cols"],
            layer_taxonomy=ck["layer_taxonomy"],
            physchem_dim=len(_SCALER_MEAN),
            graph_hidden=ck.get("graph_hidden", 256),
            depth=ck.get("depth", 3),
        )
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models.append(m)
    _MODELS = models


@torch.no_grad()
def predict_smiles_batch(smiles_list: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run real 5-Ensemble Dual-Stream D-MPNN v2 inference & Two-Stage Hurdle pAC50."""
    _load_ensemble()
    assert _MODELS is not None and _SCALER_MEAN is not None and _SCALER_SCALE is not None
    raw_phys = compute_global_physchem(smiles_list)
    x_phys = np.clip((raw_phys - _SCALER_MEAN) / np.where(_SCALER_SCALE == 0, 1.0, _SCALER_SCALE), -10.0, 10.0)
    ds = CardiotoxGraphDataset(smiles_list, x_phys, y_reg=None, y_cls=None)
    batch = collate_mol_graphs([ds[i] for i in range(len(ds))])

    regs, clss = [], []
    for m in _MODELS:
        r_out, c_logits, _ = m(batch)
        regs.append(r_out.float().numpy())
        clss.append(torch.sigmoid(c_logits.float()).numpy())
    reg_mean = np.mean(regs, axis=0)
    reg_std = np.std(regs, axis=0)
    cls_mean = np.mean(clss, axis=0)

    # Exact Two-Stage Hurdle Formula (floor = 3.5 pAC50 = 316 uM):
    # pAC50_hurdle = P(active) * max(mu_reg, 3.5) + (1 - P(active)) * 3.5
    cls_map = {c: i for i, c in enumerate(_CLS_COLS)}
    hurdle = np.zeros_like(reg_mean)
    for j, rc in enumerate(_REG_COLS):
        cc = rc.replace("_pac50", "_class").replace("_pic50", "_class")
        if cc in cls_map:
            p = cls_mean[:, cls_map[cc]]
            hurdle[:, j] = p * np.maximum(reg_mean[:, j], 3.5) + (1.0 - p) * 3.5
        else:
            hurdle[:, j] = np.maximum(reg_mean[:, j], 3.5)
    return hurdle, reg_mean, reg_std, cls_mean


def render_saliency_svg(smiles: str, base_pod: float) -> Tuple[str, List[float]]:
    """Compute crisp RDKit 2D SVG with leave-one-atom-masked saliency highlighting!"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", []
    n_atoms = mol.GetNumAtoms()
    # Compute fast atom-level perturbation saliency via fragment/atom masking (capped at 32 heavy atoms for speed)
    atom_scores = np.zeros(n_atoms, dtype=float)
    if 3 <= n_atoms <= 40:
        cand_smiles = []
        cand_idx = []
        for a_idx in range(n_atoms):
            rw = Chem.RWMol(mol)
            a = rw.GetAtomWithIdx(a_idx)
            # Replace heavy heteroatom or ring substituent with neutral carbon/dummy proxy if valid
            if a.GetAtomicNum() != 6:
                a.SetAtomicNum(6)
                a.SetFormalCharge(0)
            else:
                if a.GetDegree() == 1:
                    rw.RemoveAtom(a_idx)
                else:
                    continue
            try:
                Chem.SanitizeMol(rw)
                s_mut = Chem.MolToSmiles(rw)
                if s_mut and Chem.MolFromSmiles(s_mut) is not None:
                    cand_smiles.append(s_mut)
                    cand_idx.append(a_idx)
            except Exception:
                continue
        if cand_smiles:
            h_mut, _, _, _ = predict_smiles_batch(cand_smiles)
            pod_mut = np.sort(h_mut, axis=1)[:, -2]
            for idx_a, pm in zip(cand_idx, pod_mut):
                atom_scores[idx_a] = max(0.0, float(base_pod - pm))

    # Normalize scores to [0, 1] for red/amber toxicophore highlighting
    mx = float(np.max(atom_scores)) if len(atom_scores) else 0.0
    hl_atoms = []
    hl_cols = {}
    if mx > 0.02:
        for i, sc in enumerate(atom_scores):
            norm = sc / mx
            if norm >= 0.25:
                hl_atoms.append(i)
                # Crimson-to-amber heatmap color
                hl_cols[i] = (0.95, 0.25 + 0.55 * (1.0 - norm), 0.22 + 0.35 * (1.0 - norm), 0.55)
    else:
        # Highlight pharmacophoric heteroatoms / halogens softly
        for a in mol.GetAtoms():
            if a.GetAtomicNum() in (7, 8, 9, 15, 16, 17, 35):
                hl_atoms.append(a.GetIdx())
                hl_cols[a.GetIdx()] = (0.93, 0.48, 0.22, 0.35)

    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(420, 260)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 2.0
    drawer.DrawMolecule(mol, highlightAtoms=hl_atoms, highlightAtomColors=hl_cols)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    return svg, [round(float(x), 4) for x in atom_scores]


def _mol_2d_svg(smiles: str, width: int = 340, height: int = 210) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 1.8
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _load_reg_bench() -> Dict[str, Dict[str, Any]]:
    global _REG_BENCH
    if _REG_BENCH is None:
        p4 = REPO_ROOT / "outputs" / "v4_architecture_overhaul" / "v4_18axis_locked_zero_leakage_regression.csv"
        p3 = REPO_ROOT / "outputs" / "stage3_v3_19axis" / "v3_active_regression_18axis_benchmark.csv"
        out: Dict[str, Dict[str, Any]] = {}
        if p4.exists():
            df = pd.read_csv(p4)
            for _, r in df.iterrows():
                r2 = float(r["locked_R2"])
                rmse = float(r["locked_RMSE"])
                t_raw = str(r.get("tier_locked", ""))
                if "Tier A" in t_raw:
                    tier = "Tier A Quantitative (R² ≥ 0.25)"
                elif "Tier B" in t_raw:
                    tier = "Tier B Semi-Quant / Switch"
                else:
                    tier = "Tier C Qualitative Proxy"
                out[str(r["axis"])] = {
                    "r2": round(r2, 4),
                    "rmse": round(rmse, 4),
                    "conformal_q90": round(float(1.0349 if r2 >= 0.02 else 1.2961), 4),
                    "conformal_cov90": 0.8683,
                    "tier": tier,
                }
        elif p3.exists():
            df = pd.read_csv(p3)
            for _, r in df.iterrows():
                r2 = float(r["blend_r2"])
                tier = "Tier A Quantitative (R² ≥ 0.25)" if r2 >= 0.25 else ("Tier B Switch" if r2 > 0.0 else "Tier C Proxy")
                out[str(r["axis"])] = {
                    "r2": round(r2, 4),
                    "rmse": round(float(r["blend_rmse"]), 4),
                    "conformal_q90": round(float(r["conformal_q90"]), 4),
                    "conformal_cov90": round(float(r["conformal_emp_cov90"]), 4),
                    "tier": tier,
                }
        _REG_BENCH = out
    return _REG_BENCH


def _load_ad_index() -> Dict[str, Any]:
    global _AD_INDEX
    if _AD_INDEX is not None:
        return _AD_INDEX
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_v3_19axis_splits.csv", low_memory=False)
    tr = df[df["split_scaffold"] == "train"].reset_index(drop=True)
    fps = []
    for smi in tr["canonical_smiles"].astype(str):
        m = Chem.MolFromSmiles(smi)
        fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None)

    valid_idx = [i for i, fp in enumerate(fps) if fp is not None]
    tr = tr.iloc[valid_idx].reset_index(drop=True)
    fps = [fps[i] for i in valid_idx]

    axis_active_idx: Dict[str, np.ndarray] = {}
    for ax in AXIS_META:
        cc = f"{ax}_class"
        if cc in tr.columns:
            axis_active_idx[ax] = np.where(tr[cc].values == 1)[0]

    # Build fast name + InChIKey resolvers across training + full dataset + 84k dark-matter
    name_map: Dict[str, str] = {}
    ik_map: Dict[str, str] = {}
    for src_df, n_col, ik_col, smi_col in [
        (df, "compound_name", "inchikey", "canonical_smiles"),
    ]:
        for _, r in src_df.iterrows():
            smi = str(r.get(smi_col, "")).strip()
            if not smi or smi == "nan":
                continue
            nm = str(r.get(n_col, "")).strip().lower()
            if nm and nm != "nan" and nm not in name_map:
                name_map[nm] = smi
            ik = str(r.get(ik_col, "")).strip().upper()
            if ik and ik != "NAN":
                ik_map.setdefault(ik, smi)
                ik_map.setdefault(ik[:14], smi)

    _AD_INDEX = {
        "train_df": tr,
        "train_fps": fps,
        "axis_active_idx": axis_active_idx,
        "name_map": name_map,
        "ik_map": ik_map,
    }
    return _AD_INDEX


def _resolve_molecule_input(query: str) -> Tuple[Optional[str], Optional[str]]:
    q = query.strip()
    if not q:
        return None, None
    # Common alias shortcuts for flagship benchmarks/controls
    aliases = {
        "2-tert-octylphenol": "CC(C)(C)CC(C)(C)c1ccc(O)cc1",
        "pcmx": "Cc1cc(O)cc(C)c1Cl",
        "4-chloro-3,5-dimethylphenol": "Cc1cc(O)cc(C)c1Cl",
        "mdma": "CNCC(C)Cc1ccc2c(c1)OCO2",
        "mda": "CC(N)Cc1ccc2c(c1)OCO2",
        "metoprolol": "COCCc1ccc(OCC(O)CNC(C)C)cc1",
        "propranolol": "CC(C)NCC(O)COc1cccc2ccccc12",
        "pbde-47": "Brc1cc(Br)c(Oc2ccc(Br)cc2Br)cc1",
        "dhhb": "CCCCCCOC(=O)c1ccccc1C(=O)c1ccc(N(CC)CC)cc1O",
        "cl-dhhb": "CCCCCCOC(=O)c1ccccc1C(=O)c1ccc(N(CC)CC)c(Cl)c1O",
        "2-oh-fluorene": "Oc1ccc2c(c1)Cc1ccccc1-2",
        "p-xylene": "Cc1ccc(C)cc1",
        "4-ethylanisole": "CCc1ccc(OC)cc1",
        "diundecyl phthalate": "CCCCCCCCCCCOC(=O)c1ccccc1C(=O)OCCCCCCCCCCC",
        "fluazinam": "O=[N+]([O-])c1c(Cl)c(C(F)(F)F)cc([N+](=O)[O-])c1Nc1c(Cl)cc(C(F)(F)F)cn1",
    }
    ql = q.lower()
    if ql in aliases:
        return aliases[ql], q

    # 1. Direct SMILES check (avoid false positives if plain alpha word parses weirdly? No, RDKit rejects non-SMILES like 'Metoprolol')
    mol = Chem.MolFromSmiles(q)
    if mol is not None and mol.GetNumAtoms() >= 2:
        return Chem.MolToSmiles(mol, canonical=True), None

    # 2. InChIKey / Name lookup via processed splits & dark-matter DF
    ad = _load_ad_index()
    qu = q.upper()
    if qu in ad["ik_map"]:
        return ad["ik_map"][qu], qu
    if ql in ad["name_map"]:
        return ad["name_map"][ql], q

    # Fuzzy partial name search in 84k table or splits
    amp, _ = _load_darkmatter_dfs()
    hit = amp[amp["parent_name"].astype(str).str.lower() == ql]
    if not len(hit):
        hit = amp[amp["parent_name"].astype(str).str.lower().str.contains(ql, regex=False, na=False)]
    if len(hit):
        r0 = hit.iloc[0]
        return str(r0["parent_smiles"]), str(r0["parent_name"])
    tr = ad["train_df"]
    hit_t = tr[tr["compound_name"].astype(str).str.lower().str.contains(ql, regex=False, na=False)]
    if len(hit_t):
        r0 = hit_t.iloc[0]
        return str(r0["canonical_smiles"]), str(r0["compound_name"])
    return None, None


def _compute_ad_and_nn(canon_smiles: str) -> Dict[str, Any]:
    ad = _load_ad_index()
    mol = Chem.MolFromSmiles(canon_smiles)
    if mol is None:
        return {"axis_tanimoto": {}, "nearest_neighbor": None}
    qfp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    sims = np.asarray(DataStructs.BulkTanimotoSimilarity(qfp, ad["train_fps"]), dtype=float)

    axis_tan: Dict[str, float] = {}
    for ax, idxs in ad["axis_active_idx"].items():
        axis_tan[ax] = round(float(np.max(sims[idxs])) if len(idxs) else 0.0, 4)

    best_i = int(np.argmax(sims))
    best_sim = float(sims[best_i])
    nn_row = ad["train_df"].iloc[best_i]
    nn_axes = [AXIS_META[ax][0] for ax in AXIS_META if f"{ax}_class" in nn_row and nn_row[f"{ax}_class"] == 1]
    return {
        "axis_tanimoto": axis_tan,
        "overall_max_tanimoto": round(best_sim, 4),
        "nearest_neighbor": {
            "name": str(nn_row.get("compound_name", "Train Compound") or nn_row.get("inchikey14", "")),
            "smiles": str(nn_row["canonical_smiles"]),
            "domain": str(nn_row.get("domain", "unknown")),
            "similarity": round(best_sim, 4),
            "active_axes": nn_axes[:6],
            "svg": _mol_2d_svg(str(nn_row["canonical_smiles"]), width=320, height=190),
        },
    }


def estimate_live_ivive_ber(
    mol: Chem.Mol,
    pod_pac50: float,
    axis_rmse: float,
    exposure_mgkgday: float,
    tp_origin: str,
    yield_pct: float = 10.0,
    fm_pct: float = 25.0,
    armitage_on: bool = True,
    n_mc: int = 2000,
    return_mc_hist: bool = False,
) -> Dict[str, Any]:
    """Compute live Split-Route IVIVE & QSAR-ADME-Aware Monte Carlo BER!"""
    mw = float(Descriptors.MolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))

    # QSPR ADME estimates (consistent with OPERA/httk scaling)
    fup = float(np.clip(1.0 / (1.0 + 10.0 ** (0.68 * logp - 1.35)), 0.0005, 0.98))
    clint_ul_min_10e6 = float(np.clip(10.0 ** (0.28 * logp + 0.55 - 0.004 * tpsa), 0.5, 350.0))

    # Armitage-like free fraction correction in 10% FBS in vitro assay
    f_free_true = float(np.clip(1.0 / (1.0 + 0.0028 * (10.0 ** np.clip(logp, -1.0, 7.0))), 0.015, 0.99))
    f_free_invitro = f_free_true if armitage_on else 1.0
    pod_nom_uM = 10.0 ** (6.0 - pod_pac50)
    pod_free_uM = pod_nom_uM * f_free_invitro

    cl_int_invivo = clint_ul_min_10e6 * 0.095  # L/h/kg
    q_h = 1.15
    gfr = 0.105
    cl_hep = (q_h * fup * cl_int_invivo) / (q_h + fup * cl_int_invivo)
    cl_tot_L_h_kg = cl_hep + fup * gfr

    css_tot_uM_per_mgkgday = (1000.0 / (mw * 24.0)) / max(cl_tot_L_h_kg, 1e-4)
    css_free_uM_per_mgkgday = css_tot_uM_per_mgkgday * fup

    if tp_origin == "human_hepatic":
        fm = float(np.clip(fm_pct / 100.0, 0.01, 0.95))
        aed_mgkgday = pod_free_uM / max(fm * css_free_uM_per_mgkgday, 1e-9)
        css_tp_free_est = exposure_mgkgday * fm * css_free_uM_per_mgkgday
        ber_pt = pod_free_uM / max(css_tp_free_est, 1e-12)
        route_label = f"Track B: Hepatic CYP450 Mass-Balance (fm = {fm*100:.0f}%, no oral first-pass double-counting)"
    else:
        y_frac = float(np.clip(yield_pct / 100.0, 0.005, 1.0))
        aed_mgkgday = pod_free_uM / max(css_free_uM_per_mgkgday, 1e-9)
        eff_exp = exposure_mgkgday * (y_frac / 0.10)  # relative to 10% nominal yield if caller passed TP exposure
        if return_mc_hist:
            eff_exp = exposure_mgkgday * y_frac  # in Sandbox, user passes parent SEEM3 exposure & yield % directly!
        ber_pt = aed_mgkgday / max(eff_exp, 1e-12)
        route_label = f"Track A: Environmental Oral httk-Equivalent AED (Yield = {y_frac*100:.0f}%, Armitage {'ON' if armitage_on else 'OFF'})"

    rng = np.random.default_rng(42)
    pot_mult = np.power(10.0, -np.clip(rng.normal(0.0, axis_rmse, n_mc), -3.0, 3.0))
    adme_mult = np.power(10.0, rng.normal(0.0, 0.55, n_mc))
    exp_mult = np.power(10.0, rng.normal(0.0, 0.35, n_mc))
    ber_mc = ber_pt * pot_mult * adme_mult * exp_mult

    out: Dict[str, Any] = {
        "route_label": route_label,
        "mw": round(mw, 2),
        "logp": round(logp, 2),
        "tpsa": round(tpsa, 1),
        "hbd": hbd,
        "exact_mass": round(float(Descriptors.ExactMolWt(mol)), 5),
        "mz_mh_pos": round(float(Descriptors.ExactMolWt(mol)) + PROTON_MASS, 5),
        "mz_mh_neg": round(float(Descriptors.ExactMolWt(mol)) - PROTON_MASS, 5),
        "est_fup": round(fup, 4),
        "est_clint_ul_min": round(clint_ul_min_10e6, 2),
        "armitage_f_free": round(f_free_invitro, 4),
        "armitage_true_f_free": round(f_free_true, 4),
        "armitage_loss_pct": round((1.0 - f_free_true) * 100.0, 1),
        "pod_nominal_uM": round(pod_nom_uM, 3),
        "pod_free_uM": round(pod_free_uM, 4),
        "aed_mgkgday": float(f"{aed_mgkgday:.4g}"),
        "ber_u95_pt": float(f"{ber_pt:.4g}"),
        "mc_ber_p05": float(f"{float(np.percentile(ber_mc, 5)):.4g}"),
        "mc_ber_median": float(f"{float(np.percentile(ber_mc, 50)):.4g}"),
        "mc_ber_p95": float(f"{float(np.percentile(ber_mc, 95)):.4g}"),
        "mc_prob_ber_lt_100": round(float(np.mean(ber_mc < 100.0)), 4),
    }
    if return_mc_hist:
        log_b = np.log10(np.clip(ber_mc, 1e-4, 1e6))
        counts, edges = np.histogram(log_b, bins=np.linspace(-3.5, 5.5, 46), density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        out["mc_hist_x"] = [round(float(x), 3) for x in centers]
        out["mc_hist_y"] = [round(float(y), 4) for y in counts]
    return out


def simulate_1step_tps(smiles: str) -> List[Dict[str, Any]]:
    """Run our 20 Curated SMARTS Rules live on an input molecule and score generated TPs!"""
    global _COMPILED_RULES
    if _COMPILED_RULES is None:
        _COMPILED_RULES = []
        for rule in CURATED_REACTION_RULES:
            try:
                rxn = AllChem.ReactionFromSmarts(rule.smarts)
                _COMPILED_RULES.append((rule, rxn))
            except Exception:
                continue
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    seen = {Chem.MolToSmiles(mol, canonical=True)}
    gen = []
    for rule, rxn in _COMPILED_RULES:
        try:
            prods = rxn.RunReactants((mol,))
        except Exception:
            continue
        for pset in prods[:4]:
            pmol = pset[0]
            try:
                Chem.SanitizeMol(pmol)
                psmi = Chem.MolToSmiles(pmol, canonical=True)
                if psmi not in seen and 5 <= pmol.GetNumHeavyAtoms() <= 75:
                    seen.add(psmi)
                    gen.append({
                        "tp_smiles": psmi,
                        "rule_id": rule.rule_id,
                        "reaction_class": rule.reaction_class,
                        "tp_origin": rule.tp_origin,
                        "mz_mh_pos": round(float(Descriptors.ExactMolWt(pmol)) + PROTON_MASS, 4),
                    })
            except Exception:
                continue
        if len(gen) >= 12:
            break
    return gen


def _load_darkmatter_dfs() -> Tuple[pd.DataFrame, pd.DataFrame]:
    global _AMP_DF, _T2_WATCH_DF
    if _AMP_DF is None:
        v4_p = REPO_ROOT / "outputs" / "stage4_v4_19axis_84k" / "v4_full84k_all_amplified_edges_clean.csv"
        v3_p = REPO_ROOT / "outputs" / "stage4_v3_19axis_84k" / "v3_full84k_all_amplified_edges.csv"
        df = pd.read_csv(v4_p if v4_p.exists() else (v3_p if v3_p.exists() else (REPO_ROOT / "outputs" / "stage4_mega_full84k_v2" / "full84k_all_amplified_edges.csv")), low_memory=False)
        if "in_tanimoto_ad" not in df.columns and "in_tanimoto_ad_030" in df.columns:
            df["in_tanimoto_ad"] = df["in_tanimoto_ad_030"]
        # Compute monoisotopic exact mass & HRMS adducts ([M+H]+ / [M-H]-) cleanly
        exact_m = []
        for s in df["tp_smiles"].astype(str):
            m = Chem.MolFromSmiles(s)
            exact_m.append(round(float(Descriptors.ExactMolWt(m)), 5) if m is not None else np.nan)
        df["tp_exact_mass"] = exact_m
        df["mz_mh_pos"] = np.round(df["tp_exact_mass"] + PROTON_MASS, 5)
        df["mz_mh_neg"] = np.round(df["tp_exact_mass"] - PROTON_MASS, 5)
        # Join v4.0 volatility-corrected BER audit metrics where computed
        ber_v4 = REPO_ROOT / "outputs" / "stage4_v4_19axis_84k" / "v4_ivive_volatility_corrected_ber_all_ad030_tierAB.csv"
        ber_v3 = REPO_ROOT / "outputs" / "v3_rebuttal_audit" / "v3_split_route_ivive_high_r2_audit.csv"
        if ber_v4.exists():
            bdf = pd.read_csv(ber_v4).drop_duplicates(["parent_name", "reaction_class", "top_amplified_axis"])
            bmap = {(str(r["parent_name"]), str(r["reaction_class"])): (float(r["ber_tp_vol"]), float(r["risk_amp_fold_vol"])) for _, r in bdf.iterrows()}
            df["ber_tp_u95"] = [bmap.get((str(r["parent_name"]), str(r["reaction_class"])), (np.nan, np.nan))[0] for _, r in df.iterrows()]
            df["net_risk_fold"] = [bmap.get((str(r["parent_name"]), str(r["reaction_class"])), (np.nan, np.nan))[1] for _, r in df.iterrows()]
        elif ber_v3.exists():
            bdf = pd.read_csv(ber_v3).drop_duplicates(["parent_name", "reaction_class", "top_axis"])
            bmap = {(str(r["parent_name"]), str(r["reaction_class"])): (float(r["ber_tp_u95"]), float(r["net_risk_fold"])) for _, r in bdf.iterrows()}
            df["ber_tp_u95"] = [bmap.get((str(r["parent_name"]), str(r["reaction_class"])), (np.nan, np.nan))[0] for _, r in df.iterrows()]
            df["net_risk_fold"] = [bmap.get((str(r["parent_name"]), str(r["reaction_class"])), (np.nan, np.nan))[1] for _, r in df.iterrows()]
        else:
            df["ber_tp_u95"] = np.nan
            df["net_risk_fold"] = np.nan
        _AMP_DF = df
    if _T2_WATCH_DF is None:
        v4_w = REPO_ROOT / "outputs" / "stage4_v4_19axis_84k" / "v4_full84k_level5_unmonitored_top100.csv"
        v3_w = REPO_ROOT / "outputs" / "stage4_v3_19axis_84k" / "v3_full84k_tier2_unmonitored_top100.csv"
        _T2_WATCH_DF = pd.read_csv(v4_w if v4_w.exists() else (v3_w if v3_w.exists() else (REPO_ROOT / "outputs" / "stage4_mega_full84k_v2" / "tier2_early_warning_ber_watchlist.csv")), low_memory=False)
    return _AMP_DF, _T2_WATCH_DF


def _load_dock_df() -> pd.DataFrame:
    global _DOCK_DF
    if _DOCK_DF is None:
        rows = []
        v31_p = REPO_ROOT / "outputs" / "stage3_structural_docking_v31" / "v31_cryoem_geometric_hbond_docking.csv"
        if v31_p.exists():
            v31_df = pd.read_csv(v31_p)
            for i, r in v31_df.iloc[:4].iterrows():
                tgt = str(r["target_cryoem"])
                pdb_id = tgt.split("_")[-1]
                rows.append({
                    "source_kind": "curated_v31",
                    "tier": "Flagship v3.1",
                    "exhaustiveness": 16,
                    "source_dir": "stage3_structural_docking_v31",
                    "rec_file": f"receptor_{pdb_id}.pdbqt",
                    "par_file": f"pose_{i:02d}_{tgt}_parent.pdbqt",
                    "tp_file": f"pose_{i:02d}_{tgt}_tp.pdbqt",
                    "pair_label": str(r["pair_label"]),
                    "target_cryoem": tgt,
                    "reaction_class": "v3.1_target_aligned",
                    "predicted_axis": str(r["axis"]),
                    "vina_dg_parent_kcal": float(r["vina_dg_parent"]),
                    "vina_dg_tp_kcal": float(r["vina_dg_tp"]),
                    "vina_ddg_tp_minus_parent": float(r["vina_ddg"]),
                    "strict_parent_hbonds": int(r["geom_parent_hb"]),
                    "strict_tp_hbonds": int(r["geom_tp_hb"]),
                    "strict_tp_hb_details": str(r.get("geom_tp_hb_details", "") if pd.notna(r.get("geom_tp_hb_details", "")) else ""),
                    "parent_hydrophobic_res": int(r["parent_hydrophobic_res"]),
                    "tp_hydrophobic_res": int(r["tp_hydrophobic_res"]),
                    "tp_hydrophobic_pocket": "D-H...A >= 120 deg geometric filter",
                })
        strict_p = REPO_ROOT / "outputs" / "referee_rebuttal_audit" / "cryoem_strict_hbond_recount.csv"
        leg_df = pd.read_csv(strict_p if strict_p.exists() else (REPO_ROOT / "outputs" / "stage3_structural_docking" / "cryoem_docking_results.csv"))
        for i, r in leg_df.iterrows():
            tgt = str(r["target_cryoem"])
            rows.append({
                "source_kind": "curated_legacy",
                "tier": "Curated Panel",
                "exhaustiveness": 16,
                "source_dir": "stage3_structural_docking",
                "rec_file": f"receptor_{tgt}.pdbqt",
                "par_file": f"pose_{i:02d}_{tgt}_parent.pdbqt",
                "tp_file": f"pose_{i:02d}_{tgt}_tp.pdbqt",
                "pair_label": str(r["pair_label"]),
                "target_cryoem": tgt,
                "reaction_class": str(r.get("reaction_class", "")),
                "predicted_axis": str(r.get("predicted_axis", "")),
                "vina_dg_parent_kcal": float(r["vina_dg_parent_kcal"]),
                "vina_dg_tp_kcal": float(r["vina_dg_tp_kcal"]),
                "vina_ddg_tp_minus_parent": float(r["vina_ddg_tp_minus_parent"]),
                "strict_parent_hbonds": int(r.get("strict_parent_hbonds", r.get("parent_n_hbonds", 0))),
                "strict_tp_hbonds": int(r.get("strict_tp_hbonds", r.get("tp_n_hbonds", 0))),
                "strict_tp_hb_details": str(r.get("strict_tp_hb_details", "") if pd.notna(r.get("strict_tp_hb_details", "")) else ""),
                "parent_hydrophobic_res": int(r.get("parent_hydrophobic_res", 0)),
                "tp_hydrophobic_res": int(r.get("tp_hydrophobic_res", 0)),
                "tp_hydrophobic_pocket": str(r.get("tp_hydrophobic_pocket", "")),
            })
        pre_p = REPO_ROOT / "outputs" / "stage3_structural_docking_v31" / "precomputed_priority_library.json"
        if pre_p.exists():
            pre_obj = json.loads(pre_p.read_text(encoding="utf-8"))
            for pr in pre_obj.get("complexes", []):
                rows.append({
                    "source_kind": "precomputed",
                    "tier": str(pr.get("tier", "Priority")),
                    "exhaustiveness": int(pr.get("exhaustiveness", 16)),
                    "source_dir": "precomputed_json",
                    "pair_label": str(pr["pair_label"]),
                    "target_cryoem": str(pr["target_cryoem"]),
                    "reaction_class": str(pr.get("reaction_class", "")),
                    "predicted_axis": str(pr.get("predicted_axis", "")),
                    "vina_dg_parent_kcal": float(pr["vina_dg_parent_kcal"]),
                    "vina_dg_tp_kcal": float(pr["vina_dg_tp_kcal"]),
                    "vina_ddg_tp_minus_parent": float(pr["vina_ddg_tp_minus_parent"]),
                    "strict_parent_hbonds": int(pr.get("strict_parent_hbonds", 0)),
                    "strict_tp_hbonds": int(pr.get("strict_tp_hbonds", 0)),
                    "strict_tp_hb_details": str(pr.get("strict_tp_hb_details", "")),
                    "parent_hydrophobic_res": int(pr.get("parent_hydrophobic_res", 0)),
                    "tp_hydrophobic_res": int(pr.get("tp_hydrophobic_res", 0)),
                    "tp_hydrophobic_pocket": str(pr.get("routing_note", "")),
                    "phenotypic_warning": bool(pr.get("phenotypic_warning", False)),
                    "routing_note": str(pr.get("routing_note", "")),
                    "parent_smiles": str(pr.get("parent_smiles", "")),
                    "tp_smiles": str(pr.get("tp_smiles", "")),
                    "hbonds_3d_pre": pr.get("hbonds_3d", []),
                    "anchor_residues_pre": pr.get("anchor_residues", []),
                    "parent_pdbqt_m1": str(pr.get("parent_pdbqt_m1", "")),
                    "tp_pdbqt_m1": str(pr.get("tp_pdbqt_m1", "")),
                })
        _DOCK_DF = pd.DataFrame(rows)
    return _DOCK_DF


def _pdbqt_to_pdb_clean(path: Path, center: Optional[np.ndarray] = None, radius: float = 15.0) -> str:
    """Convert AutoDock PDBQT (first MODEL) to clean standard PDB text for smooth 3Dmol.js WebGL rendering."""
    lines_out = []
    in_m1 = False
    # If receptor with center filter, include full residues having any atom within radius
    raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    keep_res = None
    if center is not None:
        keep_res = set()
        for ln in raw_lines:
            if ln.startswith(("ATOM", "HETATM")):
                try:
                    xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                    if np.linalg.norm(xyz - center) <= radius:
                        keep_res.add((ln[21:22], ln[22:26]))
                except ValueError:
                    continue
    for ln in raw_lines:
        if ln.startswith("MODEL"):
            if in_m1:
                break
            in_m1 = True
        elif ln.startswith("ENDMDL") and in_m1:
            break
        elif ln.startswith(("ATOM", "HETATM")):
            if keep_res is not None and (ln[21:22], ln[22:26]) not in keep_res:
                continue
            ad = ln[77:79].strip().upper()
            el = "C" if ad in ("C", "A") else ("N" if ad in ("N", "NA", "NS") else ("O" if ad in ("O", "OA", "OS") else ("S" if ad in ("S", "SA") else ("H" if ad in ("H", "HD") else ad[:2]))))
            pdb_ln = ln[:66].ljust(76) + el.rjust(2)
            lines_out.append(pdb_ln)
    lines_out.append("END")
    return "\n".join(lines_out)


# ==============================================================================
# FLASK ROUTES
# ==============================================================================
@app.route("/")
def index():
    return render_template("index.html", presets=PRESET_MOLECULES)


@app.route("/api/health")
def api_health():
    return jsonify({"status": "ok", "platform": "CardioExposome Interactive Nature Companion", "version": "3.1 (19-Axis Directional)"})


@app.route("/api/mol_svg")
def api_mol_svg():
    smi = request.args.get("smiles", "").strip()
    w = min(int(request.args.get("w", 300)), 600)
    h = min(int(request.args.get("h", 190)), 400)
    return jsonify({"smiles": smi, "svg": _mol_2d_svg(smi, width=w, height=h)})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True, silent=True) or {}
    raw_input = str(payload.get("smiles", "") or payload.get("query", "")).strip()
    exposure = float(payload.get("exposure_mgkgday", 0.0005) or 0.0005)
    tp_origin = str(payload.get("tp_origin", "environmental"))
    run_bioact = bool(payload.get("run_bioactivation", True))

    canon, resolved_name = _resolve_molecule_input(raw_input)
    if canon is None:
        return jsonify({"error": f"Could not parse '{raw_input}' as SMILES, InChIKey, or chemical name."}), 400
    mol = Chem.MolFromSmiles(canon)
    ik = Chem.MolToInchiKey(mol)

    hurdle, reg_mean, reg_std, cls_mean = predict_smiles_batch([canon])
    h0 = hurdle[0]
    sorted_h = np.sort(h0)
    pod_pac50 = float(sorted_h[-2])
    top_idx = int(np.argmax(h0))

    cls_map = {c.replace("_class", ""): i for i, c in enumerate(_CLS_COLS)}
    reg_map = {c.replace("_pac50", "").replace("_pic50", ""): i for i, c in enumerate(_REG_COLS)}
    ad_info = _compute_ad_and_nn(canon)
    reg_bench = _load_reg_bench()

    axes_out = []
    for ax_key, (pretty, layer, is_screening_r2_le0) in AXIS_META.items():
        p_act = float(cls_mean[0, cls_map[ax_key]]) if ax_key in cls_map else None
        rb = reg_bench.get(ax_key, {})
        tan = ad_info["axis_tanimoto"].get(ax_key, ad_info.get("overall_max_tanimoto", 0.0))
        if ax_key in reg_map:
            j = reg_map[ax_key]
            h_val = float(h0[j])
            r_raw = float(reg_mean[0, j])
            r_sd = float(reg_std[0, j])
        else:
            h_val, r_raw, r_sd = None, None, None
        axes_out.append({
            "axis": ax_key,
            "label": pretty,
            "layer": layer,
            "prob_active": round(p_act, 4) if p_act is not None else None,
            "hurdle_pac50": round(h_val, 3) if h_val is not None else None,
            "active_reg_pac50": round(r_raw, 3) if r_raw is not None else None,
            "epistemic_std": round(r_sd, 3) if r_sd is not None else None,
            "conformal_q90": rb.get("conformal_q90", 1.15),
            "reg_r2": rb.get("r2"),
            "reg_tier": rb.get("tier", "Binary Clinical Gold Standard"),
            "ad_tanimoto": tan,
            "ad_in_domain": bool(tan >= 0.25),
            "screening_prior_flag": is_screening_r2_le0,
        })

    svg, _ = render_saliency_svg(canon, pod_pac50)
    ivive = estimate_live_ivive_ber(mol, pod_pac50, axis_rmse=0.77, exposure_mgkgday=exposure, tp_origin=tp_origin)

    # Live 1-step bioactivation simulator with TP 2D SVGs!
    tp_results = []
    if run_bioact:
        gen_tps = simulate_1step_tps(canon)
        if gen_tps:
            tp_smis = [g["tp_smiles"] for g in gen_tps]
            th, _, _, _ = predict_smiles_batch(tp_smis)
            for idx_t, g in enumerate(gen_tps):
                deltas = th[idx_t] - h0
                bi = int(np.argmax(deltas))
                tp_pod = float(np.sort(th[idx_t])[-2])
                ax_nm = _REG_COLS[bi].replace("_pac50", "").replace("_pic50", "")
                tp_results.append({
                    **g,
                    "tp_pod_pac50": round(tp_pod, 3),
                    "delta_pod_pac50": round(tp_pod - pod_pac50, 3),
                    "top_amplified_axis_key": ax_nm,
                    "top_amplified_axis": AXIS_META.get(ax_nm, (ax_nm, "", False))[0],
                    "max_delta_pac50": round(float(deltas[bi]), 3),
                    "tp_top_pac50": round(float(th[idx_t, bi]), 3),
                    "is_bioactivated": bool(deltas[bi] >= 0.8 and th[idx_t, bi] >= 4.5),
                    "tp_svg": _mol_2d_svg(g["tp_smiles"], width=230, height=145),
                })
            tp_results.sort(key=lambda d: d["max_delta_pac50"], reverse=True)

    return jsonify({
        "resolved_name": resolved_name,
        "canonical_smiles": canon,
        "inchikey": ik,
        "pod_pac50": round(pod_pac50, 3),
        "top_axis": AXIS_META.get(_REG_COLS[top_idx].replace("_pac50", "").replace("_pic50", ""), ("Unknown", "", False))[0],
        "overall_max_tanimoto": ad_info.get("overall_max_tanimoto", 0.0),
        "nearest_neighbor": ad_info.get("nearest_neighbor"),
        "axes": axes_out,
        "saliency_svg": svg,
        "ivive": ivive,
        "simulated_tps": tp_results,
    })


@app.route("/api/ivive_sandbox", methods=["POST"])
def api_ivive_sandbox():
    p = request.get_json(force=True, silent=True) or {}
    q = str(p.get("smiles", "") or p.get("query", "")).strip() or "CC(C)(C)CC(C)(C)c1ccc(O)cc1"
    canon, resolved_name = _resolve_molecule_input(q)
    if canon is None:
        return jsonify({"error": f"Invalid molecule query: {q}"}), 400
    mol = Chem.MolFromSmiles(canon)
    route = str(p.get("route", "environmental"))
    yield_pct = float(p.get("yield_pct", 10.0))
    fm_pct = float(p.get("fm_pct", 25.0))
    scenario = str(p.get("exposure_scenario", "u95"))
    armitage_on = bool(p.get("armitage_on", True))
    custom_exp = float(p.get("custom_exposure", 0.001) or 0.001)

    # Lookup parent SEEM3 exposure if available
    amp, _ = _load_darkmatter_dfs()
    ik14 = Chem.MolToInchiKey(mol)[:14]
    hit = amp[amp["parent_inchikey14"].astype(str) == ik14]
    if not len(hit):
        hit = amp[amp["tp_inchikey14"].astype(str) == ik14]
    if len(hit):
        r0 = hit.iloc[0]
        seem_med = float(r0["seem3_median_mgkgday"]) if pd.notna(r0.get("seem3_median_mgkgday")) else custom_exp * 0.2
        seem_u95 = float(r0["seem3_u95_mgkgday"]) if pd.notna(r0.get("seem3_u95_mgkgday")) else custom_exp
        seem_sens = float(r0["seem3_sensitive_u95_mgkgday"]) if pd.notna(r0.get("seem3_sensitive_u95_mgkgday")) else seem_u95 * 2.5
    else:
        seem_med, seem_u95, seem_sens = custom_exp * 0.2, custom_exp, custom_exp * 2.5

    exp_use = {"median": seem_med, "u95": seem_u95, "sensitive": seem_sens, "custom": custom_exp}.get(scenario, seem_u95)

    hurdle, _, _, _ = predict_smiles_batch([canon])
    pod_pac50 = float(np.sort(hurdle[0])[-2])
    top_ax = _REG_COLS[int(np.argmax(hurdle[0]))].replace("_pac50", "").replace("_pic50", "")
    ax_rmse = _load_reg_bench().get(top_ax, {}).get("rmse", 0.77)

    iv_main = estimate_live_ivive_ber(
        mol, pod_pac50, axis_rmse=ax_rmse, exposure_mgkgday=exp_use,
        tp_origin=route, yield_pct=yield_pct, fm_pct=fm_pct,
        armitage_on=armitage_on, n_mc=10000, return_mc_hist=True,
    )
    iv_arm_off = estimate_live_ivive_ber(
        mol, pod_pac50, axis_rmse=ax_rmse, exposure_mgkgday=exp_use,
        tp_origin=route, yield_pct=yield_pct, fm_pct=fm_pct,
        armitage_on=False, n_mc=1000, return_mc_hist=False,
    )
    # Yield / fm sensitivity sweep
    sweep_vals = [1, 5, 10, 25, 50] if route != "human_hepatic" else [5, 15, 25, 40, 60]
    sweep = []
    for sv in sweep_vals:
        ivs = estimate_live_ivive_ber(
            mol, pod_pac50, axis_rmse=ax_rmse, exposure_mgkgday=exp_use,
            tp_origin=route, yield_pct=sv, fm_pct=sv,
            armitage_on=armitage_on, n_mc=1000, return_mc_hist=True,
        )
        sweep.append({"pct": sv, "ber_pt": ivs["ber_u95_pt"], "p_lt_100": ivs["mc_prob_ber_lt_100"]})

    verdict = "True Net-Risk Priority (BER_U95 < 100)" if iv_main["ber_u95_pt"] < 100 else (
        "Borderline Margin (100 ≤ BER < 1,000)" if iv_main["ber_u95_pt"] < 1000 else "TK-Cleared / IVIVE Rescued (Safe Clearance Margin)"
    )
    return jsonify({
        "resolved_name": resolved_name or canon[:32],
        "canonical_smiles": canon,
        "pod_pac50": round(pod_pac50, 3),
        "top_axis": AXIS_META.get(top_ax, (top_ax, "", False))[0],
        "axis_rmse": ax_rmse,
        "exposure_used_mgkgday": float(f"{exp_use:.4g}"),
        "verdict": verdict,
        "ivive": iv_main,
        "armitage_off_ber_pt": iv_arm_off["ber_u95_pt"],
        "armitage_off_pod_uM": iv_arm_off["pod_free_uM"],
        "sweep": sweep,
    })


def _filter_darkmatter_df() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    amp, t2w = _load_darkmatter_dfs()
    q = request.args.get("q", "").strip().lower()
    tier = request.args.get("tier", "all")
    axis = request.args.get("axis", "all")
    origin = request.args.get("origin", "all")
    domain = request.args.get("domain", "all")
    rxn = request.args.get("rxn", "all")
    tan_tier = request.args.get("tanimoto_tier", "all")
    mz_str = request.args.get("mz", "").strip()
    ppm = float(request.args.get("ppm", 10) or 10)
    adduct = request.args.get("adduct", "pos")
    logp_min = request.args.get("logp_min", "").strip()
    logp_max = request.args.get("logp_max", "").strip()

    sub = amp.copy()
    if tier == "tier1":
        sub = sub[sub["ms_external_hrms_flag"] == True]
    elif tier == "tier2":
        sub = sub[sub["ms_external_hrms_flag"] != True]
    elif tier == "ber_lt100":
        sub = sub[sub["ber_tp_u95"].notna() & (sub["ber_tp_u95"] < 100.0)]
    if axis != "all":
        sub = sub[sub["top_amplified_axis"] == axis]
    if origin != "all":
        sub = sub[sub["tp_origin"] == origin]
    if domain != "all" and "parent_chemical_domain" in sub.columns:
        sub = sub[sub["parent_chemical_domain"].astype(str).str.lower().str.contains(domain.lower(), na=False)]
    if rxn != "all":
        sub = sub[sub["reaction_class"] == rxn]
    if tan_tier == "rediscovery":
        sub = sub[sub["tp_max_tanimoto_to_axis_actives"] >= 0.9999]
    elif tan_tier == "novel_ad":
        sub = sub[(sub["tp_max_tanimoto_to_axis_actives"] >= 0.25) & (sub["tp_max_tanimoto_to_axis_actives"] < 0.9999)]
    elif tan_tier == "in_ad":
        sub = sub[sub["in_tanimoto_ad"] == True]

    if mz_str:
        try:
            mz_target = float(mz_str)
            mz_col = "mz_mh_pos" if adduct == "pos" else "mz_mh_neg"
            tol_da = mz_target * ppm * 1e-6
            sub = sub[(sub[mz_col] - mz_target).abs() <= tol_da]
        except ValueError:
            pass
    if logp_min:
        try:
            sub = sub[sub["tp_logp"] >= float(logp_min)]
        except ValueError:
            pass
    if logp_max:
        try:
            sub = sub[sub["tp_logp"] <= float(logp_max)]
        except ValueError:
            pass
    if q:
        m = (
            sub["parent_name"].fillna("").str.lower().str.contains(q, regex=False)
            | sub["reaction_class"].fillna("").str.lower().str.contains(q, regex=False)
            | sub["tp_inchikey14"].fillna("").str.lower().str.contains(q, regex=False)
            | sub["parent_smiles"].fillna("").str.lower().str.contains(q, regex=False)
        )
        sub = sub[m]
    sub = sub.sort_values("max_delta_pac50", ascending=False)
    return amp, t2w, sub


@app.route("/api/darkmatter")
def api_darkmatter():
    tier = request.args.get("tier", "all")
    q = request.args.get("q", "").strip().lower()
    limit = min(int(request.args.get("limit", 80)), 250)
    amp, t2w, sub = _filter_darkmatter_df()

    if tier == "tier2_watchlist":
        sub_w = t2w.copy()
        if q:
            m = sub_w["parent_name"].fillna("").str.lower().str.contains(q, regex=False) | sub_w["reaction_class"].fillna("").str.lower().str.contains(q, regex=False)
            sub_w = sub_w[m]
        recs = sub_w.head(limit).fillna("").to_dict(orient="records")
        return jsonify({"total_matches": int(len(sub_w)), "mode": "tier2_watchlist", "rows": recs, "volcano_points": []})

    cols = [
        "parent_name", "parent_smiles", "tp_smiles", "tp_inchikey14", "tp_origin", "parent_chemical_domain",
        "reaction_class", "top_amplified_axis", "parent_top_axis_pac50", "tp_top_axis_pac50",
        "max_delta_pac50", "tp_pod_pac50", "ms_external_hrms_flag", "ms_evidence_sources",
        "seem3_u95_mgkgday", "tp_mw", "tp_exact_mass", "mz_mh_pos", "mz_mh_neg", "tp_logp",
        "tp_max_tanimoto_to_axis_actives", "in_tanimoto_ad", "ber_tp_u95", "net_risk_fold",
    ]
    avail = [c for c in cols if c in sub.columns]
    recs = sub[avail].head(limit).fillna("").to_dict(orient="records")

    # Volcano plot sample (up to 900 points: top 300 + stratified sample of remaining)
    v_sub = sub if len(sub) <= 900 else pd.concat([sub.head(300), sub.iloc[300:].sample(600, random_state=42)])
    volc = []
    for _, r in v_sub.iterrows():
        volc.append({
            "x": round(float(r["parent_top_axis_pac50"]), 3),
            "y": round(float(r["tp_top_axis_pac50"]), 3),
            "delta": round(float(r["max_delta_pac50"]), 3),
            "name": str(r["parent_name"])[:45],
            "rxn": str(r["reaction_class"]),
            "axis": str(r["top_amplified_axis"]),
            "psmi": str(r["parent_smiles"]),
            "tsmi": str(r["tp_smiles"]),
            "t1": bool(r["ms_external_hrms_flag"] == True),
            "tan": round(float(r["tp_max_tanimoto_to_axis_actives"]), 3),
            "mz_pos": round(float(r["mz_mh_pos"]), 4) if pd.notna(r.get("mz_mh_pos")) else None,
        })

    return jsonify({
        "total_matches": int(len(sub)),
        "total_amplified_db": int(len(amp)),
        "tier1_count": int((amp["ms_external_hrms_flag"] == True).sum()),
        "tier2_count": int((amp["ms_external_hrms_flag"] != True).sum()),
        "in_ad_count": int((amp["in_tanimoto_ad"] == True).sum()) if "in_tanimoto_ad" in amp.columns else 0,
        "reaction_classes": sorted(amp["reaction_class"].dropna().astype(str).unique().tolist()),
        "rows": recs,
        "volcano_points": volc,
    })


@app.route("/api/darkmatter/export.csv")
def api_darkmatter_export():
    _, _, sub = _filter_darkmatter_df()
    exp_cols = [
        "parent_name", "parent_inchikey14", "parent_smiles", "tp_inchikey14", "tp_inchikey", "tp_smiles",
        "tp_origin", "reaction_class", "top_amplified_axis", "parent_top_axis_pac50", "tp_top_axis_pac50",
        "max_delta_pac50", "tp_max_tanimoto_to_axis_actives", "in_tanimoto_ad", "ms_external_hrms_flag",
        "ms_evidence_sources", "tp_exact_mass", "mz_mh_pos", "mz_mh_neg", "tp_logp", "seem3_u95_mgkgday", "ber_tp_u95",
    ]
    avail = [c for c in exp_cols if c in sub.columns]
    csv_txt = sub[avail].head(2500).to_csv(index=False)
    return Response(
        csv_txt,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=CardioExposome_NORMAN_Suspect_List.csv"},
    )


@app.route("/api/cryoem/receptors")
def api_cryoem_receptors():
    return jsonify({"receptors": list(RECEPTOR_CATALOG.values())})


@app.route("/api/cryoem/list")
def api_cryoem_list():
    df = _load_dock_df()
    rows = []
    for idx, r in df.iterrows():
        rows.append({
            "idx": int(idx),
            "source_kind": str(r.get("source_kind", "curated_legacy")),
            "tier": str(r.get("tier", "Curated")),
            "exhaustiveness": int(r.get("exhaustiveness", 16)),
            "pair_label": str(r["pair_label"]),
            "target_cryoem": str(r["target_cryoem"]),
            "reaction_class": str(r["reaction_class"]),
            "predicted_axis": str(r["predicted_axis"]),
            "vina_dg_parent": round(float(r["vina_dg_parent_kcal"]), 2),
            "vina_dg_tp": round(float(r["vina_dg_tp_kcal"]), 2),
            "vina_ddg": round(float(r["vina_ddg_tp_minus_parent"]), 2),
            "above_vina_noise": bool(abs(float(r["vina_ddg_tp_minus_parent"])) >= 1.5),
            "strict_parent_hbonds": int(r.get("strict_parent_hbonds", r.get("parent_n_hbonds", 0))),
            "strict_tp_hbonds": int(r.get("strict_tp_hbonds", r.get("tp_n_hbonds", 0))),
            "strict_tp_hb_details": str(r.get("strict_tp_hb_details", "") if pd.notna(r.get("strict_tp_hb_details", "")) else ""),
            "parent_hydrophobic_res": int(r.get("parent_hydrophobic_res", 0)),
            "tp_hydrophobic_res": int(r.get("tp_hydrophobic_res", 0)),
            "tp_hydrophobic_pocket": str(r.get("tp_hydrophobic_pocket", "")),
        })
    return jsonify({"poses": rows, "receptors": list(RECEPTOR_CATALOG.values())})


def _extract_3d_geom_hbonds(rec_path: Path, tp_path: Path, center: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute exact 3D coordinate pairs for D-H...A >= 120 deg polar H-bonds inside the Cryo-EM pocket."""
    def _parse(p: Path, max_r: Optional[float] = None):
        out = []
        in_m = False
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("MODEL"):
                if in_m:
                    break
                in_m = True
            elif ln.startswith("ENDMDL") and in_m:
                break
            elif ln.startswith(("ATOM", "HETATM")):
                try:
                    xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
                except ValueError:
                    continue
                if max_r is not None and np.linalg.norm(xyz - center) > max_r:
                    continue
                ad = ln[77:79].strip().upper()
                el = "H" if ad in ("H", "HD") else ("C" if ad in ("C", "A") else ("N" if ad in ("N", "NA", "NS") else ("O" if ad in ("O", "OA", "OS") else ("S" if ad in ("S", "SA") else ad))))
                out.append({
                    "name": ln[12:16].strip(),
                    "resn": ln[17:20].strip(),
                    "chain": ln[21:22].strip(),
                    "resi": ln[22:26].strip(),
                    "xyz": xyz, "el": el, "ad": ad,
                })
        return out

    near_rec = _parse(rec_path, max_r=10.0)
    lig = _parse(tp_path, max_r=None)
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
                    v1 = d_xyz - h_xyz; v2 = ra["xyz"] - h_xyz
                    ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1.0, 1.0))))
                    if ang >= 120.0:
                        cands.append((da, ip_l, d_xyz, ra["xyz"], f"{ra['resn']}{ra['resi']}:{ra['chain']}", ra["chain"], ra["resi"], ang))
    if rec_hds:
        for _, h_xyz, d_xyz, rtag, _, ch, resi in rec_hds:
            for il, la in enumerate(lig):
                if la["ad"] in ("OA", "NA", "O", "N"):
                    da = float(np.linalg.norm(d_xyz - la["xyz"]))
                    if da <= 3.5:
                        v1 = d_xyz - h_xyz; v2 = la["xyz"] - h_xyz
                        ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1.0, 1.0))))
                        if ang >= 120.0:
                            cands.append((da, il, la["xyz"], d_xyz, rtag, ch, resi, ang))
    else:
        for il, la in enumerate(lig):
            if la["ad"] in ("OA", "NA", "O", "N"):
                for ra in near_rec:
                    if ra["el"] in ("O", "N", "S"):
                        da = float(np.linalg.norm(la["xyz"] - ra["xyz"]))
                        if da <= 3.35:
                            cands.append((da, il, la["xyz"], ra["xyz"], f"{ra['resn']}{ra['resi']}:{ra['chain']}", ra["chain"], ra["resi"], 150.0))

    cands.sort(key=lambda t: t[0])
    lig_used: Dict[int, int] = {}
    res_used = set()
    hbs, anchors = [], {}
    for da, il, p1, p2, rtag, ch, resi, ang in cands:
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
        try:
            anchors[rtag] = {"chain": ch, "resi": int(resi), "res": rtag}
        except ValueError:
            pass
    return hbs, list(anchors.values())


@app.route("/api/cryoem/pose/<int:idx>")
def api_cryoem_pose(idx: int):
    df = _load_dock_df()
    if idx < 0 or idx >= len(df):
        return jsonify({"error": "Invalid pose index"}), 404
    r = df.iloc[idx]
    tgt = str(r["target_cryoem"])

    if str(r.get("source_kind", "")) == "precomputed":
        rec_cfg = RECEPTOR_CATALOG[tgt]
        rec_path = REPO_ROOT / rec_cfg["receptor_path"]
        par_txt = str(r["parent_pdbqt_m1"])
        tp_txt = str(r["tp_pdbqt_m1"])
        coords = []
        for ln in tp_txt.splitlines():
            if ln.startswith(("ATOM", "HETATM")):
                try:
                    coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                except ValueError:
                    continue
        center = np.mean(coords, axis=0) if coords else np.array(rec_cfg["center"], dtype=float)
        rec_text = rec_path.read_text(encoding="utf-8", errors="ignore")
        return jsonify({
            "idx": idx,
            "live": False,
            "source_kind": "precomputed",
            "tier": str(r.get("tier", "Priority")),
            "exhaustiveness": int(r.get("exhaustiveness", 16)),
            "pair_label": str(r["pair_label"]),
            "parent_smiles": str(r.get("parent_smiles", "")),
            "tp_smiles": str(r.get("tp_smiles", "")),
            "has_tp": True,
            "target_cryoem": tgt,
            "target_label": rec_cfg["label"],
            "predicted_axis": str(r["predicted_axis"]),
            "routing_note": str(r.get("routing_note", "")),
            "phenotypic_warning": bool(r.get("phenotypic_warning", False)),
            "vina_dg_parent": round(float(r["vina_dg_parent_kcal"]), 2),
            "vina_dg_tp": round(float(r["vina_dg_tp_kcal"]), 2),
            "vina_ddg": round(float(r["vina_ddg_tp_minus_parent"]), 2),
            "strict_parent_hbonds": int(r.get("strict_parent_hbonds", 0)),
            "strict_tp_hbonds": int(r.get("strict_tp_hbonds", 0)),
            "strict_tp_hb_details": str(r.get("strict_tp_hb_details", "")),
            "parent_hydrophobic_res": int(r.get("parent_hydrophobic_res", 0)),
            "tp_hydrophobic_res": int(r.get("tp_hydrophobic_res", 0)),
            "hbonds_3d": r.get("hbonds_3d_pre", []),
            "anchor_residues": r.get("anchor_residues_pre", []),
            "receptor_pdb": pdbqt_text_to_pdb(rec_text, center=center, radius=15.0),
            "parent_pdb": pdbqt_text_to_pdb(par_txt),
            "tp_pdb": pdbqt_text_to_pdb(tp_txt),
            "cache_hit": True,
        })

    dock_dir = REPO_ROOT / "outputs" / str(r["source_dir"])
    tp_path = dock_dir / str(r["tp_file"])
    par_path = dock_dir / str(r["par_file"])
    rec_path = dock_dir / str(r["rec_file"])

    # Compute TP center for localized 15A pocket trim
    coords = []
    for ln in tp_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith(("ATOM", "HETATM")):
            try:
                coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except ValueError:
                continue
    center = np.mean(coords, axis=0) if coords else np.zeros(3)
    hbonds_3d, anchor_res = _extract_3d_geom_hbonds(rec_path, tp_path, center)

    return jsonify({
        "idx": idx,
        "live": False,
        "source_kind": str(r.get("source_kind", "curated_legacy")),
        "tier": str(r.get("tier", "Curated")),
        "exhaustiveness": 16,
        "has_tp": True,
        "pair_label": str(r["pair_label"]),
        "target_cryoem": tgt,
        "predicted_axis": str(r["predicted_axis"]),
        "vina_dg_parent": round(float(r["vina_dg_parent_kcal"]), 2),
        "vina_dg_tp": round(float(r["vina_dg_tp_kcal"]), 2),
        "vina_ddg": round(float(r["vina_ddg_tp_minus_parent"]), 2),
        "strict_parent_hbonds": int(r.get("strict_parent_hbonds", 0)),
        "strict_tp_hbonds": int(r.get("strict_tp_hbonds", 0)),
        "strict_tp_hb_details": str(r.get("strict_tp_hb_details", "") if pd.notna(r.get("strict_tp_hb_details", "")) else ""),
        "parent_hydrophobic_res": int(r.get("parent_hydrophobic_res", 0)),
        "tp_hydrophobic_res": int(r.get("tp_hydrophobic_res", 0)),
        "hbonds_3d": hbonds_3d,
        "anchor_residues": anchor_res,
        "receptor_pdb": _pdbqt_to_pdb_clean(rec_path, center=center, radius=15.0),
        "parent_pdb": _pdbqt_to_pdb_clean(par_path),
        "tp_pdb": _pdbqt_to_pdb_clean(tp_path),
    })


@app.route("/api/cryoem/dock_live", methods=["POST"])
def api_cryoem_dock_live():
    body = request.get_json(force=True, silent=True) or {}
    raw_par = str(body.get("parent_smiles") or body.get("smiles") or "").strip()
    raw_tp = str(body.get("tp_smiles") or "").strip()
    if not raw_par:
        return jsonify({"error": "Please enter a Parent SMILES or compound name."}), 400

    p_smi, p_name = _resolve_molecule_input(raw_par)
    if p_smi is None:
        return jsonify({"error": f"Could not resolve '{raw_par}' as a valid SMILES or known name."}), 400
    t_smi = ""
    if raw_tp:
        t_res, _ = _resolve_molecule_input(raw_tp)
        t_smi = t_res or raw_tp
        if Chem.MolFromSmiles(t_smi) is None:
            return jsonify({"error": f"Invalid TP SMILES: '{raw_tp}'."}), 400

    top_axis = str(body.get("top_axis") or "").strip()
    axis_probs = body.get("axis_probs")
    target_key = str(body.get("target_key") or "auto").strip()
    mode = str(body.get("mode") or "fast").strip()
    pair_label = str(body.get("pair_label") or "").strip()

    # If user didn't pass axis scores and selected Auto-Routing, run lightweight D-MPNN inference!
    if target_key == "auto" and not top_axis and not axis_probs:
        try:
            probs, hurdle, _, _ = predict_smiles_batch([t_smi or p_smi])
            cls_probs = {c: float(probs[0, i]) for i, c in enumerate(_CLS_COLS)}
            axis_probs = cls_probs
            top_axis = max(
                ((c, float(hurdle[0, i])) for i, c in enumerate(_REG_COLS)),
                key=lambda kv: kv[1],
            )[0]
        except Exception:
            pass

    if not pair_label:
        lbl_p = p_name or (p_smi[:18] + ("…" if len(p_smi) > 18 else ""))
        pair_label = f"{lbl_p} → TP (Live)" if t_smi else f"{lbl_p} (Live Single)"

    try:
        res = dock_single_or_pair(
            parent_smiles=p_smi,
            tp_smiles=t_smi or None,
            pair_label=pair_label,
            target_key=target_key,
            mode=mode,
            top_axis=top_axis,
            axis_probs=axis_probs,
        )
        return jsonify(res)
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except RuntimeError as re_err:
        return jsonify({"error": str(re_err)}), 503
    except Exception as exc:
        return jsonify({"error": f"Live docking failed: {exc}"}), 500


@app.route("/api/zebrafish")
def api_zebrafish():
    global _ZF_DF
    if _ZF_DF is None:
        _ZF_DF = pd.read_csv(REPO_ROOT / "outputs" / "stage5_zebrafish_external" / "tanguay_104pah_external_validation.csv")
    rows = []
    for _, r in _ZF_DF.iterrows():
        rows.append({
            "name": str(r["chemical_name"]),
            "casrn": str(r.get("casrn", "")),
            "smiles": str(r["canonical_smiles"]),
            "unseen_zf_head": bool(r.get("unseen_by_zebrafish_head", True)),
            "n_axes_in_ad": int(r.get("n_axes_in_ad", 0)),
            "ahr_prob": round(float(r["ahr_class_prob"]), 4),
            "zf_prob": round(float(r["zebrafish_cardio_class_prob"]), 4),
            "robust_pod": round(float(r["robust_pod_pac50"]), 3),
            "edema_rate_pct": round(float(r["max_net_edem_rate"]) * 100.0, 2),
            "edema_active": int(r["zebrafish_edem_active"]),
        })
    return jsonify({"n_pahs": len(rows), "n_wells": 19968, "rows": rows})


@app.route("/api/nhanes")
def api_nhanes():
    master = json.loads((REPO_ROOT / "outputs" / "stage5_nhanes_10cycle" / "nhanes_10cycle_master_report.json").read_text(encoding="utf-8"))
    cot = json.loads((REPO_ROOT / "outputs" / "stage5_nhanes_10cycle" / "nhanes_smoking_cotinine_evalue_report.json").read_text(encoding="utf-8"))
    # Sanitize NaN values for strict JSON
    def _clean(o):
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        return o

    audit_p = REPO_ROOT / "outputs" / "referee_rebuttal_audit" / "nhanes_weighting_and_exact_n_audit.json"
    audit = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.exists() else {}
    v31_w_p = REPO_ROOT / "outputs" / "stage3_structural_docking_v31" / "v31_nhanes_weighting_audit.json"
    if v31_w_p.exists():
        audit["v31_weighting"] = json.loads(v31_w_p.read_text(encoding="utf-8"))
    return jsonify(_clean({"master": master, "cotinine": cot, "weighting_audit": audit}))


@app.route("/api/benchmark")
def api_benchmark():
    v4_dir = REPO_ROOT / "outputs" / "v4_architecture_overhaul"
    v4_cls_p = v4_dir / "v4_19axis_meta_benchmark.csv"
    v4_reg_p = v4_dir / "v4_18axis_locked_zero_leakage_regression.csv"

    if v4_cls_p.exists():
        df_c = pd.read_csv(v4_cls_p)
        df_c["XGBoost_AUROC"] = df_c["Chiral_XGB_AUROC"]
        df_c["DMPNN_v3_AUROC"] = df_c["v4_Deep_AUROC"]
        df_c["Hybrid_v3_AUROC"] = df_c["v4_Meta_AUROC"]
        v3_cls = df_c
    else:
        v3_cls = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v3_19axis" / "v3_hybrid_19axis_benchmark.csv")

    if v4_reg_p.exists():
        df_r = pd.read_csv(v4_reg_p)
        df_r["blend_r2"] = df_r["locked_R2"]
        df_r["blend_rmse"] = df_r["locked_RMSE"]
        v3_reg = df_r
    else:
        v3_reg = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v3_19axis" / "v3_active_regression_18axis_benchmark.csv")

    audit_dir = REPO_ROOT / "outputs" / "referee_rebuttal_audit"
    v3_audit = REPO_ROOT / "outputs" / "v3_rebuttal_audit"
    supp_dir = REPO_ROOT / "outputs" / "supplementary"

    out: Dict[str, Any] = {
        "model_version": "CardioExposome v4.0 (Quad-Modal Sparse-MoE + Right-Censored Tobit)",
        "v3_19axis": v3_cls.fillna("").to_dict(orient="records"),
        "active_regression": v3_reg.fillna("").to_dict(orient="records"),
    }
    if (v4_dir / "v4_ablation_study.csv").exists():
        out["v4_ablation"] = pd.read_csv(v4_dir / "v4_ablation_study.csv").fillna("").to_dict(orient="records")
    if (v4_dir / "v4_9receptor_5seed_stability_audit.json").exists():
        out["v4_esm2_5seed_audit"] = json.loads((v4_dir / "v4_9receptor_5seed_stability_audit.json").read_text(encoding="utf-8"))
    if (v3_audit / "v3_19axis_ood_label_audit.csv").exists():
        out["ood_label_counts"] = pd.read_csv(v3_audit / "v3_19axis_ood_label_audit.csv").fillna("").to_dict(orient="records")
    if (v3_audit / "v3_self_checks_1_2_summary.json").exists():
        out["v3_self_checks"] = json.loads((v3_audit / "v3_self_checks_1_2_summary.json").read_text(encoding="utf-8"))
    iv_v4 = REPO_ROOT / "outputs" / "stage4_v4_19axis_84k" / "v4_ivive_volatility_corrected_ber_all_ad030_tierAB.csv"
    if iv_v4.exists():
        out["v3_high_r2_ber"] = pd.read_csv(iv_v4).head(25).fillna("").to_dict(orient="records")
    elif (v3_audit / "v3_high_r2_net_risk_ber_lt100.csv").exists():
        out["v3_high_r2_ber"] = pd.read_csv(v3_audit / "v3_high_r2_net_risk_ber_lt100.csv").fillna("").to_dict(orient="records")
    if (audit_dir / "zebrafish_strict_all14_unseen_audit.json").exists():
        out["zebrafish_audit"] = json.loads((audit_dir / "zebrafish_strict_all14_unseen_audit.json").read_text(encoding="utf-8"))
    if (supp_dir / "TableS1_20_SMARTS_Transformation_Rules.csv").exists():
        out["smarts_rules"] = pd.read_csv(supp_dir / "TableS1_20_SMARTS_Transformation_Rules.csv").fillna("").to_dict(orient="records")
    return jsonify(out)


if __name__ == "__main__":
    port = int(os.environ.get("CARDIOEXPOSOME_PORT", "5050"))
    print(f"Starting CardioExposome Interactive WebApp on http://127.0.0.1:{port} ...", flush=True)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
