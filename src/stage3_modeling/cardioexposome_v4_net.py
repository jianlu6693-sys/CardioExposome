"""CardioExposome v4.0: Hierarchical Sparse-MoE, Heteroscedastic Tobit, Native Chiral-3D,
AOP-Guided Cross-Scale Cascade, 9-Receptor ESM-2 Pocket Cross-Attention & Deep CORAL Network.

Modular ablation flags allow exact 5-stage controlled ablation from one unified codebase:
  - use_sparse_moe:      Hierarchical Task-Conditioned Top-2 Sparse MoE (8 experts) + Switch Load Balancing
  - use_kendall:         Homoscedastic uncertainty dynamic task weighting (Kendall Loss)
  - use_tobit:           Source-aware heteroscedastic right-censored (in AC50 / left-censored in pAC50) Tobit NLL
  - use_chiral_3d:       Native CIP (R/S), double-bond (E/Z), 3D bond-length RBF, dihedral & 3D shape stream
  - use_foundation_emb:  Cross-Modal Gated Attention fusion with frozen pretrained molecular foundation embeddings
  - use_aop_cascade:     Detached Layer 1+3 -> Layer 2a (hiPSC-CM) & Layer 4 (Zebrafish, DICTrank) AOP Cascade
  - use_pocket_xattn:    9-Receptor static ESM-2 binding-pocket <-> ligand atom Cross-Attention
  - use_coral:           Inductively pure Drug <-> Unlabeled NORMAN Environmental Deep CORAL domain alignment
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolDescriptors, rdPartialCharges

# --- Canonical 19-Axis Ordering (4 Layers) ---
V4_AXES_19: List[str] = [
    # Layer 1: Electrophysiology & Ca2+ (indices 0..3)
    "herg",
    "nav15",
    "cav12",
    "ca_signaling",
    # Layer 2: Human Cardiomyocyte Function & Cellular Stress (indices 4..7)
    "hipsc_cm_functional",
    "mito_mmp",
    "oxidative_stress",
    "er_stress_apoptosis",
    # Layer 3: Vascular, Thrombosis, GPCR & Endocrine-Cardiac (indices 8..16)
    "vascular_endothelial",
    "thrombosis_coagulation",
    "vegfr_angiogenesis",
    "htr2b_valvulopathy",
    "inflammation_fibrosis",
    "ahr",
    "pparg_agonist",
    "thyroid_endocrine_cardiac",
    "sympathomimetic_agonist",
    # Layer 4: In Vivo Developmental & Human Clinical Gold Standards (indices 17..18)
    "zebrafish_cardio",
    "dictrank",
]

V4_REG_AXES_18: List[str] = V4_AXES_19[:18]  # all except binary-only dictrank

# Upstream mechanistic axes feeding AOP Cascade -> downstream sparse phenotypic/clinical axes
AOP_UPSTREAM_IDX: List[int] = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16]  # Layer 1 (4) + Layer 3 (9) = 13 axes
AOP_DOWNSTREAM_IDX: List[int] = [4, 17, 18]  # hipsc_cm_functional, zebrafish_cardio, dictrank

# 9 target-defined human receptor axes linked to experimental PDB pockets
POCKET_AXIS_NAMES: List[str] = [
    "herg",
    "cav12",
    "nav15",
    "sympathomimetic_agonist",
    "htr2b_valvulopathy",
    "vegfr_angiogenesis",
    "pparg_agonist",
    "thyroid_endocrine_cardiac",
    "ahr",
]
POCKET_AXIS_TO_TASK_IDX: Dict[str, int] = {ax: V4_AXES_19.index(ax) for ax in POCKET_AXIS_NAMES}

# Source-grounded censoring upper bounds c_t in pAC50 (inactive => true pAC50 <= c_t)
DEFAULT_CENSOR_BOUNDS_18: List[float] = [
    5.0,  # herg (ChEMBL 10 uM)
    5.0,  # nav15 (ChEMBL 10 uM)
    5.0,  # cav12 (ChEMBL 10 uM)
    4.0,  # ca_signaling (ToxCast 100 uM)
    4.3,  # hipsc_cm_functional (TAMU 30 uM -> conservative 4.3)
    4.0,  # mito_mmp (ToxCast)
    4.0,  # oxidative_stress (ToxCast)
    4.3,  # er_stress_apoptosis (ToxCast 50 uM cutoff)
    4.0,  # vascular_endothelial (ToxCast BioMAP)
    4.0,  # thrombosis_coagulation (ToxCast BioMAP)
    4.0,  # vegfr_angiogenesis (ToxCast)
    5.0,  # htr2b_valvulopathy (ChEMBL 10 uM)
    4.0,  # inflammation_fibrosis (ToxCast)
    4.0,  # ahr (ToxCast)
    4.0,  # pparg_agonist (ToxCast)
    4.0,  # thyroid_endocrine_cardiac (ToxCast)
    5.0,  # sympathomimetic_agonist (ChEMBL 10 uM)
    4.0,  # zebrafish_cardio (ToxCast/Tanguay)
]

# --- Native Chiral & Electronic Atom/Bond Featurization ---
ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 34]
DEGREE_LIST = [0, 1, 2, 3, 4, 5]
CHARGE_LIST = [-2, -1, 0, 1, 2]
HYB_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
H_LIST = [0, 1, 2, 3, 4]
CHIRAL_TAGS = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREOS = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]

RBF_CENTERS = np.linspace(1.0, 2.2, 8, dtype=np.float32)
RBF_GAMMA = 16.0

ATOM_FEAT_DIM_V4 = (
    (len(ATOM_LIST) + 1)
    + (len(DEGREE_LIST) + 1)
    + (len(CHARGE_LIST) + 1)
    + (len(HYB_LIST) + 1)
    + (len(H_LIST) + 1)
    + (len(CHIRAL_TAGS) + 1)  # 4: chiral tag
    + 3  # CIP R, S, unassigned/achiral
    + 5  # ring sizes 3,4,5,6,7+
    + 10  # aromatic, inRing, halogen, HBD, HBA, basicN, acidicO, gasteigerQ, crippenLogP, mass
)  # = 13+7+6+6+6+4+3+5+10 = 60

BOND_FEAT_DIM_V4 = len(BOND_TYPES) + 2 + (len(BOND_STEREOS) + 1) + 8 + 3  # 4+2+7+8+3 = 24


def _one_hot(val, choices) -> List[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(val)
    except ValueError:
        idx = len(choices)
    vec[idx] = 1.0
    return vec


def _compute_3d_coords(mol: Chem.Mol, use_3d: bool = True) -> Optional[np.ndarray]:
    """Fast deterministic ETKDGv3 3D conformer coordinates for heavy atoms (returns None on timeout/failure)."""
    if not use_3d or mol.GetNumAtoms() > 75 or mol.GetNumAtoms() < 2:
        return None
    try:
        if rdMolDescriptors.CalcNumRotatableBonds(mol) > 14:
            return None
        m3 = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useSmallRingTorsions = True
        params.maxIterations = 25
        params.numThreads = 1
        res = AllChem.EmbedMolecule(m3, params)
        if res != 0:
            params.useRandomCoords = True
            params.maxIterations = 15
            res = AllChem.EmbedMolecule(m3, params)
        if res != 0:
            return None
        conf = m3.GetConformer()
        n_heavy = mol.GetNumAtoms()
        coords = np.zeros((n_heavy, 3), dtype=np.float32)
        for i in range(n_heavy):
            p = conf.GetAtomPosition(i)
            coords[i] = (p.x, p.y, p.z)
        return coords
    except Exception:
        return None


def compute_3d_shape_vec(coords: Optional[np.ndarray]) -> np.ndarray:
    """12-dim 3D molecular geometry descriptor (principal moments ratios + 8-bin distance histogram)."""
    out = np.zeros(12, dtype=np.float32)
    if coords is None or len(coords) < 3:
        return out
    c = coords - coords.mean(axis=0, keepdims=True)
    rg = float(np.sqrt(np.mean(np.sum(c * c, axis=1))))
    cov = (c.T @ c) / max(len(c), 1)
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))
    l1, l2, l3 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
    out[0] = min(rg / 10.0, 3.0)
    out[1] = l1 / l3  # sphericity proxy
    out[2] = l2 / l3  # flatness/eccentricity proxy
    out[3] = ((l3 - l2) ** 2 + (l2 - l1) ** 2 + (l3 - l1) ** 2) / (2.0 * (l1 + l2 + l3) ** 2 + 1e-6)  # asphericity
    # Pairwise distance histogram [1..16 A]
    diff = c[:, None, :] - c[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    iu = np.triu_indices(len(c), k=1)
    dists = dmat[iu]
    if len(dists) > 0:
        hist, _ = np.histogram(dists, bins=np.linspace(1.0, 17.0, 9))
        out[4:12] = hist.astype(np.float32) / max(len(dists), 1)
    return out


def _bond_rbf_and_geom(coords: Optional[np.ndarray], u: int, v: int, mol: Chem.Mol) -> List[float]:
    if coords is None:
        return [0.0] * 11
    vec = coords[v] - coords[u]
    dist = float(np.linalg.norm(vec))
    rbf = np.exp(-RBF_GAMMA * (dist - RBF_CENTERS) ** 2).astype(np.float32).tolist()
    # Local dihedral proxy using first neighbor of u (!=v) and v (!=u)
    sin_d, cos_d = 0.0, 0.0
    try:
        nu = [nb.GetIdx() for nb in mol.GetAtomWithIdx(u).GetNeighbors() if nb.GetIdx() != v]
        nv = [nb.GetIdx() for nb in mol.GetAtomWithIdx(v).GetNeighbors() if nb.GetIdx() != u]
        if nu and nv:
            p0, p1, p2, p3 = coords[nu[0]], coords[u], coords[v], coords[nv[0]]
            b0 = p0 - p1
            b1 = p2 - p1
            b2 = p3 - p2
            b1n = b1 / (np.linalg.norm(b1) + 1e-6)
            v_proj = b0 - np.dot(b0, b1n) * b1n
            w_proj = b2 - np.dot(b2, b1n) * b1n
            x = float(np.dot(v_proj, w_proj))
            y = float(np.dot(np.cross(b1n, v_proj), w_proj))
            ang = math.atan2(y, x)
            sin_d, cos_d = math.sin(ang), math.cos(ang)
    except Exception:
        pass
    centroid = coords.mean(axis=0)
    mid_d = float(np.linalg.norm(0.5 * (coords[u] + coords[v]) - centroid)) / 10.0
    return rbf + [sin_d, cos_d, min(mid_d, 3.0)]


@dataclass
class ChiralMolGraph:
    atom_feats: np.ndarray        # (N_a, ATOM_FEAT_DIM_V4)
    edge_feats: np.ndarray        # (N_e, ATOM_FEAT_DIM_V4 + BOND_FEAT_DIM_V4)
    edge_src: np.ndarray          # (N_e,)
    edge_dst: np.ndarray          # (N_e,)
    rev_edge_idx: np.ndarray      # (N_e,)
    shape3d: np.ndarray           # (12,)


def smiles_to_chiral3d_graph(smiles: str, use_chiral_3d: bool = True) -> ChiralMolGraph:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return ChiralMolGraph(
            atom_feats=np.zeros((1, ATOM_FEAT_DIM_V4), dtype=np.float32),
            edge_feats=np.zeros((0, ATOM_FEAT_DIM_V4 + BOND_FEAT_DIM_V4), dtype=np.float32),
            edge_src=np.zeros((0,), dtype=np.int64),
            edge_dst=np.zeros((0,), dtype=np.int64),
            rev_edge_idx=np.zeros((0,), dtype=np.int64),
            shape3d=np.zeros((12,), dtype=np.float32),
        )

    if use_chiral_3d:
        try:
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        except Exception:
            pass
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol)
    except Exception:
        pass
    try:
        contribs = Crippen._GetAtomContribs(mol)
    except Exception:
        contribs = [(0.0, 0.0)] * mol.GetNumAtoms()

    ring_info = mol.GetRingInfo()
    coords = _compute_3d_coords(mol, use_3d=use_chiral_3d)
    shape3d = compute_3d_shape_vec(coords) if use_chiral_3d else np.zeros((12,), dtype=np.float32)

    a_feats = []
    for idx, atom in enumerate(mol.GetAtoms()):
        anum = atom.GetAtomicNum()
        # CIP R/S
        if use_chiral_3d:
            ctag = _one_hot(atom.GetChiralTag(), CHIRAL_TAGS)
            cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
            cip_oh = [1.0 if cip == "R" else 0.0, 1.0 if cip == "S" else 0.0, 1.0 if cip not in ("R", "S") else 0.0]
        else:
            ctag = [1.0, 0.0, 0.0, 0.0]
            cip_oh = [0.0, 0.0, 1.0]

        r_sizes = [
            1.0 if ring_info.IsAtomInRingOfSize(idx, 3) else 0.0,
            1.0 if ring_info.IsAtomInRingOfSize(idx, 4) else 0.0,
            1.0 if ring_info.IsAtomInRingOfSize(idx, 5) else 0.0,
            1.0 if ring_info.IsAtomInRingOfSize(idx, 6) else 0.0,
            1.0 if any(ring_info.IsAtomInRingOfSize(idx, s) for s in (7, 8, 9)) else 0.0,
        ]
        # Basic amine N (key pharmacophore for hERG, ADRB, 5-HT2B!)
        is_basic_n = 0.0
        if anum == 7 and atom.GetHybridization() == Chem.rdchem.HybridizationType.SP3 and not atom.GetIsAromatic():
            # Exclude amides/sulfonamides
            has_ewg = any(
                nb.GetAtomicNum() in (6, 16)
                and any(b.GetBondType() == Chem.rdchem.BondType.DOUBLE and b.GetOtherAtom(nb).GetAtomicNum() == 8 for b in nb.GetBonds())
                for nb in atom.GetNeighbors()
            )
            if not has_ewg:
                is_basic_n = 1.0
        is_acidic_o = 1.0 if (anum == 8 and atom.GetTotalNumHs() > 0 and any(
            nb.GetAtomicNum() in (6, 15, 16)
            and any(b.GetBondType() == Chem.rdchem.BondType.DOUBLE and b.GetOtherAtom(nb).GetAtomicNum() == 8 for b in nb.GetBonds())
            for nb in atom.GetNeighbors()
        )) else 0.0
        is_hbd = 1.0 if (anum in (7, 8, 16) and atom.GetTotalNumHs() > 0) else 0.0
        is_hba = 1.0 if (anum in (7, 8, 9)) else 0.0

        gq = 0.0
        if atom.HasProp("_GasteigerCharge"):
            try:
                v = float(atom.GetProp("_GasteigerCharge"))
                if math.isfinite(v):
                    gq = float(np.clip(v, -1.0, 1.0))
            except Exception:
                gq = 0.0
        logp_c = float(np.clip(contribs[idx][0], -2.0, 2.0)) * 0.5

        feat = (
            _one_hot(anum, ATOM_LIST)
            + _one_hot(atom.GetTotalDegree(), DEGREE_LIST)
            + _one_hot(atom.GetFormalCharge(), CHARGE_LIST)
            + _one_hot(atom.GetHybridization(), HYB_LIST)
            + _one_hot(atom.GetTotalNumHs(), H_LIST)
            + ctag
            + cip_oh
            + r_sizes
            + [
                1.0 if atom.GetIsAromatic() else 0.0,
                1.0 if atom.IsInRing() else 0.0,
                1.0 if anum in (9, 17, 35, 53) else 0.0,
                is_hbd,
                is_hba,
                is_basic_n,
                is_acidic_o,
                gq,
                logp_c,
                atom.GetMass() * 0.01,
            ]
        )
        a_feats.append(feat)

    atom_arr = np.asarray(a_feats, dtype=np.float32)

    e_feats, srcs, dsts, revs = [], [], [], []
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bt = [1.0 if bond.GetBondType() == t else 0.0 for t in BOND_TYPES]
        st = _one_hot(bond.GetStereo(), BOND_STEREOS) if use_chiral_3d else [1.0] + [0.0] * len(BOND_STEREOS)
        g3d = _bond_rbf_and_geom(coords, u, v, mol) if use_chiral_3d else [0.0] * 11
        bf = np.asarray(bt + [1.0 if bond.GetIsConjugated() else 0.0, 1.0 if bond.IsInRing() else 0.0] + st + g3d, dtype=np.float32)

        idx_uv = len(srcs)
        idx_vu = idx_uv + 1
        srcs.extend([u, v])
        dsts.extend([v, u])
        revs.extend([idx_vu, idx_uv])
        e_feats.append(np.concatenate([atom_arr[u], bf]))
        e_feats.append(np.concatenate([atom_arr[v], bf]))

    if len(e_feats) == 0:
        edge_arr = np.zeros((0, ATOM_FEAT_DIM_V4 + BOND_FEAT_DIM_V4), dtype=np.float32)
    else:
        edge_arr = np.asarray(e_feats, dtype=np.float32)

    return ChiralMolGraph(
        atom_feats=atom_arr,
        edge_feats=edge_arr,
        edge_src=np.asarray(srcs, dtype=np.int64),
        edge_dst=np.asarray(dsts, dtype=np.int64),
        rev_edge_idx=np.asarray(revs, dtype=np.int64),
        shape3d=shape3d,
    )


def collate_v4_graphs(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Collate variable-size molecular graphs + padded atom masks for 9-receptor Cross-Attention."""
    atom_list, edge_list, src_list, dst_list, rev_list, batch_idx = [], [], [], [], [], []
    atom_offset = 0
    edge_offset = 0
    max_atoms = max(len(item["graph"].atom_feats) for item in batch)

    for b_i, item in enumerate(batch):
        g: ChiralMolGraph = item["graph"]
        na = len(g.atom_feats)
        ne = len(g.edge_feats)
        atom_list.append(g.atom_feats)
        batch_idx.append(np.full((na,), b_i, dtype=np.int64))
        if ne > 0:
            edge_list.append(g.edge_feats)
            src_list.append(g.edge_src + atom_offset)
            dst_list.append(g.edge_dst + atom_offset)
            rev_list.append(g.rev_edge_idx + edge_offset)
        atom_offset += na
        edge_offset += ne

    out = {
        "atom_feats": torch.from_numpy(np.concatenate(atom_list, axis=0)),
        "edge_feats": torch.from_numpy(np.concatenate(edge_list, axis=0)) if edge_list else torch.zeros((0, ATOM_FEAT_DIM_V4 + BOND_FEAT_DIM_V4), dtype=torch.float32),
        "edge_src": torch.from_numpy(np.concatenate(src_list, axis=0)) if src_list else torch.zeros((0,), dtype=torch.long),
        "edge_dst": torch.from_numpy(np.concatenate(dst_list, axis=0)) if dst_list else torch.zeros((0,), dtype=torch.long),
        "rev_edge_idx": torch.from_numpy(np.concatenate(rev_list, axis=0)) if rev_list else torch.zeros((0,), dtype=torch.long),
        "atom_batch": torch.from_numpy(np.concatenate(batch_idx, axis=0)),
        "num_graphs": torch.tensor(len(batch), dtype=torch.long),
        "max_atoms": torch.tensor(max_atoms, dtype=torch.long),
        "physchem": torch.from_numpy(np.stack([item["physchem"] for item in batch], axis=0).astype(np.float32)),
        "shape3d": torch.from_numpy(np.stack([item["graph"].shape3d for item in batch], axis=0).astype(np.float32)),
    }
    if "fnd_emb" in batch[0] and batch[0]["fnd_emb"] is not None:
        out["fnd_emb"] = torch.from_numpy(np.stack([item["fnd_emb"] for item in batch], axis=0).astype(np.float32))
    if "fp_vec" in batch[0] and batch[0]["fp_vec"] is not None:
        out["fp_vec"] = torch.from_numpy(np.stack([item["fp_vec"] for item in batch], axis=0).astype(np.float32))
    if "y_cls" in batch[0]:
        out["y_cls"] = torch.from_numpy(np.stack([item["y_cls"] for item in batch], axis=0).astype(np.float32))
        out["y_reg"] = torch.from_numpy(np.stack([item["y_reg"] for item in batch], axis=0).astype(np.float32))
    return out


# --- Core Neural Building Blocks ---

class Chiral3DDMPNNEncoder(nn.Module):
    """Chemprop-style weight-tied bond-centered D-MPNN with Chiral/3D-RBF features + Attentive Readout."""

    def __init__(self, hidden_dim: int = 256, depth: int = 3, dropout: float = 0.20):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.w_i = nn.Linear(ATOM_FEAT_DIM_V4 + BOND_FEAT_DIM_V4, hidden_dim)
        self.w_h = nn.Linear(hidden_dim, hidden_dim)
        self.w_o = nn.Linear(ATOM_FEAT_DIM_V4 + hidden_dim, hidden_dim)
        self.norm_e = nn.LayerNorm(hidden_dim)
        self.norm_a = nn.LayerNorm(hidden_dim)
        self.attn_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        atom_x = batch["atom_feats"]
        edge_x = batch["edge_feats"]
        src = batch["edge_src"]
        dst = batch["edge_dst"]
        rev = batch["rev_edge_idx"]
        atom_batch = batch["atom_batch"]
        bsz = int(batch["num_graphs"].item())
        n_atoms = atom_x.size(0)

        if edge_x.size(0) > 0:
            h0 = F.silu(self.w_i(edge_x))
            h = h0
            for _ in range(self.depth - 1):
                agg = torch.zeros((n_atoms, self.hidden_dim), device=atom_x.device, dtype=h.dtype)
                agg.index_add_(0, dst, h)
                m = agg[src] - h[rev]
                h = self.dropout(self.norm_e(F.silu(h0 + self.w_h(m))))
            atom_in = torch.zeros((n_atoms, self.hidden_dim), device=atom_x.device, dtype=h.dtype)
            atom_in.index_add_(0, dst, h)
        else:
            atom_in = torch.zeros((n_atoms, self.hidden_dim), device=atom_x.device, dtype=atom_x.dtype)

        atom_h = self.dropout(self.norm_a(F.silu(self.w_o(torch.cat([atom_x, atom_in], dim=-1)))))  # (N_a, H)

        # Segment-wise attentive pooling + mean pooling (always in float32 to prevent FP16 AMP overflow)
        logits = self.attn_gate(atom_h).squeeze(-1).float()  # (N_a,)
        max_per_g = torch.full((bsz,), -1e9, device=atom_h.device, dtype=torch.float32)
        max_per_g.scatter_reduce_(0, atom_batch, logits, reduce="amax", include_self=True)
        exp_l = torch.exp((logits - max_per_g[atom_batch]).clamp(-20.0, 20.0))
        denom = torch.zeros((bsz,), device=atom_h.device, dtype=torch.float32)
        denom.index_add_(0, atom_batch, exp_l)
        attn_w = (exp_l / denom[atom_batch].clamp(min=1e-8)).to(atom_h.dtype)

        mol_attn = torch.zeros((bsz, self.hidden_dim), device=atom_h.device, dtype=atom_h.dtype)
        mol_attn.index_add_(0, atom_batch, atom_h * attn_w.unsqueeze(-1))

        counts = torch.zeros((bsz,), device=atom_h.device, dtype=atom_h.dtype)
        counts.index_add_(0, atom_batch, torch.ones_like(attn_w))
        mol_mean = torch.zeros((bsz, self.hidden_dim), device=atom_h.device, dtype=atom_h.dtype)
        mol_mean.index_add_(0, atom_batch, atom_h)
        mol_mean = mol_mean / counts.clamp(min=1.0).unsqueeze(-1)

        mol_h = 0.5 * (mol_attn + mol_mean)
        return mol_h, atom_h, attn_w


class TaskConditionedSparseMoE(nn.Module):
    """Hierarchical Task-Conditioned Top-2 Sparse MoE with Switch Load-Balancing Aux Loss."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, n_tasks: int = 19, n_experts: int = 8, top_k: int = 2, dropout: float = 0.15):
        super().__init__()
        self.n_tasks = n_tasks
        self.n_experts = n_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim

        self.task_emb = nn.Embedding(n_tasks, 64)
        self.router = nn.Sequential(
            nn.Linear(in_dim + 64, 128),
            nn.SiLU(),
            nn.Linear(128, n_experts),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            for _ in range(n_experts)
        ])

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z: (B, in_dim) shared fused molecular representation
        Returns:
            task_repr: (B, n_tasks, hidden_dim)
            aux_bal_loss: scalar Switch-Transformer load-balancing loss
            gate_probs_mean: (n_tasks, n_experts) routing probability matrix for interpretability
        """
        bsz = z.size(0)
        # Compute all expert outputs once: (B, E, H)
        exp_outs = torch.stack([exp(z) for exp in self.experts], dim=1)  # (B, E, H)

        # Build [z || e_t] for all B x T pairs: (B, T, in_dim + 64)
        z_exp = z.unsqueeze(1).expand(bsz, self.n_tasks, -1)
        t_emb = self.task_emb.weight.unsqueeze(0).expand(bsz, self.n_tasks, -1)
        r_logits = self.router(torch.cat([z_exp, t_emb], dim=-1))  # (B, T, E)

        if self.training:
            r_logits = r_logits + 0.08 * torch.randn_like(r_logits)

        probs = F.softmax(r_logits.float(), dim=-1)  # (B, T, E) in float32 for AMP stability

        # Top-2 Sparse Gating with Straight-Through renormalization
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (B, T, K)
        sparse_w = torch.zeros_like(probs)
        sparse_w.scatter_(-1, top_idx, top_vals)
        sparse_w = (sparse_w / sparse_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)).to(exp_outs.dtype)

        # Weighted combination: (B, T, E) @ (B, E, H) -> (B, T, H)
        task_repr = torch.bmm(sparse_w, exp_outs)

        # Switch-Transformer load-balancing loss across experts: E * sum_e (f_e * P_e)
        top1_idx = top_idx[..., 0]  # (B, T)
        one_hot_top1 = F.one_hot(top1_idx, num_classes=self.n_experts).float()
        f_e = one_hot_top1.mean(dim=(0, 1))  # fraction of tokens routed to expert e
        p_e = probs.mean(dim=(0, 1))         # mean router probability for expert e
        aux_bal_loss = self.n_experts * torch.sum(f_e * p_e)

        return task_repr, aux_bal_loss, probs.detach().mean(dim=0)


class ReceptorPocketCrossAttention(nn.Module):
    """Ligand Atom <-> Static ESM-2 Binding-Pocket Residue Cross-Attention for 9 Human Receptors."""

    def __init__(self, atom_dim: int, pocket_in_dim: int, out_dim: int, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.pocket_proj = nn.Sequential(
            nn.Linear(pocket_in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.atom_proj = nn.Linear(atom_dim, out_dim)
        self.xattn = nn.MultiheadAttention(embed_dim=out_dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(out_dim)
        self.gate = nn.Parameter(torch.full((9,), 0.25))  # learnable residual scale per receptor

    def forward(
        self,
        atom_h: torch.Tensor,
        atom_batch: torch.Tensor,
        bsz: int,
        pocket_feats: torch.Tensor,  # (9, P, D_p)
        pocket_mask: torch.Tensor,   # (9, P) True = valid residue
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """
        Returns:
            rec_ctx: (B, 9, out_dim) receptor-pocket interaction vectors
            attn_maps: optional dict mapping rec_idx -> (B, P) residue attention weights
        """
        device = atom_h.device
        # Pack variable-length ligand atom tokens into padded (B, L_max, D)
        counts = torch.bincount(atom_batch, minlength=bsz)
        l_max = int(counts.max().item())
        a_proj = self.atom_proj(atom_h)  # (N_a, D)
        d = a_proj.size(-1)

        padded_atoms = torch.zeros((bsz, l_max, d), device=device, dtype=a_proj.dtype)
        atom_valid_mask = torch.zeros((bsz, l_max), device=device, dtype=torch.bool)
        # Fast vectorized scatter
        start = 0
        for b in range(bsz):
            cnt = int(counts[b].item())
            if cnt > 0:
                padded_atoms[b, :cnt] = a_proj[start:start + cnt]
                atom_valid_mask[b, :cnt] = True
            start += cnt

        p_proj = self.pocket_proj(pocket_feats)  # (9, P, D)
        rec_vecs = []
        attn_maps: Dict[int, torch.Tensor] = {}

        for r_idx in range(9):
            kv = p_proj[r_idx].unsqueeze(0).expand(bsz, -1, -1)  # (B, P, D)
            k_pad_mask = (~pocket_mask[r_idx]).unsqueeze(0).expand(bsz, -1)  # True = ignore
            out_a, attn_w = self.xattn(
                query=padded_atoms,
                key=kv,
                value=kv,
                key_padding_mask=k_pad_mask,
                need_weights=True,
                average_attn_weights=True,
            )  # out_a: (B, L_max, D), attn_w: (B, L_max, P)
            # Mask-pool over valid ligand atoms
            m_f = atom_valid_mask.float().unsqueeze(-1)
            pooled = (out_a * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
            rec_vecs.append(self.norm(pooled) * torch.tanh(self.gate[r_idx]))
            # Mean residue attention across ligand atoms: (B, P)
            res_attn = (attn_w * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
            attn_maps[r_idx] = res_attn.detach()

        return torch.stack(rec_vecs, dim=1), attn_maps  # (B, 9, D)


class CardioExposomeV4Net(nn.Module):
    """Full CardioExposome v4.0 Multi-Scale Architecture with Modular Ablation Switches."""

    def __init__(
        self,
        physchem_dim: int = 24,
        fnd_emb_dim: int = 0,
        fp_dim: int = 0,
        pocket_in_dim: int = 0,
        hidden_dim: int = 256,
        n_experts: int = 8,
        dropout: float = 0.25,
        use_sparse_moe: bool = True,
        use_kendall: bool = True,
        use_tobit: bool = True,
        use_chiral_3d: bool = True,
        use_foundation_emb: bool = False,
        use_aop_cascade: bool = True,
        use_pocket_xattn: bool = False,
        censor_bounds: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.n_tasks = 19
        self.n_reg = 18
        self.hidden_dim = hidden_dim
        self.use_sparse_moe = use_sparse_moe
        self.use_kendall = use_kendall
        self.use_tobit = use_tobit
        self.use_chiral_3d = use_chiral_3d
        self.use_foundation_emb = use_foundation_emb and (fnd_emb_dim > 0)
        self.use_fp_stream = use_chiral_3d and (fp_dim > 0)
        self.use_aop_cascade = use_aop_cascade
        self.use_pocket_xattn = use_pocket_xattn and (pocket_in_dim > 0)

        c_b = DEFAULT_CENSOR_BOUNDS_18 if censor_bounds is None else list(censor_bounds)
        self.register_buffer("censor_bounds", torch.tensor(c_b, dtype=torch.float32))

        # 1. Graph Encoder (Chemprop weight-tied Chiral 3D-RBF D-MPNN++)
        self.graph_enc = Chiral3DDMPNNEncoder(hidden_dim=hidden_dim, depth=3, dropout=dropout)

        # 2. Global Physchem (+ 12-d 3D Shape) Stream
        phys_in = physchem_dim + (12 if use_chiral_3d else 0)
        self.phys_enc = nn.Sequential(
            nn.Linear(phys_in, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        # 3. Optional Pretrained Foundation Embedding Stream + Chiral Substructure FP Stream (Quad-Modal Fusion)
        n_modals = 2
        if self.use_foundation_emb:
            n_modals += 1
            self.fnd_enc = nn.Sequential(
                nn.Linear(fnd_emb_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
        if self.use_fp_stream:
            n_modals += 1
            self.fp_enc = nn.Sequential(
                nn.Dropout(0.40),
                nn.Linear(fp_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(0.35),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )

        self.modal_gate = nn.Sequential(
            nn.Linear(hidden_dim * n_modals, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_modals),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(hidden_dim * n_modals, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )

        # 4. Hierarchical Task-Conditioned Top-2 Sparse MoE (or v3-style static shared tower for ablation)
        if self.use_sparse_moe:
            self.moe = TaskConditionedSparseMoE(
                in_dim=hidden_dim, hidden_dim=hidden_dim, n_tasks=self.n_tasks, n_experts=n_experts, top_k=2, dropout=dropout
            )
        else:
            # Static 4-layer residual towers (v3.1 baseline ablation control)
            self.static_towers = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                )
                for _ in range(4)
            ])

        # 5. Optional 9-Receptor Static ESM-2 Binding-Pocket Cross-Attention
        if self.use_pocket_xattn:
            self.pocket_xattn = ReceptorPocketCrossAttention(
                atom_dim=hidden_dim, pocket_in_dim=pocket_in_dim, out_dim=hidden_dim, n_heads=4, dropout=dropout
            )

        # 6. Per-Task Classification & Heteroscedastic Tobit Regression Heads
        self.cls_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(self.n_tasks)])
        # Each quantitative axis outputs [mu_raw, log_sigma] initialized near physiological potency center (c_t + 0.8)
        self.reg_heads = nn.ModuleList([nn.Linear(hidden_dim, 2) for _ in range(self.n_reg)])
        for t in range(self.n_reg):
            nn.init.constant_(self.reg_heads[t].bias[0], 0.0)
            nn.init.constant_(self.reg_heads[t].bias[1], -0.4)  # initial sigma ~ 0.67 log10

        # 7. Biologically Guided AOP Cross-Scale Cascade (Layer 1+3 -> hiPSC-CM, Zebrafish, DICTrank)
        if self.use_aop_cascade:
            n_up = len(AOP_UPSTREAM_IDX)  # 13 upstream mechanistic axes
            # Upstream bio-fingerprint: [13 probs, 13 mu, 13 sigma] = 39 + pooled upstream latent (H)
            self.aop_biofp_proj = nn.Sequential(
                nn.Linear(n_up * 3 + hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.aop_down_gates = nn.ModuleDict({
                str(t_idx): nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.Sigmoid(),
                )
                for t_idx in AOP_DOWNSTREAM_IDX
            })
            # Explainable linear AOP attribution head for each downstream phenotypic/clinical axis
            self.aop_down_cls_delta = nn.ModuleDict({
                str(t_idx): nn.Linear(hidden_dim, 1) for t_idx in AOP_DOWNSTREAM_IDX
            })
            self.aop_down_reg_delta = nn.ModuleDict({
                str(t_idx): nn.Linear(hidden_dim, 2) for t_idx in AOP_DOWNSTREAM_IDX if t_idx < self.n_reg
            })

        # 8. Kendall Homoscedastic Uncertainty Weighting Parameters
        if self.use_kendall:
            self.log_var_cls = nn.Parameter(torch.zeros(self.n_tasks))
            self.log_var_reg = nn.Parameter(torch.zeros(self.n_reg))

    def _task_layer_id(self, t_idx: int) -> int:
        if t_idx <= 3:
            return 0
        if t_idx <= 7:
            return 1
        if t_idx <= 16:
            return 2
        return 3

    def encode_shared(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute fused Quad-Modal molecular latent z (B, H) and atom tokens atom_h (N_a, H)."""
        g_h, atom_h, _ = self.graph_enc(batch)
        p_in = torch.cat([batch["physchem"], batch["shape3d"]], dim=-1) if self.use_chiral_3d else batch["physchem"]
        p_h = self.phys_enc(p_in)

        streams = [g_h, p_h]
        if self.use_foundation_emb:
            streams.append(self.fnd_enc(batch["fnd_emb"]))
        if self.use_fp_stream:
            streams.append(self.fp_enc(batch["fp_vec"]))

        cat = torch.cat(streams, dim=-1)
        w = F.softmax(self.modal_gate(cat).float(), dim=-1).to(cat.dtype)
        weighted = [streams[i] * w[:, i:i + 1] for i in range(len(streams))]
        fused = self.fusion_proj(torch.cat(weighted, dim=-1))
        return fused, atom_h

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        pocket_feats: Optional[torch.Tensor] = None,
        pocket_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = int(batch["num_graphs"].item())
        z_shared, atom_h = self.encode_shared(batch)

        # Task-specific representations (B, 19, H) with clean residual connection from z_shared
        if self.use_sparse_moe:
            moe_out, aux_bal_loss, route_matrix = self.moe(z_shared)
            task_repr = z_shared.unsqueeze(1) + moe_out
        else:
            layer_outs = [z_shared + tw(z_shared) for tw in self.static_towers]
            task_repr = torch.stack([layer_outs[self._task_layer_id(t)] for t in range(self.n_tasks)], dim=1)
            aux_bal_loss = z_shared.sum() * 0.0
            route_matrix = None

        # Inject 9-Receptor ESM-2 Binding-Pocket Cross-Attention into the 9 receptor axes
        pocket_attn_maps = None
        if self.use_pocket_xattn and pocket_feats is not None and pocket_mask is not None:
            rec_ctx, pocket_attn_maps = self.pocket_xattn(
                atom_h=atom_h,
                atom_batch=batch["atom_batch"],
                bsz=bsz,
                pocket_feats=pocket_feats,
                pocket_mask=pocket_mask,
            )  # (B, 9, H)
            task_repr = task_repr.clone()
            for r_idx, ax_name in enumerate(POCKET_AXIS_NAMES):
                t_idx = POCKET_AXIS_TO_TASK_IDX[ax_name]
                task_repr[:, t_idx, :] = task_repr[:, t_idx, :] + rec_ctx[:, r_idx, :]

        # Base predictions across all 19 tasks
        cls_logits_list = [self.cls_heads[t](task_repr[:, t, :]).squeeze(-1) for t in range(self.n_tasks)]
        reg_raw_list = [self.reg_heads[t](task_repr[:, t, :]) for t in range(self.n_reg)]

        cls_logits = torch.stack(cls_logits_list, dim=1)  # (B, 19)
        reg_raw = torch.stack(reg_raw_list, dim=1)        # (B, 18, 2)
        # Anchor latent potency physically to [c_t - 1.5, 11.2] centered at c_t + 1.0 (prevents sparse-prevalence Tobit collapse!)
        mu_lo = (self.censor_bounds - 1.5).unsqueeze(0)
        mu_hi = torch.full_like(mu_lo, 11.2)
        reg_mu = mu_lo + (mu_hi - mu_lo) * torch.sigmoid(reg_raw[..., 0] * 0.5)
        reg_log_sigma = reg_raw[..., 1].clamp(-1.6, 0.8)  # sigma in [0.20, 2.23]
        reg_sigma = torch.exp(reg_log_sigma)

        # Biologically Guided AOP Cross-Scale Cascade (Detached upstream -> downstream phenotypic/clinical)
        if self.use_aop_cascade:
            up_probs = torch.sigmoid(cls_logits[:, AOP_UPSTREAM_IDX]).detach()
            up_mu = reg_mu[:, AOP_UPSTREAM_IDX].detach()
            up_sig = reg_sigma[:, AOP_UPSTREAM_IDX].detach()
            up_lat = task_repr[:, AOP_UPSTREAM_IDX, :].mean(dim=1).detach()  # (B, H)

            aop_vec = self.aop_biofp_proj(torch.cat([up_probs, up_mu, up_sig, up_lat], dim=-1))  # (B, H)
            cls_logits = cls_logits.clone()
            reg_mu = reg_mu.clone()
            reg_log_sigma = reg_log_sigma.clone()

            for t_idx in AOP_DOWNSTREAM_IDX:
                t_key = str(t_idx)
                t_h = task_repr[:, t_idx, :]
                gate = self.aop_down_gates[t_key](torch.cat([t_h, aop_vec], dim=-1))
                fused_down = gate * aop_vec
                cls_logits[:, t_idx] = cls_logits[:, t_idx] + self.aop_down_cls_delta[t_key](fused_down).squeeze(-1)
                if t_idx < self.n_reg:
                    d_reg = self.aop_down_reg_delta[t_key](fused_down)
                    reg_mu[:, t_idx] = reg_mu[:, t_idx] + d_reg[:, 0]
                    reg_log_sigma[:, t_idx] = (reg_log_sigma[:, t_idx] + 0.3 * d_reg[:, 1]).clamp(-1.9, 1.1)

            reg_sigma = torch.exp(reg_log_sigma)

        return {
            "cls_logits": cls_logits,
            "reg_mu": reg_mu,
            "reg_sigma": reg_sigma,
            "reg_log_sigma": reg_log_sigma,
            "z_shared": z_shared,
            "aux_bal_loss": aux_bal_loss,
            "route_matrix": route_matrix,
            "pocket_attn_maps": pocket_attn_maps,
        }


# --- Loss Functions: Heteroscedastic Tobit NLL, Kendall Uncertainty, Deep CORAL ---

def compute_tobit_loss_per_task(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    log_sigma: torch.Tensor,
    y_cls: torch.Tensor,
    y_reg: torch.Tensor,
    censor_bounds: torch.Tensor,
    use_tobit: bool = True,
    cens_balance: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-task (18,) regression loss:
    - If use_tobit=True: Prevalence-balanced Heteroscedastic Gaussian NLL on observed actives
      + physically bounded exact log_ndtr right-censored (in AC50 / left-censored in pAC50) NLL on inactives.
      Crucial sparse-prevalence fix: censored loss is active ONLY when a task's batch also observes actives OR
      when inactive predictions exceed c_t (preventing 95%-inactive ToxCast batches from dragging active mu downward!).
    - If use_tobit=False: Active-Only Huber loss (v3.1 baseline control).
    """
    mu = mu.float()
    sigma = sigma.float()
    log_sigma = log_sigma.float()
    censor_bounds = censor_bounds.float()
    n_reg = mu.size(1)
    y_c = y_cls[:, :n_reg]
    act_mask = ~torch.isnan(y_reg)
    cens_mask = (y_c == 0.0) & (~act_mask)

    losses = []
    valid_tasks = []
    for t in range(n_reg):
        am = act_mask[:, t]
        cm = cens_mask[:, t]
        if not use_tobit:
            if am.any():
                l_act = F.huber_loss(mu[am, t], y_reg[am, t], delta=0.5, reduction="mean")
                losses.append(l_act)
                valid_tasks.append(1.0)
            else:
                losses.append(mu[:, t].sum() * 0.0)
                valid_tasks.append(0.0)
            continue

        loss_t = mu[:, t].sum() * 0.0
        has_any = False
        if am.any():
            resid = (y_reg[am, t] - mu[am, t]) / sigma[am, t]
            nll_act = 0.5 * torch.clamp(resid * resid, max=25.0) + log_sigma[am, t] + 0.5 * math.log(2.0 * math.pi)
            # Strong Huber anchor + heteroscedastic NLL ensures sharp active R2 while calibrating sigma!
            l_act = 0.45 * nll_act.mean() + 1.0 * F.huber_loss(mu[am, t], y_reg[am, t], delta=0.5, reduction="mean")
            loss_t = loss_t + l_act
            has_any = True
        if cm.any():
            # Only penalize censored inactives whose predicted potency drifts above (c_t - 0.15)
            # so sparse 3%-prevalence ToxCast axes NEVER get dragged below active range!
            mu_c = mu[cm, t]
            sig_c = sigma[cm, t]
            z_cens = (censor_bounds[t] - mu_c) / sig_c
            nll_cens = -torch.special.log_ndtr(z_cens.clamp(min=-15.0, max=15.0))
            # Margin gate: zero downward force once mu_c is already safely below c_t - 0.35
            above_margin = (mu_c > (censor_bounds[t] - 0.35)).float()
            w_c = cens_balance if am.any() else (cens_balance * 0.25)
            loss_t = loss_t + w_c * (nll_cens * above_margin).mean()
            if am.any() or above_margin.sum() > 0:
                has_any = True
        losses.append(loss_t)
        valid_tasks.append(1.0 if has_any else 0.0)

    return torch.stack(losses), torch.tensor(valid_tasks, device=mu.device, dtype=mu.dtype)


def compute_cls_loss_per_task(
    logits: torch.Tensor, y_cls: torch.Tensor, pos_weights: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute masked BCE loss per task (19,) AND effective sample counts (19,) to prevent 1-sample gradient explosion."""
    logits = logits.float()
    n_tasks = logits.size(1)
    losses, counts = [], []
    for t in range(n_tasks):
        m = ~torch.isnan(y_cls[:, t])
        cnt = float(m.sum().item())
        if cnt > 0:
            pw = pos_weights[t] if pos_weights is not None else None
            lt = F.binary_cross_entropy_with_logits(logits[m, t], y_cls[m, t], pos_weight=pw, reduction="mean")
            losses.append(lt)
            counts.append(cnt)
        else:
            losses.append(logits[:, t].sum() * 0.0)
            counts.append(0.0)
    return torch.stack(losses), torch.tensor(counts, device=logits.device, dtype=logits.dtype)


def compute_deep_coral_loss(z_source: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    """Deep CORAL second-order covariance + first-order mean alignment loss between Drug & Env latent spaces."""
    z_source = z_source.float()
    z_target = z_target.float()
    ns = z_source.size(0)
    nt = z_target.size(0)
    d = z_source.size(1)
    if ns < 4 or nt < 4:
        return z_source.sum() * 0.0

    ms = z_source.mean(dim=0, keepdim=True)
    mt = z_target.mean(dim=0, keepdim=True)
    zs_c = z_source - ms
    zt_c = z_target - mt
    cs = (zs_c.T @ zs_c) / float(ns - 1)
    ct = (zt_c.T @ zt_c) / float(nt - 1)

    cov_loss = torch.sum((cs - ct) ** 2) / (4.0 * d * d)
    mean_loss = torch.mean((ms - mt) ** 2)
    return cov_loss + 0.1 * mean_loss


def compute_v4_total_loss(
    model: CardioExposomeV4Net,
    out: Dict[str, torch.Tensor],
    y_cls: torch.Tensor,
    y_reg: torch.Tensor,
    pos_weights: Optional[torch.Tensor] = None,
    z_env_unlabeled: Optional[torch.Tensor] = None,
    lambda_bal: float = 0.015,
    lambda_coral: float = 0.05,
    coral_scale: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Total v4.0 objective combining Kendall-weighted BCE + Heteroscedastic Tobit + MoE Balance + Deep CORAL."""
    cls_losses, cls_counts = compute_cls_loss_per_task(out["cls_logits"], y_cls, pos_weights=pos_weights)
    reg_losses, reg_valid = compute_tobit_loss_per_task(
        mu=out["reg_mu"],
        sigma=out["reg_sigma"],
        log_sigma=out["reg_log_sigma"],
        y_cls=y_cls,
        y_reg=y_reg,
        censor_bounds=model.censor_bounds,
        use_tobit=model.use_tobit,
    )

    # Sample-count-aware task weights (n_t^0.75) prevent 1-sample sparse tasks from exploding gradients 120x!
    cls_eff_w = torch.pow(cls_counts, 0.75)
    cls_mask = (cls_counts > 0).float()

    # For regression, also weight by active sample count^0.5 so sparse axes stay smooth
    act_counts = (~torch.isnan(y_reg)).float().sum(dim=0)
    reg_eff_w = torch.where(act_counts > 0, torch.pow(act_counts, 0.5), 0.15 * reg_valid)

    if model.use_kendall:
        lv_c = model.log_var_cls.clamp(-2.0, 2.0)
        lv_r = model.log_var_reg.clamp(-2.0, 2.0)
        w_cls = (0.5 * torch.exp(-lv_c) * cls_losses + 0.5 * lv_c) * cls_eff_w
        w_reg = (0.5 * torch.exp(-lv_r) * reg_losses + 0.5 * lv_r) * reg_eff_w
        loss_cls = w_cls.sum() / cls_eff_w.sum().clamp(min=1e-6)
        loss_reg = w_reg.sum() / reg_eff_w.sum().clamp(min=1e-6)
        loss_main = loss_cls + 0.60 * loss_reg + 2.0
    else:
        # Exact sample-weighted BCE (matches v3.1 _masked_bce_loss!)
        loss_cls = (cls_losses * cls_counts).sum() / cls_counts.sum().clamp(min=1.0)
        loss_reg = (reg_losses * reg_eff_w).sum() / reg_eff_w.sum().clamp(min=1e-6)
        loss_main = loss_cls + 0.50 * loss_reg

    loss_bal = lambda_bal * out["aux_bal_loss"]
    if z_env_unlabeled is not None and coral_scale > 0.0:
        loss_coral = (lambda_coral * coral_scale) * compute_deep_coral_loss(out["z_shared"], z_env_unlabeled)
    else:
        loss_coral = loss_main * 0.0

    total = loss_main + loss_bal + loss_coral
    return {
        "total": total,
        "cls": loss_cls.detach(),
        "reg": loss_reg.detach(),
        "bal": loss_bal.detach(),
        "coral": loss_coral.detach(),
    }
