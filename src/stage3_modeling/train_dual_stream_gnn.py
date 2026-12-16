"""Hybrid Dual-Stream Decoupled Multi-Task D-MPNN + Global Physchem Network (RTX 4090 GPU-Ready).

Architecture highlights (Option B Step 1 / Figure 1):
1. Stream 1 (Graph D-MPNN): Authentic bond-centered directed message passing excluding reverse-edge
   backtracking (`h_{w->u}` summed over `w != v`), followed by Attentive Atom Readout that exposes
   atom-level attribution weights for Stage 2 substructure interpretability.
2. Stream 2 (Global Physchem MLP): 24 standardized global RDKit descriptors capturing hydrophobicity,
   halogenation/PFAS character, and non-specific membrane perturbation.
3. 4-Layer Decoupled Task Towers: Separate layer adapters for `electrophysiology`,
   `cardiomyocyte_injury`, `vascular_systemic`, and `in_vivo_clinical` to mitigate Drug->Env
   negative transfer.
4. Decoupled Masked Losses: Masked BCEWithLogitsLoss (classification) + Masked HuberLoss (regression).
5. Deep Ensemble + Locally-Weighted Split Conformal Prediction calibrated on validation split.
"""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from src.stage3_modeling.conformal import MondrianConformalClassifier, SplitConformalRegressor
from src.stage3_modeling.featurizers import LeakageFreePhyschemScaler, compute_global_physchem
from src.stage3_modeling.train_baseline import apply_censored_inactive_floor
from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)

# --- Molecular Graph Featurization ---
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
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

ATOM_FEAT_DIM = (len(ATOM_LIST) + 1) + (len(DEGREE_LIST) + 1) + (len(CHARGE_LIST) + 1) + (len(HYB_LIST) + 1) + (len(H_LIST) + 1) + 4
BOND_FEAT_DIM = len(BOND_TYPES) + 3


def _one_hot(val, choices) -> List[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(val)
    except ValueError:
        idx = len(choices)
    vec[idx] = 1.0
    return vec


def _atom_features(atom: Chem.Atom) -> List[float]:
    return (
        _one_hot(atom.GetAtomicNum(), ATOM_LIST)
        + _one_hot(atom.GetTotalDegree(), DEGREE_LIST)
        + _one_hot(atom.GetFormalCharge(), CHARGE_LIST)
        + _one_hot(atom.GetHybridization(), HYB_LIST)
        + _one_hot(atom.GetTotalNumHs(), H_LIST)
        + [
            1.0 if atom.GetIsAromatic() else 0.0,
            1.0 if atom.IsInRing() else 0.0,
            1.0 if atom.GetAtomicNum() in {9, 17, 35, 53} else 0.0,
            atom.GetMass() * 0.01,
        ]
    )


def _bond_features(bond: Chem.Bond) -> List[float]:
    bt = [1.0 if bond.GetBondType() == t else 0.0 for t in BOND_TYPES]
    return bt + [
        1.0 if bond.GetIsConjugated() else 0.0,
        1.0 if bond.IsInRing() else 0.0,
        1.0 if bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE else 0.0,
    ]


@dataclass
class MolGraph:
    atom_feats: np.ndarray        # (N_a, F_a)
    edge_feats: np.ndarray        # (N_e, F_a + F_b) directed bond features [x_u || e_uv]
    edge_src: np.ndarray          # (N_e,)
    edge_dst: np.ndarray          # (N_e,)
    rev_edge_idx: np.ndarray      # (N_e,) index of reverse edge (v->u)


def smiles_to_mol_graph(smiles: str) -> MolGraph:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        # Fallback single dummy node
        return MolGraph(
            atom_feats=np.zeros((1, ATOM_FEAT_DIM), dtype=np.float32),
            edge_feats=np.zeros((0, ATOM_FEAT_DIM + BOND_FEAT_DIM), dtype=np.float32),
            edge_src=np.zeros((0,), dtype=np.int64),
            edge_dst=np.zeros((0,), dtype=np.int64),
            rev_edge_idx=np.zeros((0,), dtype=np.int64),
        )

    a_feats = np.asarray([_atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    e_feats: List[np.ndarray] = []
    e_src: List[int] = []
    e_dst: List[int] = []
    rev_idx: List[int] = []

    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bf = np.asarray(_bond_features(bond), dtype=np.float32)
        idx_uv = len(e_src)
        idx_vu = idx_uv + 1
        # u -> v
        e_src.append(u)
        e_dst.append(v)
        e_feats.append(np.concatenate([a_feats[u], bf]))
        rev_idx.append(idx_vu)
        # v -> u
        e_src.append(v)
        e_dst.append(u)
        e_feats.append(np.concatenate([a_feats[v], bf]))
        rev_idx.append(idx_uv)

    if len(e_src) == 0:
        e_feats_arr = np.zeros((0, ATOM_FEAT_DIM + BOND_FEAT_DIM), dtype=np.float32)
    else:
        e_feats_arr = np.stack(e_feats, axis=0)

    return MolGraph(
        atom_feats=a_feats,
        edge_feats=e_feats_arr,
        edge_src=np.asarray(e_src, dtype=np.int64),
        edge_dst=np.asarray(e_dst, dtype=np.int64),
        rev_edge_idx=np.asarray(rev_idx, dtype=np.int64),
    )


class CardiotoxGraphDataset(Dataset):
    def __init__(
        self,
        smiles: Sequence[str],
        physchem: np.ndarray,
        y_reg: Optional[np.ndarray] = None,
        y_cls: Optional[np.ndarray] = None,
    ) -> None:
        self.graphs = [smiles_to_mol_graph(s) for s in smiles]
        self.physchem = physchem.astype(np.float32)
        self.y_reg = y_reg.astype(np.float32) if y_reg is not None else None
        self.y_cls = y_cls.astype(np.float32) if y_cls is not None else None

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int):
        return (
            self.graphs[idx],
            self.physchem[idx],
            self.y_reg[idx] if self.y_reg is not None else None,
            self.y_cls[idx] if self.y_cls is not None else None,
        )


def collate_mol_graphs(batch):
    atom_feats_list, edge_feats_list = [], []
    edge_src_list, edge_dst_list, rev_idx_list = [], [], []
    atom_batch_idx = []
    physchem_list, y_reg_list, y_cls_list = [], [], []

    atom_offset = 0
    edge_offset = 0

    for b_idx, (g, phys, yr, yc) in enumerate(batch):
        n_a = g.atom_feats.shape[0]
        n_e = g.edge_feats.shape[0]
        atom_feats_list.append(g.atom_feats)
        atom_batch_idx.append(np.full(n_a, b_idx, dtype=np.int64))
        if n_e > 0:
            edge_feats_list.append(g.edge_feats)
            edge_src_list.append(g.edge_src + atom_offset)
            edge_dst_list.append(g.edge_dst + atom_offset)
            rev_idx_list.append(g.rev_edge_idx + edge_offset)
        atom_offset += n_a
        edge_offset += n_e
        physchem_list.append(phys)
        if yr is not None:
            y_reg_list.append(yr)
        if yc is not None:
            y_cls_list.append(yc)

    out = {
        "atom_feats": torch.from_numpy(np.concatenate(atom_feats_list, axis=0)),
        "atom_batch": torch.from_numpy(np.concatenate(atom_batch_idx, axis=0)),
        "edge_feats": torch.from_numpy(
            np.concatenate(edge_feats_list, axis=0)
            if edge_feats_list
            else np.zeros((0, ATOM_FEAT_DIM + BOND_FEAT_DIM), dtype=np.float32)
        ),
        "edge_src": torch.from_numpy(
            np.concatenate(edge_src_list, axis=0) if edge_src_list else np.zeros((0,), dtype=np.int64)
        ),
        "edge_dst": torch.from_numpy(
            np.concatenate(edge_dst_list, axis=0) if edge_dst_list else np.zeros((0,), dtype=np.int64)
        ),
        "rev_edge_idx": torch.from_numpy(
            np.concatenate(rev_idx_list, axis=0) if rev_idx_list else np.zeros((0,), dtype=np.int64)
        ),
        "physchem": torch.from_numpy(np.stack(physchem_list, axis=0)),
        "batch_size": len(batch),
    }
    if y_reg_list:
        out["y_reg"] = torch.from_numpy(np.stack(y_reg_list, axis=0))
    if y_cls_list:
        out["y_cls"] = torch.from_numpy(np.stack(y_cls_list, axis=0))
    return out


# --- Model Architecture ---
class DMPNNEncoder(nn.Module):
    """Directed Message Passing Neural Network encoder with Attentive Atom Readout."""

    def __init__(
        self,
        atom_dim: int = ATOM_FEAT_DIM,
        bond_dim: int = BOND_FEAT_DIM,
        hidden_dim: int = 256,
        depth: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.w_i = nn.Linear(atom_dim + bond_dim, hidden_dim)
        self.w_h = nn.Linear(hidden_dim, hidden_dim)
        self.w_o = nn.Linear(atom_dim + hidden_dim, hidden_dim)
        self.norm_e = nn.LayerNorm(hidden_dim)
        self.norm_a = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        # Attentive readout for Figure 2 atom-level substructure attribution
        self.att_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        atom_feats: torch.Tensor,
        atom_batch: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        rev_edge_idx: torch.Tensor,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_atoms = atom_feats.size(0)
        device = atom_feats.device
        dtype = atom_feats.dtype

        if edge_feats.size(0) > 0:
            h0 = F.silu(self.w_i(edge_feats))
            h = h0
            for _ in range(self.depth - 1):
                # Sum all incoming edge messages to each atom u: agg[u] = sum_{w->u} h_{w->u}
                agg_atom = torch.zeros((n_atoms, self.hidden_dim), device=device, dtype=h.dtype)
                agg_atom.index_add_(0, edge_dst, h)
                # For edge (u->v), message is agg_atom[u] - h_{v->u} (no backtracking!)
                m_uv = agg_atom[edge_src] - h[rev_edge_idx]
                h = self.dropout(self.norm_e(F.silu(h0 + self.w_h(m_uv))))

            # Aggregate final incoming bond states to each atom
            atom_msg = torch.zeros((n_atoms, self.hidden_dim), device=device, dtype=h.dtype)
            atom_msg.index_add_(0, edge_dst, h)
        else:
            atom_msg = torch.zeros((n_atoms, self.hidden_dim), device=device, dtype=dtype)

        atom_h = self.dropout(self.norm_a(F.silu(self.w_o(torch.cat([atom_feats, atom_msg], dim=-1)))))

        # Numerically stable per-graph softmax attention readout (always computed in FP32 for AMP safety)
        att_logits = self.att_gate(atom_h).squeeze(-1).float()  # (N_atoms,)
        max_per_graph = torch.full((batch_size,), -1e9, device=device, dtype=torch.float32)
        max_per_graph.scatter_reduce_(0, atom_batch, att_logits, reduce="amax", include_self=True)
        att_exp = torch.exp(att_logits - max_per_graph[atom_batch])
        denom = torch.zeros((batch_size,), device=device, dtype=torch.float32)
        denom.index_add_(0, atom_batch, att_exp)
        att_weights = (att_exp / (denom[atom_batch] + 1e-8)).to(atom_h.dtype)

        graph_emb = torch.zeros((batch_size, self.hidden_dim), device=device, dtype=atom_h.dtype)
        graph_emb.index_add_(0, atom_batch, atom_h * att_weights.unsqueeze(-1))
        return graph_emb, att_weights


def _map_endpoint_to_layer(endpoint_col: str, layer_taxonomy: Dict[str, List[str]]) -> str:
    base = endpoint_col.replace("_pic50", "").replace("_pac50", "").replace("_class", "").replace("_severity", "")
    for layer_name, axes in layer_taxonomy.items():
        if base in axes:
            return layer_name
    return next(iter(layer_taxonomy.keys()), "electrophysiology_calcium")


class DualStreamCardiotoxNet(nn.Module):
    """Hybrid Dual-Stream (D-MPNN + Global Physchem) with 4-Layer Decoupled Task Towers."""

    def __init__(
        self,
        reg_cols: List[str],
        cls_cols: List[str],
        layer_taxonomy: Dict[str, List[str]],
        physchem_dim: int = 24,
        graph_hidden: int = 256,
        physchem_hidden: int = 128,
        tower_dim: int = 192,
        depth: int = 3,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.reg_cols = reg_cols
        self.cls_cols = cls_cols
        self.reg_layers = [_map_endpoint_to_layer(c, layer_taxonomy) for c in reg_cols]
        self.cls_layers = [_map_endpoint_to_layer(c, layer_taxonomy) for c in cls_cols]

        self.graph_encoder = DMPNNEncoder(hidden_dim=graph_hidden, depth=depth, dropout=dropout)
        self.physchem_encoder = nn.Sequential(
            nn.Linear(physchem_dim, physchem_hidden),
            nn.LayerNorm(physchem_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(physchem_hidden, physchem_hidden),
            nn.LayerNorm(physchem_hidden),
            nn.SiLU(),
        )

        fused_dim = graph_hidden + physchem_hidden
        self.shared_trunk = nn.Sequential(
            nn.Linear(fused_dim, tower_dim),
            nn.LayerNorm(tower_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # 4 biologically decoupled adapter towers to eliminate Drug -> Env negative transfer
        layer_names = list(layer_taxonomy.keys()) or [
            "electrophysiology",
            "cardiomyocyte_injury",
            "vascular_systemic",
            "in_vivo_clinical",
        ]
        self.layer_towers = nn.ModuleDict(
            {
                lname: nn.Sequential(
                    nn.Linear(tower_dim, tower_dim),
                    nn.LayerNorm(tower_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                )
                for lname in layer_names
            }
        )
        self.reg_heads = nn.ModuleList([nn.Linear(tower_dim, 1) for _ in reg_cols])
        self.cls_heads = nn.ModuleList([nn.Linear(tower_dim, 1) for _ in cls_cols])

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_emb, att_weights = self.graph_encoder(
            batch["atom_feats"],
            batch["atom_batch"],
            batch["edge_feats"],
            batch["edge_src"],
            batch["edge_dst"],
            batch["rev_edge_idx"],
            batch["batch_size"],
        )
        p_emb = self.physchem_encoder(batch["physchem"])
        shared = self.shared_trunk(torch.cat([g_emb, p_emb], dim=-1))

        # Residual layer adapters
        tower_reps = {lname: shared + tower(shared) for lname, tower in self.layer_towers.items()}

        if len(self.reg_heads) > 0:
            reg_out = torch.cat(
                [head(tower_reps[lname]) for head, lname in zip(self.reg_heads, self.reg_layers)],
                dim=-1,
            )
        else:
            reg_out = torch.zeros((batch["batch_size"], 0), device=shared.device)

        if len(self.cls_heads) > 0:
            cls_logits = torch.cat(
                [head(tower_reps[lname]) for head, lname in zip(self.cls_heads, self.cls_layers)],
                dim=-1,
            )
        else:
            cls_logits = torch.zeros((batch["batch_size"], 0), device=shared.device)

        return reg_out, cls_logits, att_weights


def _masked_huber_loss(pred: torch.Tensor, target: torch.Tensor, delta: float = 0.5) -> torch.Tensor:
    mask = torch.isfinite(target)
    if mask.sum() == 0:
        return pred.sum() * 0.0
    return F.huber_loss(pred[mask], target[mask], delta=delta)


def _masked_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    mask = torch.isfinite(target)
    if mask.sum() == 0:
        return logits.sum() * 0.0
    safe_target = torch.where(mask, target, torch.zeros_like(target))
    if pos_weights is not None:
        loss_mat = F.binary_cross_entropy_with_logits(
            logits, safe_target, pos_weight=pos_weights, reduction="none"
        )
    else:
        loss_mat = F.binary_cross_entropy_with_logits(logits, safe_target, reduction="none")
    return loss_mat[mask].mean()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_batch(batch: Dict, device: torch.device) -> Dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


@torch.no_grad()
def _predict_loader(
    model: DualStreamCardiotoxNet,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    reg_preds, cls_probs = [], []
    for batch in loader:
        batch = _move_batch(batch, device)
        r_out, c_logits, _ = model(batch)
        reg_preds.append(r_out.cpu().numpy())
        cls_probs.append(torch.sigmoid(c_logits).cpu().numpy())
    r_arr = np.concatenate(reg_preds, axis=0) if reg_preds else np.zeros((0, len(model.reg_cols)))
    c_arr = np.concatenate(cls_probs, axis=0) if cls_probs else np.zeros((0, len(model.cls_cols)))
    return r_arr, c_arr


def train_dual_stream_ensemble(
    splits_df: pd.DataFrame,
    split_col: str,
    layer_taxonomy: Dict[str, List[str]],
    output_dir: Path,
    n_ensembles: int = 3,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    graph_hidden: int = 256,
    depth: int = 3,
    alpha: float = 0.10,
    use_censored_floor: bool = True,
    inactive_floor_pac50: float = 3.5,
    device_str: str = "auto",
    use_amp: bool = True,
    seed: int = 42,
) -> Dict:
    """Train a Deep Ensemble of DualStreamCardiotoxNet models and calibrate Split Conformal bounds."""
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    amp_enabled = use_amp and (device.type == "cuda")
    logger.info("Training Dual-Stream D-MPNN Ensemble (M=%d, epochs=%d, device=%s, amp=%s)", n_ensembles, epochs, device, amp_enabled)

    work_df = (
        apply_censored_inactive_floor(splits_df, inactive_floor_pac50=inactive_floor_pac50)
        if use_censored_floor
        else splits_df.copy()
    )
    reg_cols = sorted([c for c in work_df.columns if c.endswith("_pic50") or c.endswith("_pac50")])
    cls_cols = sorted([c for c in work_df.columns if c.endswith("_class")])

    train_df = work_df[work_df[split_col] == "train"].reset_index(drop=True)
    val_df = work_df[work_df[split_col] == "val"].reset_index(drop=True)
    test_df = work_df[work_df[split_col] == "test"].reset_index(drop=True)

    # Zero-leakage physchem scaling (fit STRICTLY on train split)
    scaler = LeakageFreePhyschemScaler()
    x_phys_tr = scaler.fit_transform(compute_global_physchem(train_df["canonical_smiles"].tolist()))
    x_phys_va = scaler.transform(compute_global_physchem(val_df["canonical_smiles"].tolist())) if len(val_df) else np.zeros((0, 24), dtype=np.float32)
    x_phys_te = scaler.transform(compute_global_physchem(test_df["canonical_smiles"].tolist())) if len(test_df) else np.zeros((0, 24), dtype=np.float32)

    y_reg_tr = train_df[reg_cols].values.astype(np.float32) if reg_cols else np.zeros((len(train_df), 0), dtype=np.float32)
    y_cls_tr = train_df[cls_cols].values.astype(np.float32) if cls_cols else np.zeros((len(train_df), 0), dtype=np.float32)
    y_reg_va = val_df[reg_cols].values.astype(np.float32) if (reg_cols and len(val_df)) else np.zeros((len(val_df), len(reg_cols)), dtype=np.float32)
    y_cls_va = val_df[cls_cols].values.astype(np.float32) if (cls_cols and len(val_df)) else np.zeros((len(val_df), len(cls_cols)), dtype=np.float32)
    y_reg_te = test_df[reg_cols].values.astype(np.float32) if (reg_cols and len(test_df)) else np.zeros((len(test_df), len(reg_cols)), dtype=np.float32)
    y_cls_te = test_df[cls_cols].values.astype(np.float32) if (cls_cols and len(test_df)) else np.zeros((len(test_df), len(cls_cols)), dtype=np.float32)

    # Compute clamped per-task pos_weight for class imbalance
    pos_weights_list = []
    for j in range(len(cls_cols)):
        col_vals = y_cls_tr[:, j]
        valid = col_vals[np.isfinite(col_vals)]
        pos = float((valid == 1.0).sum())
        neg = float((valid == 0.0).sum())
        pw = min(max(neg / max(pos, 1.0), 0.5), 5.0) if (pos > 0 and neg > 0) else 1.0
        pos_weights_list.append(pw)
    pos_weights = torch.tensor(pos_weights_list, dtype=torch.float32, device=device) if pos_weights_list else None

    tr_ds = CardiotoxGraphDataset(train_df["canonical_smiles"].tolist(), x_phys_tr, y_reg_tr, y_cls_tr)
    va_ds = CardiotoxGraphDataset(val_df["canonical_smiles"].tolist(), x_phys_va, y_reg_va, y_cls_va) if len(val_df) else None
    te_ds = CardiotoxGraphDataset(test_df["canonical_smiles"].tolist(), x_phys_te, y_reg_te, y_cls_te) if len(test_df) else None

    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_mol_graphs) if va_ds else None
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_mol_graphs) if te_ds else None

    val_reg_ens, val_cls_ens = [], []
    test_reg_ens, test_cls_ens = [], []
    ckpt_paths = []

    for m_idx in range(n_ensembles):
        m_seed = seed + m_idx * 101
        _set_seed(m_seed)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_mol_graphs)

        model = DualStreamCardiotoxNet(
            reg_cols=reg_cols,
            cls_cols=cls_cols,
            layer_taxonomy=layer_taxonomy,
            physchem_dim=x_phys_tr.shape[1],
            graph_hidden=graph_hidden,
            depth=depth,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        grad_scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

        best_val_loss = math.inf
        best_state = None

        for ep in range(1, epochs + 1):
            model.train()
            tr_losses = []
            for batch in tr_loader:
                batch = _move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    r_out, c_logits, _ = model(batch)
                    loss_r = _masked_huber_loss(r_out, batch["y_reg"], delta=0.5)
                    loss_c = _masked_bce_loss(c_logits, batch["y_cls"], pos_weights=pos_weights)
                    loss = loss_r + loss_c
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                grad_scaler.step(optimizer)
                grad_scaler.update()
                tr_losses.append(float(loss.item()))
            scheduler.step()

            if va_loader is not None:
                model.eval()
                va_losses = []
                with torch.no_grad():
                    for batch in va_loader:
                        batch = _move_batch(batch, device)
                        r_out, c_logits, _ = model(batch)
                        va_loss = _masked_huber_loss(r_out, batch["y_reg"], delta=0.5) + _masked_bce_loss(
                            c_logits, batch["y_cls"], pos_weights=pos_weights
                        )
                        va_losses.append(float(va_loss.item()))
                mean_va = float(np.mean(va_losses))
                if mean_va < best_val_loss:
                    best_val_loss = mean_va
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                if ep == 1 or ep % 5 == 0 or ep == epochs:
                    logger.info(
                        "  [Ensemble %d/%d] Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f",
                        m_idx + 1,
                        n_ensembles,
                        ep,
                        epochs,
                        float(np.mean(tr_losses)),
                        mean_va,
                    )
            else:
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        ckpt_path = output_dir / f"dual_stream_{split_col}_m{m_idx}.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "reg_cols": reg_cols,
                "cls_cols": cls_cols,
                "layer_taxonomy": layer_taxonomy,
                "graph_hidden": graph_hidden,
                "depth": depth,
                "scaler_mean": scaler.scaler.mean_,
                "scaler_scale": scaler.scaler.scale_,
            },
            ckpt_path,
        )
        ckpt_paths.append(str(ckpt_path))

        if va_loader is not None:
            vr, vc = _predict_loader(model, va_loader, device)
            val_reg_ens.append(vr)
            val_cls_ens.append(vc)
        if te_loader is not None:
            tr_p, tc_p = _predict_loader(model, te_loader, device)
            test_reg_ens.append(tr_p)
            test_cls_ens.append(tc_p)

    # Aggregate Ensemble mean & epistemic std + Calibrate Split Conformal Prediction on Validation Split
    metrics: Dict[str, Dict] = {
        "split_col": split_col,
        "n_ensembles": n_ensembles,
        "epochs": epochs,
        "device": str(device),
        "checkpoints": ckpt_paths,
        "regression": {},
        "classification": {},
    }
    conformal_params: Dict[str, Dict] = {"regression": {}, "classification": {}}
    val_pred_df = val_df[["inchikey14", "canonical_smiles", "domain"]].copy() if len(val_df) else pd.DataFrame()
    test_pred_df = test_df[["inchikey14", "canonical_smiles", "domain"]].copy() if len(test_df) else pd.DataFrame()

    if val_reg_ens:
        va_r_stack = np.stack(val_reg_ens, axis=0)  # (M, N_val, N_reg)
        va_r_mean = va_r_stack.mean(axis=0)
        va_r_std = va_r_stack.std(axis=0) if n_ensembles >= 2 else None
    else:
        va_r_mean, va_r_std = None, None

    if test_reg_ens:
        te_r_stack = np.stack(test_reg_ens, axis=0)
        te_r_mean = te_r_stack.mean(axis=0)
        te_r_std = te_r_stack.std(axis=0) if n_ensembles >= 2 else None
    else:
        te_r_mean, te_r_std = None, None

    for j, col in enumerate(reg_cols):
        ep_m: Dict[str, object] = {}
        cp = None
        if va_r_mean is not None:
            val_pred_df[f"{col}_pred"] = va_r_mean[:, j]
            if va_r_std is not None:
                val_pred_df[f"{col}_std"] = va_r_std[:, j]
            va_mask = np.isfinite(y_reg_va[:, j])
            if va_mask.sum() >= 10:
                sig_va = va_r_std[va_mask, j] if va_r_std is not None else None
                cp = SplitConformalRegressor(alpha=alpha)
                cp.calibrate(y_reg_va[va_mask, j], va_r_mean[va_mask, j], sigma_calib=sig_va)
                ep_m["val_rmse"] = round(float(np.sqrt(mean_squared_error(y_reg_va[va_mask, j], va_r_mean[va_mask, j]))), 4)
                ep_m["val_r2"] = round(float(r2_score(y_reg_va[va_mask, j], va_r_mean[va_mask, j])), 4)
                conformal_params["regression"][col] = {
                    "q_hat": cp.q_hat,
                    "alpha": cp.alpha,
                    "weighted": cp.weighted,
                    "eps": cp.eps,
                    "max_ad_width_log10": cp.max_ad_width_log10,
                }

        if te_r_mean is not None:
            te_mask = np.isfinite(y_reg_te[:, j])
            if te_mask.sum() >= 5:
                yt, yp = y_reg_te[te_mask, j], te_r_mean[te_mask, j]
                ep_m["n_test"] = int(te_mask.sum())
                ep_m["test_rmse"] = round(float(np.sqrt(mean_squared_error(yt, yp))), 4)
                ep_m["test_mae"] = round(float(mean_absolute_error(yt, yp)), 4)
                ep_m["test_r2"] = round(float(r2_score(yt, yp)), 4)
                if np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
                    ep_m["test_pearson_r"] = round(float(pearsonr(yt, yp)[0]), 4)
                    ep_m["test_spearman_rho"] = round(float(spearmanr(yt, yp)[0]), 4)
                if cp is not None:
                    sig_te = te_r_std[te_mask, j] if te_r_std is not None else None
                    ep_m["conformal_test"] = cp.evaluate(yt, yp, sigma=sig_te)

            test_pred_df[f"{col}_pred"] = te_r_mean[:, j]
            if te_r_std is not None:
                test_pred_df[f"{col}_std"] = te_r_std[:, j]
            if cp is not None:
                cp_out = cp.predict(te_r_mean[:, j], sigma=te_r_std[:, j] if te_r_std is not None else None)
                test_pred_df[f"{col}_lower"] = cp_out.lower
                test_pred_df[f"{col}_upper"] = cp_out.upper
                test_pred_df[f"{col}_in_ad"] = cp_out.in_applicability_domain

        metrics["regression"][col] = ep_m

    va_c_mean = np.stack(val_cls_ens, axis=0).mean(axis=0) if val_cls_ens else None
    te_c_mean = np.stack(test_cls_ens, axis=0).mean(axis=0) if test_cls_ens else None

    for j, col in enumerate(cls_cols):
        ep_m = {}
        cp_cls = None
        if va_c_mean is not None:
            val_pred_df[f"{col}_prob"] = va_c_mean[:, j]
            va_mask = np.isfinite(y_cls_va[:, j])
            if va_mask.sum() >= 10 and len(np.unique(y_cls_va[va_mask, j])) == 2:
                yv, pv = y_cls_va[va_mask, j].astype(int), va_c_mean[va_mask, j]
                ep_m["val_auroc"] = round(float(roc_auc_score(yv, pv)), 4)
                ep_m["val_prauc"] = round(float(average_precision_score(yv, pv)), 4)
                cp_cls = MondrianConformalClassifier(alpha=alpha)
                cp_cls.calibrate(yv, pv)
                conformal_params["classification"][col] = {
                    "q_neg": cp_cls.q_neg,
                    "q_pos": cp_cls.q_pos,
                    "alpha": cp_cls.alpha,
                }

        if te_c_mean is not None:
            te_mask = np.isfinite(y_cls_te[:, j])
            if te_mask.sum() >= 5 and len(np.unique(y_cls_te[te_mask, j])) == 2:
                yt, pt = y_cls_te[te_mask, j].astype(int), te_c_mean[te_mask, j]
                ep_m["n_test"] = int(te_mask.sum())
                ep_m["test_auroc"] = round(float(roc_auc_score(yt, pt)), 4)
                ep_m["test_prauc"] = round(float(average_precision_score(yt, pt)), 4)
                if cp_cls is not None:
                    ep_m["conformal_test"] = cp_cls.evaluate(yt, pt)
            test_pred_df[f"{col}_prob"] = te_c_mean[:, j]

        metrics["classification"][col] = ep_m

    (output_dir / f"dual_stream_metrics_{split_col}.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / f"conformal_calibration_{split_col}.json").write_text(
        json.dumps(conformal_params, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if len(val_pred_df) > 0:
        save_table(val_pred_df, output_dir, f"dual_stream_val_preds_{split_col}")
    if len(test_pred_df) > 0:
        save_table(test_pred_df, output_dir, f"dual_stream_test_preds_{split_col}")

    return metrics
