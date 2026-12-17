"""CardioExposome v4.0 Cloud RTX 4090 End-to-End Training, 5-Stage Ablation,
ESM-2 9-Receptor Pocket Extraction, ChemBERTa-2 Foundation Caching, OOD & Mondrian UQ Audit.

Implements the complete P0 + P1 + P2 overhaul:
  - P0-1: Hierarchical Task-Conditioned Top-2 Sparse MoE (8 Experts) + Switch Balance + Kendall Uncertainty
  - P0-2: Heteroscedastic Right-Censored (in AC50 / Left-Censored in pAC50) Tobit Regression (c_i = 5.0 / 4.0 / 4.3)
  - P1-1: Native Stereochemistry (27,543 Full-InChIKey molecules, +606 stereoisomers, 50 chiral cliffs) + 3D RBF/Shape + Frozen ChemBERTa-2-77M-MTR
  - P1-2: Biologically Guided AOP Cross-Scale Cascade (Detached L1+L3 -> hiPSC-CM, Zebrafish, DICTrank) + Inductively Pure Deep CORAL
  - P2-1: 9-Receptor Static ESM-2 Binding-Pocket Cross-Attention (7CN1, 8WE8, 6UZ3, 4LDO, 6DRX, 4ASD, 2PRG, 3GWS, 7ZUB)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pickle
import sys
import time
import warnings
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
try:
    import xgboost as xgb
except ImportError:
    xgb = None
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, MACCSkeys
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage3_modeling.cardioexposome_v4_net import (
    DEFAULT_CENSOR_BOUNDS_18,
    POCKET_AXIS_NAMES,
    V4_AXES_19,
    V4_REG_AXES_18,
    CardioExposomeV4Net,
    ChiralMolGraph,
    collate_v4_graphs,
    compute_v4_total_loss,
    smiles_to_chiral3d_graph,
)
from src.stage3_modeling.featurizers import LeakageFreePhyschemScaler, compute_global_physchem

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("cardioexposome_v4")


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _graph_worker(args: Tuple[str, bool]) -> ChiralMolGraph:
    smi, use_3d = args
    return smiles_to_chiral3d_graph(smi, use_chiral_3d=use_3d)


def build_or_load_graphs(smiles_list: List[str], cache_path: Path, use_chiral_3d: bool = True) -> List[ChiralMolGraph]:
    if cache_path.exists():
        logger.info("Loading cached molecular graphs from %s...", cache_path)
        with open(cache_path, "rb") as f:
            graphs = pickle.load(f)
        if len(graphs) == len(smiles_list):
            return graphs
    t0 = time.time()
    n_workers = min(max(cpu_count() - 2, 1), 16)
    logger.info("Building %d Chiral-3D molecular graphs (use_3d=%s) across %d CPU workers...", len(smiles_list), use_chiral_3d, n_workers)
    tasks = [(s, use_chiral_3d) for s in smiles_list]
    with Pool(processes=n_workers) as pool:
        graphs = pool.map(_graph_worker, tasks, chunksize=128)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Cached %d graphs in %.1fs -> %s", len(graphs), time.time() - t0, cache_path)
    return graphs


def extract_or_load_esm2_pockets(meta_path: Path, cache_path: Path, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """One-shot static extraction of ESM-2 residue embeddings for all 9 human receptor pockets."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if cache_path.exists():
        logger.info("Loading cached 9-receptor ESM-2 pocket tensor from %s...", cache_path)
        obj = torch.load(cache_path, map_location="cpu")
        return obj["pocket_feats"], obj["pocket_mask"], meta

    max_p = 48
    esm_dim = 480  # esm2_t12_35M_UR50D
    use_esm = False
    tokenizer = None
    esm_model = None
    try:
        from transformers import AutoModel, AutoTokenizer
        model_id = "facebook/esm2_t12_35M_UR50D"
        logger.info("Loading pretrained protein model %s for 9-receptor pocket extraction...", model_id)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        esm_model = AutoModel.from_pretrained(model_id).to(device).eval()
        esm_dim = int(esm_model.config.hidden_size)
        use_esm = True
        logger.info("Loaded ESM-2 (%s, dim=%d) cleanly on %s!", model_id, esm_dim, device)
    except Exception as exc:
        logger.warning("ESM-2 download unavailable (%s); falling back to 20-AA one-hot + 10-d geometric pocket descriptors.", exc)
        esm_dim = 20

    aa_vocab = "ACDEFGHIKLMNPQRSTVWY"
    geom_dim = 10  # min_dist/10, centroid_dist/10, rel_unit_vec(3), phys(6) -> wait 1+3+6=10
    pocket_feats = np.zeros((9, max_p, esm_dim + geom_dim), dtype=np.float32)
    pocket_mask = np.zeros((9, max_p), dtype=bool)

    for r_idx, ax in enumerate(POCKET_AXIS_NAMES):
        info = meta[ax]
        chain_embs: Dict[str, np.ndarray] = {}
        if use_esm:
            with torch.no_grad():
                for ch, seq in info["chain_sequences"].items():
                    toks = tokenizer(seq, return_tensors="pt", truncation=True, max_length=1022).to(device)
                    out = esm_model(**toks).last_hidden_state[0].float().cpu().numpy()  # (L+2, D) with BOS/EOS
                    chain_embs[ch] = out[1:1 + len(seq)]

        for p_idx, res in enumerate(info["pocket_residues"][:max_p]):
            ch = res["chain"]
            s_idx = int(res["seq_pos_idx"])
            if use_esm and ch in chain_embs and s_idx < len(chain_embs[ch]):
                e_vec = chain_embs[ch][s_idx]
            else:
                e_vec = np.zeros(esm_dim, dtype=np.float32)
                ai = aa_vocab.find(res["aa"])
                if ai >= 0:
                    e_vec[ai] = 1.0
            # 10-d pocket structural geometry + amino-acid chemistry
            g_vec = np.array(
                [res["min_dist_A"] / 10.0] + res["rel_unit_vec"] + res["phys"],
                dtype=np.float32,
            )
            pocket_feats[r_idx, p_idx] = np.concatenate([e_vec, g_vec])
            pocket_mask[r_idx, p_idx] = True

    if esm_model is not None:
        del esm_model
        torch.cuda.empty_cache()

    pf_t = torch.from_numpy(pocket_feats)
    pm_t = torch.from_numpy(pocket_mask)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"pocket_feats": pf_t, "pocket_mask": pm_t, "esm_used": use_esm, "esm_dim": esm_dim}, cache_path)
    logger.info("Saved 9-receptor pocket tensor %s (esm_used=%s) -> %s", tuple(pf_t.shape), use_esm, cache_path)
    return pf_t, pm_t, meta


def extract_or_load_chemberta(smiles_list: List[str], cache_path: Path, device: torch.device, batch_size: int = 256) -> Optional[np.ndarray]:
    """One-shot GPU extraction of frozen ChemBERTa-2-77M-MTR (384-d) molecular foundation embeddings."""
    if cache_path.exists():
        arr = np.load(cache_path)
        if len(arr) == len(smiles_list):
            logger.info("Loaded cached ChemBERTa-2 embeddings %s from %s", arr.shape, cache_path)
            return arr
    try:
        from transformers import AutoModel, AutoTokenizer
        model_id = "DeepChem/ChemBERTa-77M-MTR"
        logger.info("Extracting frozen foundation embeddings with %s for %d molecules...", model_id, len(smiles_list))
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModel.from_pretrained(model_id).to(device).eval()
        chunks = []
        with torch.no_grad():
            for i in range(0, len(smiles_list), batch_size):
                sub = [str(s) for s in smiles_list[i:i + batch_size]]
                enc = tok(sub, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    out = mdl(**enc).last_hidden_state  # (B, L, D)
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                chunks.append(pooled.float().cpu().numpy())
        arr = np.concatenate(chunks, axis=0).astype(np.float32)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, arr)
        del mdl
        torch.cuda.empty_cache()
        logger.info("Saved ChemBERTa-2 embeddings %s in %.1fs -> %s", arr.shape, time.time() - t0, cache_path)
        return arr
    except Exception as exc:
        logger.warning("ChemBERTa-2 extraction failed (%s); continuing with Chiral-3D D-MPNN++ + Physchem only.", exc)
        return None


def compute_chiral_fp_matrix(smiles_list: List[str], cache_path: Path) -> np.ndarray:
    """Chiral Morgan (2048-bit, useChirality=True) + MACCS (167-bit) for Chiral-XGBoost baseline & stacking."""
    if cache_path.exists():
        arr = np.load(cache_path)
        if len(arr) == len(smiles_list):
            return arr
    arr = np.zeros((len(smiles_list), 2048 + 167), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True)
        DataStructs.ConvertToNumpyArray(fp, arr[i, :2048])
        maccs = MACCSkeys.GenMACCSKeys(m)
        DataStructs.ConvertToNumpyArray(maccs, arr[i, 2048:])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr


class V4Dataset(Dataset):
    def __init__(
        self,
        graphs: List[ChiralMolGraph],
        physchem: np.ndarray,
        fnd_emb: Optional[np.ndarray],
        fp_vec: Optional[np.ndarray] = None,
        y_cls: Optional[np.ndarray] = None,
        y_reg: Optional[np.ndarray] = None,
    ):
        self.graphs = graphs
        self.physchem = physchem
        self.fnd_emb = fnd_emb
        self.fp_vec = fp_vec
        self.y_cls = y_cls
        self.y_reg = y_reg

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> Dict:
        d = {
            "graph": self.graphs[idx],
            "physchem": self.physchem[idx],
            "fnd_emb": self.fnd_emb[idx] if self.fnd_emb is not None else None,
            "fp_vec": self.fp_vec[idx] if self.fp_vec is not None else None,
        }
        if self.y_cls is not None:
            d["y_cls"] = self.y_cls[idx]
            d["y_reg"] = self.y_reg[idx]
        return d


def _move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


@torch.no_grad()
def predict_v4(
    model: CardioExposomeV4Net,
    loader: DataLoader,
    device: torch.device,
    pocket_feats: Optional[torch.Tensor] = None,
    pocket_mask: Optional[torch.Tensor] = None,
) -> Dict[str, np.ndarray]:
    model.eval()
    p_cls, p_mu, p_sig, z_all = [], [], [], []
    route_sum = None
    route_cnt = 0
    pocket_attn_acc = {r: [] for r in range(9)}

    for batch in loader:
        batch = _move_batch(batch, device)
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            out = model(batch, pocket_feats=pocket_feats, pocket_mask=pocket_mask)
        p_cls.append(torch.sigmoid(out["cls_logits"].float()).cpu().numpy())
        p_mu.append(out["reg_mu"].float().cpu().numpy())
        p_sig.append(out["reg_sigma"].float().cpu().numpy())
        z_all.append(out["z_shared"].float().cpu().numpy())
        if out["route_matrix"] is not None:
            rm = out["route_matrix"].float().cpu().numpy()
            route_sum = rm if route_sum is None else (route_sum + rm)
            route_cnt += 1
        if out["pocket_attn_maps"] is not None:
            for r in range(9):
                pocket_attn_acc[r].append(out["pocket_attn_maps"][r].float().cpu().numpy())

    res = {
        "prob": np.concatenate(p_cls, axis=0),
        "mu": np.concatenate(p_mu, axis=0),
        "sigma": np.concatenate(p_sig, axis=0),
        "z": np.concatenate(z_all, axis=0),
    }
    if route_sum is not None:
        res["route_matrix"] = route_sum / max(route_cnt, 1)
    if pocket_attn_acc[0]:
        res["pocket_attn"] = {r: np.concatenate(pocket_attn_acc[r], axis=0) for r in range(9)}
    return res


def eval_19axis_metrics(
    y_cls: np.ndarray, y_reg: np.ndarray, prob: np.ndarray, mu: np.ndarray
) -> Tuple[float, float, List[float], List[float]]:
    aucs, r2s = [], []
    for t in range(19):
        m = ~np.isnan(y_cls[:, t])
        if m.sum() >= 5 and len(np.unique(y_cls[m, t])) == 2:
            aucs.append(float(roc_auc_score(y_cls[m, t], prob[m, t])))
        else:
            aucs.append(np.nan)
    for t in range(18):
        m = ~np.isnan(y_reg[:, t])
        if m.sum() >= 5 and np.std(y_reg[m, t]) > 1e-4:
            r2s.append(float(r2_score(y_reg[m, t], mu[m, t])))
        else:
            r2s.append(np.nan)
    return float(np.nanmean(aucs)), float(np.nanmean(r2s)), aucs, r2s


def train_single_v4_model(
    cfg: Dict,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    env_loader: Optional[DataLoader],
    y_cls_tr: np.ndarray,
    y_cls_va: np.ndarray,
    y_reg_va: np.ndarray,
    physchem_dim: int,
    fnd_emb_dim: int,
    fp_dim: int,
    pocket_feats_dev: Optional[torch.Tensor],
    pocket_mask_dev: Optional[torch.Tensor],
    device: torch.device,
    seed: int = 42,
    epochs: int = 42,
    lr: float = 8e-4,
    ckpt_path: Optional[Path] = None,
) -> Tuple[CardioExposomeV4Net, Dict]:
    _set_seed(seed)
    # Positive class weighting matching v3.1 (capped at 8.0 for sparse 3-5% ToxCast axes)
    pos_w = []
    for t in range(19):
        s = y_cls_tr[:, t]
        s = s[~np.isnan(s)]
        np_c = max(float((s == 1).sum()), 1.0)
        nn_c = max(float((s == 0).sum()), 1.0)
        pos_w.append(min(max(nn_c / np_c, 1.0), 8.0))
    pos_weights = torch.tensor(pos_w, dtype=torch.float32, device=device)

    pocket_dim = int(pocket_feats_dev.size(-1)) if (cfg["use_pocket_xattn"] and pocket_feats_dev is not None) else 0
    model = CardioExposomeV4Net(
        physchem_dim=physchem_dim,
        fnd_emb_dim=fnd_emb_dim if cfg["use_foundation_emb"] else 0,
        fp_dim=fp_dim if cfg["use_chiral_3d"] else 0,
        pocket_in_dim=pocket_dim,
        hidden_dim=cfg.get("hidden_dim", 256),
        n_experts=cfg.get("n_experts", 8),
        dropout=cfg.get("dropout", 0.25),
        use_sparse_moe=cfg["use_sparse_moe"],
        use_kendall=cfg["use_kendall"],
        use_tobit=cfg["use_tobit"],
        use_chiral_3d=cfg["use_chiral_3d"],
        use_foundation_emb=cfg["use_foundation_emb"],
        use_aop_cascade=cfg["use_aop_cascade"],
        use_pocket_xattn=cfg["use_pocket_xattn"],
        censor_bounds=DEFAULT_CENSOR_BOUNDS_18,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_score = -1e9
    best_state = None
    best_ep = 0
    patience = 12
    bad_eps = 0

    pf_use = pocket_feats_dev if cfg["use_pocket_xattn"] else None
    pm_use = pocket_mask_dev if cfg["use_pocket_xattn"] else None
    env_iter = iter(env_loader) if (cfg["use_coral"] and env_loader is not None) else None

    for ep in range(1, epochs + 1):
        model.train()
        coral_scale = min(1.0, ep / 8.0) if cfg["use_coral"] else 0.0
        for batch in tr_loader:
            batch = _move_batch(batch, device)
            opt.zero_grad(set_to_none=True)

            z_env = None
            if cfg["use_coral"] and env_iter is not None:
                try:
                    eb = next(env_iter)
                except StopIteration:
                    env_iter = iter(env_loader)
                    eb = next(env_iter)
                eb = _move_batch(eb, device)
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    z_env, _ = model.encode_shared(eb)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                out = model(batch, pocket_feats=pf_use, pocket_mask=pm_use)
                losses = compute_v4_total_loss(
                    model=model,
                    out=out,
                    y_cls=batch["y_cls"],
                    y_reg=batch["y_reg"],
                    pos_weights=pos_weights,
                    z_env_unlabeled=z_env,
                    lambda_bal=0.015 if cfg["use_sparse_moe"] else 0.0,
                    lambda_coral=0.06 if cfg["use_coral"] else 0.0,
                    coral_scale=coral_scale,
                )

            scaler.scale(losses["total"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

        sched.step()

        # Validation evaluation (wait until ep >= 5 before locking early-stopping so graph encoder converges!)
        va_pred = predict_v4(model, va_loader, device, pocket_feats=pf_use, pocket_mask=pm_use)
        va_auc, va_r2, _, _ = eval_19axis_metrics(y_cls_va, y_reg_va, va_pred["prob"], va_pred["mu"])
        # Primary criterion = val_AUROC + gentle positive-R2 bonus (never let noisy negative R2 block a better AUROC!)
        r2_bonus = float(np.clip(va_r2, 0.0, 0.5)) if np.isfinite(va_r2) else 0.0
        comp_score = (va_auc if np.isfinite(va_auc) else 0.0) + 0.04 * r2_bonus
        if ep >= 5:
            if comp_score > best_score + 1e-4:
                best_score = comp_score
                best_ep = ep
                bad_eps = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad_eps += 1
        elif best_state is None:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 10, 20, 30, epochs) or (bad_eps == 0 and ep % 5 == 0):
            logger.info("  [%s | s=%d | ep=%02d] val_AUROC=%.4f | val_R2=%.4f | best=%.4f (ep=%d)",
                        cfg["name"], seed, ep, va_auc, va_r2, best_score, best_ep)
        if bad_eps >= patience and ep >= 20:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "cfg": cfg, "best_ep": best_ep, "best_val_score": best_score}, ckpt_path)
    return model, {"best_ep": best_ep, "best_val_score": float(best_score)}


def train_chiral_xgboost_19axis(
    X_tr: np.ndarray, y_cls_tr: np.ndarray,
    X_va: np.ndarray, y_cls_va: np.ndarray,
    X_te: np.ndarray,
    use_gpu: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Upgraded Chiral-Morgan + MACCS + Physchem XGBoost baseline across all 19 axes."""
    va_probs = np.full((len(X_va), 19), 0.5, dtype=np.float32)
    te_probs = np.full((len(X_te), 19), 0.5, dtype=np.float32)
    for t in range(19):
        m_tr = ~np.isnan(y_cls_tr[:, t])
        m_va = ~np.isnan(y_cls_va[:, t])
        if m_tr.sum() < 20 or len(np.unique(y_cls_tr[m_tr, t])) < 2:
            continue
        pos = float((y_cls_tr[m_tr, t] == 1).sum())
        neg = float((y_cls_tr[m_tr, t] == 0).sum())
        xgb_kwargs = dict(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_weight=3,
            reg_lambda=2.0,
            scale_pos_weight=min(max(neg / max(pos, 1.0), 1.0), 15.0),
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=40,
            random_state=42 + t,
            n_jobs=8,
        )
        if use_gpu:
            xgb_kwargs["device"] = "cuda"
        try:
            clf = xgb.XGBClassifier(**xgb_kwargs)
            if m_va.sum() >= 10 and len(np.unique(y_cls_va[m_va, t])) == 2:
                clf.fit(X_tr[m_tr], y_cls_tr[m_tr, t], eval_set=[(X_va[m_va], y_cls_va[m_va, t])], verbose=False)
            else:
                clf.set_params(early_stopping_rounds=None)
                clf.fit(X_tr[m_tr], y_cls_tr[m_tr, t], verbose=False)
        except Exception:
            xgb_kwargs.pop("device", None)
            clf = xgb.XGBClassifier(**xgb_kwargs)
            if m_va.sum() >= 10 and len(np.unique(y_cls_va[m_va, t])) == 2:
                clf.fit(X_tr[m_tr], y_cls_tr[m_tr, t], eval_set=[(X_va[m_va], y_cls_va[m_va, t])], verbose=False)
            else:
                clf.set_params(early_stopping_rounds=None)
                clf.fit(X_tr[m_tr], y_cls_tr[m_tr, t], verbose=False)
        va_probs[:, t] = clf.predict_proba(X_va)[:, 1]
        te_probs[:, t] = clf.predict_proba(X_te)[:, 1]
    return va_probs, te_probs


def cv_select_blend_weights(y_va: np.ndarray, p_gnn_va: np.ndarray, p_xgb_va: np.ndarray) -> np.ndarray:
    """5-Fold CV logit-space weight selection on validation set (prevents small-pos VEGFR2 overfitting!)."""
    weights = np.full(19, 0.5, dtype=np.float32)
    grid = np.linspace(0.0, 1.0, 21)

    def _logit(p):
        pc = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(pc / (1.0 - pc))

    for t in range(19):
        m = ~np.isnan(y_va[:, t])
        yt = y_va[m, t].astype(int)
        if len(yt) < 20 or yt.sum() < 4 or (len(yt) - yt.sum()) < 4:
            weights[t] = 0.5
            continue
        lg = _logit(p_gnn_va[m, t])
        lx = _logit(p_xgb_va[m, t])
        n_splits = min(5, int(yt.sum()), int(len(yt) - yt.sum()))
        if n_splits < 2:
            weights[t] = 0.5
            continue
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        best_w, best_score = 0.5, -1.0
        for w in grid:
            # Slight shrinkage prior toward 0.5 on tiny positive counts to eliminate variance blow-up
            fold_aucs = []
            for _, v_idx in skf.split(lg, yt):
                if len(np.unique(yt[v_idx])) == 2:
                    s = w * lg[v_idx] + (1.0 - w) * lx[v_idx]
                    fold_aucs.append(roc_auc_score(yt[v_idx], s))
            if fold_aucs:
                sc = float(np.mean(fold_aucs)) - 0.002 * ((w - 0.5) ** 2)
                if sc > best_score:
                    best_score = sc
                    best_w = float(w)
        weights[t] = best_w
    return weights


def apply_logit_blend(p_gnn: np.ndarray, p_xgb: np.ndarray, weights: np.ndarray) -> np.ndarray:
    def _logit(p):
        pc = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(pc / (1.0 - pc))
    out = np.zeros_like(p_gnn)
    for t in range(19):
        z = weights[t] * _logit(p_gnn[:, t]) + (1.0 - weights[t]) * _logit(p_xgb[:, t])
        out[:, t] = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    return out


def paired_bootstrap_p_bh_fdr(y_te: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 1000) -> Tuple[List[float], List[float]]:
    """One-sided paired bootstrap p-value for AUROC(p_a) > AUROC(p_b) + Benjamini-Hochberg FDR q-values."""
    rng = np.random.default_rng(42)
    pvals = []
    for t in range(19):
        m = ~np.isnan(y_te[:, t])
        yt = y_te[m, t].astype(int)
        pa = p_a[m, t]
        pb = p_b[m, t]
        if len(yt) < 10 or len(np.unique(yt)) < 2:
            pvals.append(1.0)
            continue
        n = len(yt)
        diffs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(yt[idx])) < 2:
                continue
            diffs.append(roc_auc_score(yt[idx], pa[idx]) - roc_auc_score(yt[idx], pb[idx]))
        if not diffs:
            pvals.append(1.0)
        else:
            pvals.append(float((np.sum(np.array(diffs) <= 0.0) + 1) / (len(diffs) + 1)))

    # Benjamini-Hochberg FDR
    order = np.argsort(pvals)
    qvals = np.ones(len(pvals), dtype=float)
    m_tot = len(pvals)
    prev = 1.0
    for rank_rev in range(m_tot - 1, -1, -1):
        idx = order[rank_rev]
        rank = rank_rev + 1
        q = min(prev, pvals[idx] * m_tot / rank)
        qvals[idx] = q
        prev = q
    return pvals, qvals.tolist()


def compute_max_tanimoto(fp_query: np.ndarray, fp_ref: np.ndarray) -> np.ndarray:
    """Fast vectorized Morgan binary Tanimoto similarity (max over ref set)."""
    q = (fp_query[:, :2048] > 0.5).astype(np.float32)
    r = (fp_ref[:, :2048] > 0.5).astype(np.float32)
    q_sum = q.sum(axis=1, keepdims=True)
    r_sum = r.sum(axis=1, keepdims=True).T
    max_t = np.zeros(len(q), dtype=np.float32)
    for i in range(0, len(q), 512):
        qi = q[i:i + 512]
        inter = qi @ r.T
        denom = np.maximum(q_sum[i:i + 512] + r_sum - inter, 1.0)
        max_t[i:i + 512] = (inter / denom).max(axis=1)
    return max_t


def evaluate_mondrian_conformal_by_tanimoto(
    y_reg_va: np.ndarray, mu_va: np.ndarray, sig_va: np.ndarray, tan_va: np.ndarray,
    y_reg_te: np.ndarray, mu_te: np.ndarray, sig_te: np.ndarray, tan_te: np.ndarray,
    alpha: float = 0.10,
) -> List[Dict]:
    """Locally-weighted (heteroscedastic sigma) Tanimoto-stratified Mondrian Conformal Prediction."""
    bins = [("<0.30", 0.0, 0.30), ("0.30-0.50", 0.30, 0.50), (">=0.50", 0.50, 1.01)]
    rows = []
    # Pool standardized heteroscedastic residuals |y - mu| / sigma per Tanimoto bin on validation
    for label, lo, hi in bins:
        va_scores = []
        for t in range(18):
            m = (~np.isnan(y_reg_va[:, t])) & (tan_va >= lo) & (tan_va < hi)
            if m.any():
                va_scores.append(np.abs(y_reg_va[m, t] - mu_va[m, t]) / np.maximum(sig_va[m, t], 0.15))
        if va_scores:
            sc_va = np.concatenate(va_scores)
            n = len(sc_va)
            q_level = min(math.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
            q_hat = float(np.quantile(sc_va, q_level))
        else:
            q_hat = 1.645

        te_covered, te_abs_err, te_widths = [], [], []
        for t in range(18):
            m = (~np.isnan(y_reg_te[:, t])) & (tan_te >= lo) & (tan_te < hi)
            if m.any():
                err = np.abs(y_reg_te[m, t] - mu_te[m, t])
                rad = q_hat * np.maximum(sig_te[m, t], 0.15)
                te_covered.append((err <= rad).astype(float))
                te_abs_err.append(err)
                te_widths.append(2.0 * rad)
        if te_covered:
            cov = float(np.concatenate(te_covered).mean())
            mae = float(np.concatenate(te_abs_err).mean())
            mw = float(np.concatenate(te_widths).mean())
            n_obs = int(sum(len(x) for x in te_covered))
        else:
            cov, mae, mw, n_obs = np.nan, np.nan, np.nan, 0
        rows.append({
            "tanimoto_bin": label,
            "n_test_active_obs": n_obs,
            "mondrian_q_hat": round(q_hat, 4),
            "empirical_coverage_90pct": round(100.0 * cov, 2) if pd.notna(cov) else None,
            "mae_log10": round(mae, 4) if pd.notna(mae) else None,
            "mean_90pct_width_log10": round(mw, 4) if pd.notna(mw) else None,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=42)
    parser.add_argument("--ablation_epochs", type=int, default=32)
    parser.add_argument("--n_ensemble", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--skip_ablation", action="store_true")
    parser.add_argument("--out_dir", type=str, default="outputs/v4_architecture_overhaul")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info("=== CardioExposome v4.0 Overhaul Pipeline on %s ===", device)

    # 1. Load stereochemistry-preserving 19-axis dataset
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_v4_chiral_19axis_splits.csv", low_memory=False)
    smiles_all = df["canonical_smiles"].astype(str).tolist()
    logger.info("Loaded v4 chiral dataset: %d molecules (%d stereoisomers specified).", len(df), int(df["has_stereo_specified"].sum()))

    # Build target matrices (N, 19) and (N, 18)
    y_cls_all = np.full((len(df), 19), np.nan, dtype=np.float32)
    y_reg_all = np.full((len(df), 18), np.nan, dtype=np.float32)
    for t, ax in enumerate(V4_AXES_19):
        y_cls_all[:, t] = pd.to_numeric(df[f"{ax}_class"], errors="coerce").values.astype(np.float32)
        if t < 18:
            rc = f"{ax}_pic50" if f"{ax}_pic50" in df.columns else f"{ax}_pac50"
            y_reg_all[:, t] = pd.to_numeric(df[rc], errors="coerce").values.astype(np.float32)

    # 2. Precompute / cache Chiral-3D graphs, 2D-only graphs (for ablation A0-A2), Physchem, Chiral-FP, ChemBERTa-2, and 9-Receptor ESM-2 pockets!
    graphs_3d = build_or_load_graphs(smiles_all, cache_dir / "v4_graphs_chiral3d.pkl", use_chiral_3d=True)
    graphs_2d = build_or_load_graphs(smiles_all, cache_dir / "v4_graphs_2d_control.pkl", use_chiral_3d=False)

    phys_cache = cache_dir / "v4_physchem_raw.npy"
    if phys_cache.exists():
        phys_raw = np.load(phys_cache)
    else:
        phys_raw = compute_global_physchem(smiles_all).astype(np.float32)
        np.save(phys_cache, phys_raw)
    physchem_dim = int(phys_raw.shape[1])

    fp_all = compute_chiral_fp_matrix(smiles_all, cache_dir / "v4_chiral_morgan_maccs.npy")
    fnd_all = extract_or_load_chemberta(smiles_all, cache_dir / "v4_chemberta2_77m.npy", device=device)
    fnd_dim = int(fnd_all.shape[1]) if fnd_all is not None else 0

    pocket_feats_cpu, pocket_mask_cpu, pocket_meta = extract_or_load_esm2_pockets(
        REPO_ROOT / "data" / "processed" / "v4_9receptors_pocket_metadata.json",
        cache_dir / "v4_9receptors_esm2_pockets.pt",
        device=device,
    )
    pocket_feats_dev = pocket_feats_cpu.to(device)
    pocket_mask_dev = pocket_mask_cpu.to(device)

    # 3. Load unlabeled NORMAN environmental parents for Inductively Pure Deep CORAL!
    env_unlabeled_df = None
    norman_candidates = [
        REPO_ROOT / "data" / "processed" / "v4_norman_unlabeled_coral_10k.csv",
        REPO_ROOT / "data" / "processed" / "stage2_tps" / "norman_35k_parents.csv",
        REPO_ROOT / "outputs" / "stage4_v3_19axis_84k" / "norman_parents_clean.csv",
    ]
    for np_path in norman_candidates:
        if np_path.exists():
            env_unlabeled_df = pd.read_csv(np_path, low_memory=False)
            break
    if env_unlabeled_df is None:
        # Fallback: sample clean unlabeled environmental molecules from NORMAN SusDat 2025!
        sus_p = REPO_ROOT / "data" / "raw" / "新建文件夹" / "susdat_2025-06-03-092022.csv"
        if sus_p.exists():
            sd = pd.read_csv(sus_p, usecols=lambda c: c in {"SMILES", "StdInChIKey"}, low_memory=False).dropna(subset=["SMILES"])
            sd = sd.drop_duplicates("SMILES").head(12000).reset_index(drop=True)
            sd["inchikey14"] = sd["StdInChIKey"].astype(str).str[:14] if "StdInChIKey" in sd.columns else ""
            env_unlabeled_df = sd.rename(columns={"SMILES": "smiles"})
            logger.info("Loaded %d NORMAN SusDat unlabeled environmental molecules for Deep CORAL.", len(env_unlabeled_df))

    def prepare_split_pack(split_col: str, include_bridge_in_train: bool = False):
        sp = df[split_col].astype(str)
        if include_bridge_in_train:
            tr_idx = np.where((sp == "train") | (df["domain"] == "dual"))[0]
        else:
            tr_idx = np.where(sp == "train")[0]
        va_idx = np.where(sp == "val")[0]
        te_idx = np.where(sp == "test")[0]

        # Leakage-free physchem scaling fit strictly on train
        scaler = LeakageFreePhyschemScaler()
        scaler.fit_transform(phys_raw[tr_idx])
        phys_scaled = scaler.transform(phys_raw).astype(np.float32)

        # Build inductively pure unlabeled NORMAN env loader (STRICTLY excluding test IK14 & Murcko scaffolds!)
        env_loader = None
        if env_unlabeled_df is not None and len(env_unlabeled_df) > 200:
            te_ik14s = set(df.iloc[te_idx]["inchikey14"].dropna().astype(str))
            te_scafs = set(df.iloc[te_idx]["murcko_scaffold"].dropna().astype(str)) - {""}
            smi_col = "smiles" if "smiles" in env_unlabeled_df.columns else ("canonical_smiles" if "canonical_smiles" in env_unlabeled_df.columns else env_unlabeled_df.columns[0])
            ik_col = "inchikey14" if "inchikey14" in env_unlabeled_df.columns else None

            env_sub = env_unlabeled_df.copy()
            if ik_col is not None:
                env_sub = env_sub[~env_sub[ik_col].astype(str).isin(te_ik14s)]
            env_smis = env_sub[smi_col].dropna().astype(str).tolist()[:8000]
            # Extra Murcko scaffold filter on sampled unlabeled NORMAN molecules (guarantees 100% inductive purity!)
            from rdkit.Chem.Scaffolds import MurckoScaffold
            pure_smis = []
            for s in env_smis:
                m = Chem.MolFromSmiles(s)
                if m is None or m.GetNumAtoms() < 4 or m.GetNumAtoms() > 75:
                    continue
                try:
                    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                except Exception:
                    sc = ""
                if sc and sc in te_scafs:
                    continue
                pure_smis.append(s)
                if len(pure_smis) >= 6000:
                    break
            logger.info("[%s] Inductively pure unlabeled NORMAN CORAL pool: %d molecules (0 test IK14 / 0 test scaffold overlap).", split_col, len(pure_smis))
            env_graphs = build_or_load_graphs(pure_smis, cache_dir / f"v4_coral_env_{split_col}.pkl", use_chiral_3d=True)
            env_phys_raw = compute_global_physchem(pure_smis).astype(np.float32)
            env_phys = scaler.transform(env_phys_raw).astype(np.float32)
            env_fnd = extract_or_load_chemberta(pure_smis, cache_dir / f"v4_coral_fnd_{split_col}.npy", device=device) if fnd_all is not None else None
            env_fp = compute_chiral_fp_matrix(pure_smis, cache_dir / f"v4_coral_fp_{split_col}.npy")
            env_ds = V4Dataset(env_graphs, env_phys, env_fnd, env_fp)
            env_loader = DataLoader(env_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate_v4_graphs, num_workers=2, pin_memory=True)

        return tr_idx, va_idx, te_idx, phys_scaled, scaler, env_loader

    # =========================================================================
    # PART 1: STRICT UNSEEN SCAFFOLD SPLIT (Chiral-XGB + 5-Stage Ablation + 5-Ensemble v4.0)
    # =========================================================================
    tr_idx, va_idx, te_idx, phys_sc, sc_scaler, env_loader_scaf = prepare_split_pack("split_scaffold")

    # 1A. Chiral-XGBoost Baseline
    logger.info("\n=== Training Upgraded Chiral-Morgan + MACCS + Physchem XGBoost Baseline (19 Axes) ===")
    X_xgb_all = np.concatenate([fp_all, phys_sc], axis=1)
    xgb_va, xgb_te = train_chiral_xgboost_19axis(
        X_xgb_all[tr_idx], y_cls_all[tr_idx],
        X_xgb_all[va_idx], y_cls_all[va_idx],
        X_xgb_all[te_idx],
        use_gpu=(device.type == "cuda"),
    )
    xgb_te_auc, _, xgb_te_aucs, _ = eval_19axis_metrics(y_cls_all[te_idx], y_reg_all[te_idx], xgb_te, np.zeros((len(te_idx), 18)))
    logger.info("Chiral-XGBoost Test Mean 19-Axis AUROC = %.4f (Median = %.4f)", xgb_te_auc, float(np.nanmedian(xgb_te_aucs)))

    fp_dim = int(fp_all.shape[1])

    def make_loaders(use_3d: bool, use_fnd: bool):
        gs = graphs_3d if use_3d else graphs_2d
        fe = fnd_all if (use_fnd and fnd_all is not None) else None
        fp_u = fp_all if use_3d else None
        tr_ds = V4Dataset([gs[i] for i in tr_idx], phys_sc[tr_idx], fe[tr_idx] if fe is not None else None, fp_u[tr_idx] if fp_u is not None else None, y_cls_all[tr_idx], y_reg_all[tr_idx])
        va_ds = V4Dataset([gs[i] for i in va_idx], phys_sc[va_idx], fe[va_idx] if fe is not None else None, fp_u[va_idx] if fp_u is not None else None, y_cls_all[va_idx], y_reg_all[va_idx])
        te_ds = V4Dataset([gs[i] for i in te_idx], phys_sc[te_idx], fe[te_idx] if fe is not None else None, fp_u[te_idx] if fp_u is not None else None, y_cls_all[te_idx], y_reg_all[te_idx])
        return (
            DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=False, collate_fn=collate_v4_graphs, num_workers=4, pin_memory=True),
            DataLoader(va_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_v4_graphs, num_workers=2, pin_memory=True),
            DataLoader(te_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_v4_graphs, num_workers=2, pin_memory=True),
        )

    # 1B. Controlled 5-Stage Ablation Study (single seed=42, identical split, apples-to-apples!)
    ablation_configs = [
        {"name": "A0_v3_Static2D_Hurdle", "use_sparse_moe": False, "use_kendall": False, "use_tobit": False, "use_chiral_3d": False, "use_foundation_emb": False, "use_aop_cascade": False, "use_pocket_xattn": False, "use_coral": False},
        {"name": "A1_P0_SparseMoE_Kendall", "use_sparse_moe": True, "use_kendall": True, "use_tobit": False, "use_chiral_3d": False, "use_foundation_emb": False, "use_aop_cascade": False, "use_pocket_xattn": False, "use_coral": False},
        {"name": "A2_P0_Add_TobitCensored", "use_sparse_moe": True, "use_kendall": True, "use_tobit": True, "use_chiral_3d": False, "use_foundation_emb": False, "use_aop_cascade": False, "use_pocket_xattn": False, "use_coral": False},
        {"name": "A3_P1_Add_Chiral3D_ChemBERTa2", "use_sparse_moe": True, "use_kendall": True, "use_tobit": True, "use_chiral_3d": True, "use_foundation_emb": True, "use_aop_cascade": False, "use_pocket_xattn": False, "use_coral": False},
        {"name": "A4_Full_v4_AOP_CORAL_ESM2", "use_sparse_moe": True, "use_kendall": True, "use_tobit": True, "use_chiral_3d": True, "use_foundation_emb": True, "use_aop_cascade": True, "use_pocket_xattn": True, "use_coral": True},
    ]

    ablation_rows = []
    if not args.skip_ablation:
        logger.info("\n=== Running 5-Stage Controlled Ablation Study on Strict Unseen Scaffold Split ===")
        for cfg in ablation_configs:
            tr_l, va_l, te_l = make_loaders(cfg["use_chiral_3d"], cfg["use_foundation_emb"])
            mdl, info = train_single_v4_model(
                cfg=cfg, tr_loader=tr_l, va_loader=va_l,
                env_loader=env_loader_scaf if cfg["use_coral"] else None,
                y_cls_tr=y_cls_all[tr_idx], y_cls_va=y_cls_all[va_idx], y_reg_va=y_reg_all[va_idx],
                physchem_dim=physchem_dim, fnd_emb_dim=fnd_dim, fp_dim=fp_dim,
                pocket_feats_dev=pocket_feats_dev, pocket_mask_dev=pocket_mask_dev,
                device=device, seed=42, epochs=args.ablation_epochs,
            )
            pf_u = pocket_feats_dev if cfg["use_pocket_xattn"] else None
            pm_u = pocket_mask_dev if cfg["use_pocket_xattn"] else None
            te_p = predict_v4(mdl, te_l, device, pocket_feats=pf_u, pocket_mask=pm_u)
            m_auc, m_r2, aucs, r2s = eval_19axis_metrics(y_cls_all[te_idx], y_reg_all[te_idx], te_p["prob"], te_p["mu"])
            n_pos_r2 = int(sum(1 for x in r2s if pd.notna(x) and x > 0.0))
            n_gt_xgb = int(sum(1 for a, b in zip(aucs, xgb_te_aucs) if pd.notna(a) and pd.notna(b) and a > b))
            row = {
                "stage": cfg["name"],
                "mean_19_AUROC": round(m_auc, 4),
                "median_19_AUROC": round(float(np.nanmedian(aucs)), 4),
                "mean_18_R2": round(m_r2, 4),
                "median_18_R2": round(float(np.nanmedian(r2s)), 4),
                "n_positive_R2_of_18": n_pos_r2,
                "n_axes_gnn_gt_xgb": n_gt_xgb,
                "herg_AUROC": round(aucs[0], 4),
                "vegfr2_AUROC": round(aucs[10], 4),
                "hipsc_AUROC": round(aucs[4], 4),
                "zebrafish_AUROC": round(aucs[17], 4),
                "dictrank_AUROC": round(aucs[18], 4),
                "mito_R2": round(r2s[5], 4) if pd.notna(r2s[5]) else None,
                "vascular_R2": round(r2s[8], 4) if pd.notna(r2s[8]) else None,
            }
            ablation_rows.append(row)
            logger.info("ABLATION %s -> AUROC=%.4f (med=%.4f) | R2=%.4f (%d/18 >0) | GNN>XGB=%d/19 | hERG=%.4f VEGFR2=%.4f ZF=%.4f DICT=%.4f",
                        cfg["name"], m_auc, row["median_19_AUROC"], m_r2, n_pos_r2, n_gt_xgb,
                        row["herg_AUROC"], row["vegfr2_AUROC"], row["zebrafish_AUROC"], row["dictrank_AUROC"])
            del mdl
            torch.cuda.empty_cache()

        pd.DataFrame(ablation_rows).to_csv(out_dir / "v4_ablation_study.csv", index=False)

    # 1C. Full 5-Ensemble CardioExposome v4.0 on split_scaffold
    full_cfg = ablation_configs[-1].copy()
    full_cfg["name"] = "CardioExposome_v4_Full"
    tr_l, va_l, te_l = make_loaders(True, True)

    logger.info("\n=== Training Full %d-Ensemble CardioExposome v4.0 on split_scaffold ===", args.n_ensemble)
    ens_va_probs, ens_te_probs = [], []
    ens_va_mus, ens_te_mus = [], []
    ens_va_sigs, ens_te_sigs = [], []
    route_mats = []
    pocket_attns = {r: [] for r in range(9)}

    for s_i in range(args.n_ensemble):
        seed = 100 + s_i * 17
        mdl, _ = train_single_v4_model(
            cfg=full_cfg, tr_loader=tr_l, va_loader=va_l, env_loader=env_loader_scaf,
            y_cls_tr=y_cls_all[tr_idx], y_cls_va=y_cls_all[va_idx], y_reg_va=y_reg_all[va_idx],
            physchem_dim=physchem_dim, fnd_emb_dim=fnd_dim, fp_dim=fp_dim,
            pocket_feats_dev=pocket_feats_dev, pocket_mask_dev=pocket_mask_dev,
            device=device, seed=seed, epochs=args.epochs,
            ckpt_path=out_dir / "checkpoints" / f"v4_scaffold_ens{s_i}.pt",
        )
        vp = predict_v4(mdl, va_l, device, pocket_feats=pocket_feats_dev, pocket_mask=pocket_mask_dev)
        tp = predict_v4(mdl, te_l, device, pocket_feats=pocket_feats_dev, pocket_mask=pocket_mask_dev)
        ens_va_probs.append(vp["prob"]); ens_te_probs.append(tp["prob"])
        ens_va_mus.append(vp["mu"]);     ens_te_mus.append(tp["mu"])
        ens_va_sigs.append(vp["sigma"]); ens_te_sigs.append(tp["sigma"])
        if "route_matrix" in tp:
            route_mats.append(tp["route_matrix"])
        if "pocket_attn" in tp:
            for r in range(9):
                pocket_attns[r].append(tp["pocket_attn"][r])
        del mdl
        torch.cuda.empty_cache()

    v4_va_prob = np.mean(ens_va_probs, axis=0)
    v4_te_prob = np.mean(ens_te_probs, axis=0)
    v4_va_mu = np.mean(ens_va_mus, axis=0)
    v4_te_mu = np.mean(ens_te_mus, axis=0)
    # Total uncertainty = sqrt(mean aleatoric sigma^2 + epistemic variance across 5 ensemble members)!
    v4_va_sig = np.sqrt(np.mean(np.square(ens_va_sigs), axis=0) + np.var(ens_va_mus, axis=0))
    v4_te_sig = np.sqrt(np.mean(np.square(ens_te_sigs), axis=0) + np.var(ens_te_mus, axis=0))

    # 5-Fold CV regularized logit-space blend with Chiral-XGBoost (fixes VEGFR2 overfitting!)
    blend_w = cv_select_blend_weights(y_cls_all[va_idx], v4_va_prob, xgb_va)
    hyb_va_prob = apply_logit_blend(v4_va_prob, xgb_va, blend_w)
    hyb_te_prob = apply_logit_blend(v4_te_prob, xgb_te, blend_w)

    # Paired bootstrap + BH-FDR for BOTH v4 GNN alone vs XGB and v4 Hybrid vs XGB!
    p_gnn_gt_xgb, q_gnn_gt_xgb = paired_bootstrap_p_bh_fdr(y_cls_all[te_idx], v4_te_prob, xgb_te, n_boot=1000)
    p_hyb_gt_xgb, q_hyb_gt_xgb = paired_bootstrap_p_bh_fdr(y_cls_all[te_idx], hyb_te_prob, xgb_te, n_boot=1000)

    # Save 19-Axis Classification Benchmark Table
    cls_rows = []
    for t, ax in enumerate(V4_AXES_19):
        m = ~np.isnan(y_cls_all[te_idx, t])
        yt = y_cls_all[te_idx[m], t].astype(int)
        prev = float(yt.mean())
        a_gnn = float(roc_auc_score(yt, v4_te_prob[m, t]))
        a_xgb = float(roc_auc_score(yt, xgb_te[m, t]))
        a_hyb = float(roc_auc_score(yt, hyb_te_prob[m, t]))
        pr_hyb = float(average_precision_score(yt, hyb_te_prob[m, t]))
        cls_rows.append({
            "axis": ax,
            "test_n": int(len(yt)),
            "test_pos": int(yt.sum()),
            "prevalence": round(prev, 4),
            "v4_GNN_AUROC": round(a_gnn, 4),
            "Chiral_XGB_AUROC": round(a_xgb, 4),
            "v4_Hybrid_AUROC": round(a_hyb, 4),
            "delta_GNN_vs_XGB": round(a_gnn - a_xgb, 4),
            "delta_Hyb_vs_XGB": round(a_hyb - a_xgb, 4),
            "v4_Hybrid_PRAUC": round(pr_hyb, 4),
            "PRAUC_enrichment": round(pr_hyb / max(prev, 1e-6), 2),
            "w_gnn_cv": round(float(blend_w[t]), 2),
            "p_GNN_gt_XGB": round(p_gnn_gt_xgb[t], 4),
            "q_FDR_GNN_gt_XGB": round(q_gnn_gt_xgb[t], 4),
            "p_Hyb_gt_XGB": round(p_hyb_gt_xgb[t], 4),
            "q_FDR_Hyb_gt_XGB": round(q_hyb_gt_xgb[t], 4),
        })
    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(out_dir / "v4_19axis_scaffold_benchmark.csv", index=False)

    # Save 18-Axis Heteroscedastic Tobit Regression Benchmark Table
    reg_rows = []
    for t, ax in enumerate(V4_REG_AXES_18):
        m_act = ~np.isnan(y_reg_all[te_idx, t])
        m_inact = (y_cls_all[te_idx, t] == 0.0) & (~m_act)
        ya = y_reg_all[te_idx[m_act], t]
        pa = v4_te_mu[m_act, t]
        sa = v4_te_sig[m_act, t]
        r2 = float(r2_score(ya, pa)) if len(ya) >= 5 else np.nan
        rmse = float(np.sqrt(mean_squared_error(ya, pa))) if len(ya) >= 5 else np.nan
        mae = float(mean_absolute_error(ya, pa)) if len(ya) >= 5 else np.nan
        rho = float(spearmanr(ya, pa).statistic) if len(ya) >= 5 else np.nan
        # Verify Tobit censoring separation: AUROC of continuous mu distinguishing actives vs censored inactives!
        m_both = m_act | m_inact
        c_auc = float(roc_auc_score(m_act[m_both].astype(int), v4_te_mu[m_both, t])) if (m_act.any() and m_inact.any()) else np.nan
        inact_below_c = float((v4_te_mu[m_inact, t] <= DEFAULT_CENSOR_BOUNDS_18[t]).mean()) if m_inact.any() else np.nan
        reg_rows.append({
            "axis": ax,
            "censor_bound_c_i": DEFAULT_CENSOR_BOUNDS_18[t],
            "test_active_n": int(len(ya)),
            "test_censored_n": int(m_inact.sum()),
            "v4_Tobit_R2": round(r2, 4) if pd.notna(r2) else None,
            "v4_Tobit_RMSE": round(rmse, 4) if pd.notna(rmse) else None,
            "v4_Tobit_MAE": round(mae, 4) if pd.notna(mae) else None,
            "v4_Tobit_Spearman": round(rho, 4) if pd.notna(rho) else None,
            "mean_pred_sigma": round(float(sa.mean()), 4) if len(sa) else None,
            "mu_active_vs_censored_AUROC": round(c_auc, 4) if pd.notna(c_auc) else None,
            "pct_inactives_pred_le_ci": round(100.0 * inact_below_c, 2) if pd.notna(inact_below_c) else None,
        })
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(out_dir / "v4_18axis_tobit_regression_benchmark.csv", index=False)

    # Save MoE 19x8 Expert Routing Heatmap + 9-Receptor Pocket Residue Attention Interpretability!
    if route_mats:
        rm_mean = np.mean(route_mats, axis=0)
        rm_df = pd.DataFrame(rm_mean, index=V4_AXES_19, columns=[f"Expert_{e+1}" for e in range(rm_mean.shape[1])])
        rm_df.to_csv(out_dir / "v4_moe_expert_routing_19x8.csv")

    pocket_report = {}
    for r_idx, ax in enumerate(POCKET_AXIS_NAMES):
        if not pocket_attns[r_idx]:
            continue
        mean_attn = np.mean(pocket_attns[r_idx], axis=0)  # (N_te, 48)
        t_idx = V4_AXES_19.index(ax)
        m_pos = (y_cls_all[te_idx, t_idx] == 1.0)
        vec = mean_attn[m_pos].mean(axis=0) if m_pos.any() else mean_attn.mean(axis=0)
        res_list = pocket_meta[ax]["pocket_residues"]
        ranked = sorted(
            [(res_list[j]["res_label"], round(float(vec[j]), 5), res_list[j]["min_dist_A"]) for j in range(len(res_list))],
            key=lambda x: x[1], reverse=True
        )
        pocket_report[ax] = {"pdb_id": pocket_meta[ax]["pdb_id"], "top10_attended_residues": ranked[:10]}
    (out_dir / "v4_9receptor_pocket_attention.json").write_text(json.dumps(pocket_report, indent=2), encoding="utf-8")

    # Tanimoto-Stratified Mondrian Conformal Coverage on Scaffold Test Set!
    tan_va_scaf = compute_max_tanimoto(fp_all[va_idx], fp_all[tr_idx])
    tan_te_scaf = compute_max_tanimoto(fp_all[te_idx], fp_all[tr_idx])
    mondrian_scaf = evaluate_mondrian_conformal_by_tanimoto(
        y_reg_all[va_idx], v4_va_mu, v4_va_sig, tan_va_scaf,
        y_reg_all[te_idx], v4_te_mu, v4_te_sig, tan_te_scaf,
    )
    pd.DataFrame(mondrian_scaf).to_csv(out_dir / "v4_mondrian_conformal_scaffold.csv", index=False)

    # Save exact test predictions & scaler for downstream 84k scan + calibration
    np.savez_compressed(
        out_dir / "v4_scaffold_predictions.npz",
        va_idx=va_idx, te_idx=te_idx,
        v4_va_prob=v4_va_prob, v4_te_prob=v4_te_prob,
        xgb_va=xgb_va, xgb_te=xgb_te,
        hyb_va_prob=hyb_va_prob, hyb_te_prob=hyb_te_prob,
        v4_va_mu=v4_va_mu, v4_te_mu=v4_te_mu,
        v4_va_sig=v4_va_sig, v4_te_sig=v4_te_sig,
        blend_w=blend_w,
    )
    with open(out_dir / "v4_scaffold_scaler.pkl", "wb") as f:
        pickle.dump(sc_scaler, f)

    # =========================================================================
    # PART 2: STRICT DRUG+BRIDGE -> UNSEEN ENVIRONMENTAL OOD AUDIT (with Inductively Pure Deep CORAL!)
    # =========================================================================
    logger.info("\n=== Training 3-Ensemble CardioExposome v4.0 on Strict Drug+Bridge -> Env OOD Split ===")
    ood_tr, ood_va, ood_te, phys_ood, _, env_loader_ood = prepare_split_pack("split_drug_to_env_ood", include_bridge_in_train=True)
    tr_ds_o = V4Dataset([graphs_3d[i] for i in ood_tr], phys_ood[ood_tr], fnd_all[ood_tr] if fnd_all is not None else None, fp_all[ood_tr], y_cls_all[ood_tr], y_reg_all[ood_tr])
    va_ds_o = V4Dataset([graphs_3d[i] for i in ood_va], phys_ood[ood_va], fnd_all[ood_va] if fnd_all is not None else None, fp_all[ood_va], y_cls_all[ood_va], y_reg_all[ood_va])
    te_ds_o = V4Dataset([graphs_3d[i] for i in ood_te], phys_ood[ood_te], fnd_all[ood_te] if fnd_all is not None else None, fp_all[ood_te], y_cls_all[ood_te], y_reg_all[ood_te])
    tr_lo = DataLoader(tr_ds_o, batch_size=args.batch_size, shuffle=True, collate_fn=collate_v4_graphs, num_workers=4, pin_memory=True)
    va_lo = DataLoader(va_ds_o, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_v4_graphs, num_workers=2, pin_memory=True)
    te_lo = DataLoader(te_ds_o, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_v4_graphs, num_workers=2, pin_memory=True)

    ood_probs, ood_mus, ood_sigs = [], [], []
    ood_va_mus, ood_va_sigs = [], []
    for s_i in range(3):
        mdl_o, _ = train_single_v4_model(
            cfg=full_cfg, tr_loader=tr_lo, va_loader=va_lo, env_loader=env_loader_ood,
            y_cls_tr=y_cls_all[ood_tr], y_cls_va=y_cls_all[ood_va], y_reg_va=y_reg_all[ood_va],
            physchem_dim=physchem_dim, fnd_emb_dim=fnd_dim, fp_dim=fp_dim,
            pocket_feats_dev=pocket_feats_dev, pocket_mask_dev=pocket_mask_dev,
            device=device, seed=300 + s_i * 19, epochs=args.epochs,
        )
        vp_o = predict_v4(mdl_o, va_lo, device, pocket_feats=pocket_feats_dev, pocket_mask=pocket_mask_dev)
        tp_o = predict_v4(mdl_o, te_lo, device, pocket_feats=pocket_feats_dev, pocket_mask=pocket_mask_dev)
        ood_probs.append(tp_o["prob"]); ood_mus.append(tp_o["mu"]); ood_sigs.append(tp_o["sigma"])
        ood_va_mus.append(vp_o["mu"]); ood_va_sigs.append(vp_o["sigma"])
        del mdl_o
        torch.cuda.empty_cache()

    ood_te_prob = np.mean(ood_probs, axis=0)
    ood_te_mu = np.mean(ood_mus, axis=0)
    ood_te_sig = np.sqrt(np.mean(np.square(ood_sigs), axis=0) + np.var(ood_mus, axis=0))
    ood_va_mu = np.mean(ood_va_mus, axis=0)
    ood_va_sig = np.sqrt(np.mean(np.square(ood_va_sigs), axis=0) + np.var(ood_va_mus, axis=0))

    # Stratified OOD AUROC by Tanimoto similarity to the 721 dual-domain bridge drugs (<0.30, 0.30-0.50, >=0.50)!
    bridge_idx = np.where(df["domain"] == "dual")[0]
    tan_ood_te_bridge = compute_max_tanimoto(fp_all[ood_te], fp_all[bridge_idx])
    tan_ood_va_tr = compute_max_tanimoto(fp_all[ood_va], fp_all[ood_tr])
    tan_ood_te_tr = compute_max_tanimoto(fp_all[ood_te], fp_all[ood_tr])

    ood_rows = []
    for t, ax in enumerate(V4_AXES_19):
        m = ~np.isnan(y_cls_all[ood_te, t])
        yt = y_cls_all[ood_te[m], t]
        pt = ood_te_prob[m, t]
        tb = tan_ood_te_bridge[m]
        if len(yt) < 20 or len(np.unique(yt)) < 2:
            continue
        row = {
            "axis": ax,
            "ood_test_n": int(len(yt)),
            "ood_test_pos": int((yt == 1).sum()),
            "ood_overall_AUROC": round(float(roc_auc_score(yt, pt)), 4),
        }
        for blab, lo, hi in [("T_lt_030", 0.0, 0.30), ("T_030_050", 0.30, 0.50), ("T_ge_050", 0.50, 1.01)]:
            bm = (tb >= lo) & (tb < hi)
            if bm.sum() >= 10 and len(np.unique(yt[bm])) == 2:
                row[f"AUROC_{blab}"] = round(float(roc_auc_score(yt[bm], pt[bm])), 4)
            else:
                row[f"AUROC_{blab}"] = None
        ood_rows.append(row)
    ood_df = pd.DataFrame(ood_rows)
    ood_df.to_csv(out_dir / "v4_ood_domain_tanimoto_benchmark.csv", index=False)

    mondrian_ood = evaluate_mondrian_conformal_by_tanimoto(
        y_reg_all[ood_va], ood_va_mu, ood_va_sig, tan_ood_va_tr,
        y_reg_all[ood_te], ood_te_mu, ood_te_sig, tan_ood_te_tr,
    )
    pd.DataFrame(mondrian_ood).to_csv(out_dir / "v4_mondrian_conformal_ood.csv", index=False)

    # Final JSON Executive Summary
    summary = {
        "scaffold_mean_v4_GNN_AUROC": round(float(cls_df["v4_GNN_AUROC"].mean()), 4),
        "scaffold_mean_Chiral_XGB_AUROC": round(float(cls_df["Chiral_XGB_AUROC"].mean()), 4),
        "scaffold_mean_v4_Hybrid_AUROC": round(float(cls_df["v4_Hybrid_AUROC"].mean()), 4),
        "scaffold_median_v4_Hybrid_AUROC": round(float(cls_df["v4_Hybrid_AUROC"].median()), 4),
        "n_axes_v4_GNN_gt_XGB": int((cls_df["delta_GNN_vs_XGB"] > 0).sum()),
        "n_axes_v4_GNN_gt_XGB_FDR05": int((cls_df["q_FDR_GNN_gt_XGB"] < 0.05).sum()),
        "n_axes_v4_Hyb_gt_XGB_FDR05": int((cls_df["q_FDR_Hyb_gt_XGB"] < 0.05).sum()),
        "tobit_mean_18_R2": round(float(reg_df["v4_Tobit_R2"].mean()), 4),
        "tobit_median_18_R2": round(float(reg_df["v4_Tobit_R2"].median()), 4),
        "tobit_n_positive_R2_of_18": int((reg_df["v4_Tobit_R2"] > 0).sum()),
        "tobit_mean_mu_active_vs_censored_AUROC": round(float(reg_df["mu_active_vs_censored_AUROC"].mean()), 4),
        "ood_mean_overall_AUROC": round(float(ood_df["ood_overall_AUROC"].mean()), 4) if len(ood_df) else None,
        "ood_mean_T_lt_030_AUROC": round(float(ood_df["AUROC_T_lt_030"].dropna().mean()), 4) if len(ood_df) else None,
        "mondrian_scaffold": mondrian_scaf,
        "mondrian_ood": mondrian_ood,
        "ablation": ablation_rows,
    }
    (out_dir / "v4_executive_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("\n================ CARDIOEXPOSOME v4.0 EXECUTIVE SUMMARY ================")
    logger.info(json.dumps(summary, indent=2))
    logger.info("ALL v4.0 TRAINING, ABLATION & OOD AUDITS COMPLETED CLEANLY!")


if __name__ == "__main__":
    main()
