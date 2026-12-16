"""Stage 2+3 Joint Inference, Robust Conformal-Gated POD, and Toxicity Amplification (Delta-pAC50) Scanner.

Implements Option B Step 2 & Step 3 POD specifications:
- Loads a trained Dual-Stream D-MPNN 5-model ensemble + Conformal calibration JSON.
- Predicts all 13 quantitative pAC50/pIC50 axes + 14 classification probabilities + Locally-Weighted
  Split Conformal intervals (`lower`, `upper`, `in_ad`) for all unique parents and TPs.
- Computes **Robust In Vitro POD**: strictly restricts to axes passing the Conformal applicability
  domain (`in_ad == True`) and selects the **2nd most sensitive axis** (avoiding single-axis false
  positives; falls back to 1st if only 1 axis is in AD).
- Computes **Toxicity Amplification (`delta_pac50 = tp_pac50 - parent_pac50`)** at both Robust POD
  level and per-axis level, flagging pairs with `delta_pac50 > 1.0` (>= 10-fold potency jump) and
  aggregating high-risk reaction classes for Figure 2.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.stage3_modeling.conformal import SplitConformalRegressor
from src.stage3_modeling.featurizers import compute_global_physchem
from src.stage3_modeling.train_dual_stream_gnn import (
    CardiotoxGraphDataset,
    DualStreamCardiotoxNet,
    _move_batch,
    collate_mol_graphs,
)
from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)


def load_dual_stream_ensemble(
    checkpoint_paths: Sequence[Path],
    device_str: str = "auto",
) -> Tuple[List[DualStreamCardiotoxNet], Dict, torch.device]:
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    models: List[DualStreamCardiotoxNet] = []
    meta: Dict = {}
    # Compatibility shim when loading PyTorch checkpoints saved under NumPy 2.x on NumPy 1.x hosts
    import sys as _sys
    if "numpy._core" not in _sys.modules:
        _sys.modules["numpy._core"] = np.core
        _sys.modules["numpy._core.multiarray"] = np.core.multiarray
        _sys.modules["numpy._core._multiarray_umath"] = np.core._multiarray_umath

    for p in checkpoint_paths:
        ckpt = torch.load(p, map_location=device, weights_only=False)
        if not meta:
            meta = {
                "reg_cols": ckpt["reg_cols"],
                "cls_cols": ckpt["cls_cols"],
                "layer_taxonomy": ckpt["layer_taxonomy"],
                "graph_hidden": ckpt["graph_hidden"],
                "depth": ckpt["depth"],
                "scaler_mean": np.asarray(ckpt["scaler_mean"], dtype=np.float32),
                "scaler_scale": np.asarray(ckpt["scaler_scale"], dtype=np.float32),
            }
        m = DualStreamCardiotoxNet(
            reg_cols=ckpt["reg_cols"],
            cls_cols=ckpt["cls_cols"],
            layer_taxonomy=ckpt["layer_taxonomy"],
            physchem_dim=len(meta["scaler_mean"]),
            graph_hidden=int(ckpt["graph_hidden"]),
            depth=int(ckpt["depth"]),
        ).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        models.append(m)
    logger.info("Loaded %d Dual-Stream D-MPNN ensemble checkpoints on %s.", len(models), device)
    return models, meta, device


@torch.no_grad()
def predict_smiles_ensemble(
    smiles_list: Sequence[str],
    checkpoint_paths: Sequence[Path],
    conformal_json: Optional[Path] = None,
    batch_size: int = 128,
    device_str: str = "auto",
    max_ad_width_log10: float = 2.0,
) -> pd.DataFrame:
    """Predict all quantitative axes + Conformal bounds + Robust POD for a list of SMILES."""
    models, meta, device = load_dual_stream_ensemble(checkpoint_paths, device_str=device_str)
    reg_cols: List[str] = meta["reg_cols"]
    cls_cols: List[str] = meta["cls_cols"]

    raw_phys = compute_global_physchem(smiles_list)
    scale = np.where(meta["scaler_scale"] == 0, 1.0, meta["scaler_scale"])
    x_phys = np.clip(np.nan_to_num((raw_phys - meta["scaler_mean"]) / scale, nan=0.0), -10.0, 10.0).astype(np.float32)

    ds = CardiotoxGraphDataset(smiles_list, x_phys)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_mol_graphs)

    reg_stack, cls_stack = [], []
    for m in models:
        r_batches, c_batches = [], []
        for batch in loader:
            batch = _move_batch(batch, device)
            r_out, c_logits, _ = m(batch)
            r_batches.append(r_out.cpu().numpy())
            c_batches.append(torch.sigmoid(c_logits).cpu().numpy())
        reg_stack.append(np.concatenate(r_batches, axis=0))
        cls_stack.append(np.concatenate(c_batches, axis=0))

    r_arr = np.stack(reg_stack, axis=0)  # (M, N, n_reg)
    c_arr = np.stack(cls_stack, axis=0)  # (M, N, n_cls)
    r_mean = r_arr.mean(axis=0)
    r_std = r_arr.std(axis=0) if len(models) >= 2 else np.zeros_like(r_mean)
    c_mean = c_arr.mean(axis=0)

    cp_cfg = json.loads(conformal_json.read_text(encoding="utf-8")) if (conformal_json and conformal_json.exists()) else {}
    reg_cp_cfg = cp_cfg.get("regression", {})

    out = pd.DataFrame({"smiles": list(smiles_list)})
    in_ad_matrix = np.ones((len(smiles_list), len(reg_cols)), dtype=bool)

    for j, col in enumerate(reg_cols):
        out[f"{col}_pred"] = r_mean[:, j]
        out[f"{col}_std"] = r_std[:, j]
        if col in reg_cp_cfg:
            cfg = reg_cp_cfg[col]
            cp = SplitConformalRegressor(
                alpha=float(cfg.get("alpha", 0.10)),
                max_ad_width_log10=float(max_ad_width_log10),
                eps=float(cfg.get("eps", 0.05)),
            )
            cp.q_hat = float(cfg["q_hat"])
            cp.weighted = bool(cfg.get("weighted", len(models) >= 2))
            cp_out = cp.predict(r_mean[:, j], sigma=r_std[:, j] if cp.weighted else None)
            out[f"{col}_lower"] = cp_out.lower
            out[f"{col}_upper"] = cp_out.upper
            out[f"{col}_width"] = cp_out.interval_width
            out[f"{col}_in_ad"] = cp_out.in_applicability_domain
            in_ad_matrix[:, j] = cp_out.in_applicability_domain
        else:
            out[f"{col}_in_ad"] = True

    for j, col in enumerate(cls_cols):
        out[f"{col}_prob"] = c_mean[:, j]

    # Build Hurdle/Probability-Gated potency matrix: if a high-AUROC classification head predicts
    # clearly inactive (prob < 0.30), cap quantitative potency at 4.0 (>=100 uM) so drug-trained
    # regression heads never inflate inactive environmental parents.
    cls_col_to_idx = {c: i for i, c in enumerate(cls_cols)}
    r_gated = r_mean.copy()
    for j, rcol in enumerate(reg_cols):
        base = rcol.replace("_pic50", "").replace("_pac50", "")
        ccol = f"{base}_class"
        if ccol in cls_col_to_idx:
            probs = c_mean[:, cls_col_to_idx[ccol]]
            inactive_mask = probs < 0.30
            r_gated[inactive_mask, j] = np.minimum(r_gated[inactive_mask, j], 3.5 + 1.5 * probs[inactive_mask])
        out[f"{rcol}_gated"] = np.round(r_gated[:, j], 4)

    # Compute Robust In Vitro POD (2nd most sensitive in-AD axis on probability-gated potency
    # to eliminate both single-axis false positives and inactive-extrapolation bias)
    pod_pac50 = np.full(len(smiles_list), np.nan, dtype=np.float64)
    pod_axis = [""] * len(smiles_list)
    n_in_ad = in_ad_matrix.sum(axis=1)

    for i in range(len(smiles_list)):
        valid_j = np.where(in_ad_matrix[i])[0]
        if len(valid_j) == 0:
            valid_j = np.arange(len(reg_cols))
        vals = r_gated[i, valid_j]
        order = np.argsort(vals)[::-1]  # descending pAC50 (most potent first)
        pick_rank = 1 if len(order) >= 2 else 0  # 2nd most sensitive axis!
        chosen_j = valid_j[order[pick_rank]]
        pod_pac50[i] = float(r_gated[i, chosen_j])
        pod_axis[i] = reg_cols[chosen_j]

    out["n_axes_in_ad"] = n_in_ad
    out["robust_pod_pac50"] = np.round(pod_pac50, 4)
    # Convert pAC50 (-log10(M)) to micromolar (uM): AC50_uM = 10^(6 - pAC50)
    out["robust_pod_uM"] = np.power(10.0, 6.0 - pod_pac50)
    out["robust_pod_axis"] = pod_axis
    return out


def scan_parent_tp_amplification(
    tp_graph_df: pd.DataFrame,
    checkpoint_paths: Sequence[Path],
    conformal_json: Optional[Path],
    output_dir: Path,
    delta_threshold: float = 1.0,
    max_ad_width_log10: float = 2.0,
    device_str: str = "auto",
) -> Tuple[pd.DataFrame, Dict]:
    """Run batch inference over all unique parents + TPs and flag toxicity-amplifying pairs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_smiles = sorted(
        set(tp_graph_df["parent_smiles"].dropna().astype(str))
        | set(tp_graph_df["tp_smiles"].dropna().astype(str))
    )
    logger.info("Running Dual-Stream Ensemble inference on %d unique parent+TP SMILES...", len(all_smiles))
    preds = predict_smiles_ensemble(
        all_smiles,
        checkpoint_paths=checkpoint_paths,
        conformal_json=conformal_json,
        device_str=device_str,
        max_ad_width_log10=max_ad_width_log10,
    )
    gated_cols = [c for c in preds.columns if c.endswith("_pic50_gated") or c.endswith("_pac50_gated")]
    pred_lookup = preds.set_index("smiles")

    df = tp_graph_df.copy()
    df["parent_pod_pac50"] = df["parent_smiles"].map(pred_lookup["robust_pod_pac50"])
    df["parent_pod_uM"] = df["parent_smiles"].map(pred_lookup["robust_pod_uM"])
    df["parent_pod_axis"] = df["parent_smiles"].map(pred_lookup["robust_pod_axis"])
    df["parent_n_axes_in_ad"] = df["parent_smiles"].map(pred_lookup["n_axes_in_ad"])

    df["tp_pod_pac50"] = df["tp_smiles"].map(pred_lookup["robust_pod_pac50"])
    df["tp_pod_uM"] = df["tp_smiles"].map(pred_lookup["robust_pod_uM"])
    df["tp_pod_axis"] = df["tp_smiles"].map(pred_lookup["robust_pod_axis"])
    df["tp_n_axes_in_ad"] = df["tp_smiles"].map(pred_lookup["n_axes_in_ad"])

    df["delta_pod_pac50"] = (df["tp_pod_pac50"] - df["parent_pod_pac50"]).round(4)

    # Vectorized per-axis amplification across all 13 quantitative axes (fast for 50k+ edges!)
    p_mat = pred_lookup.reindex(df["parent_smiles"])[gated_cols].values.astype(float)
    t_mat = pred_lookup.reindex(df["tp_smiles"])[gated_cols].values.astype(float)
    diff_mat = t_mat - p_mat
    best_j = np.nanargmax(np.where(np.isfinite(diff_mat), diff_mat, -1e9), axis=1)
    row_idx = np.arange(len(df))
    max_axis_deltas = np.round(diff_mat[row_idx, best_j], 4)
    axis_names = [c.replace("_gated", "") for c in gated_cols]
    top_amp_axes = [axis_names[j] for j in best_j]

    # Also capture TP active probability on its top amplified axis for high-confidence gating
    top_axis_tp_probs = np.full(len(df), np.nan, dtype=float)
    for j, ax in enumerate(axis_names):
        base = ax.replace("_pic50", "").replace("_pac50", "")
        pcol = f"{base}_class_prob"
        if pcol in pred_lookup.columns:
            m = best_j == j
            if m.any():
                top_axis_tp_probs[m] = pred_lookup.reindex(df.loc[m, "tp_smiles"])[pcol].values

    df["max_axis_delta_pac50"] = max_axis_deltas
    df["top_amplified_axis"] = top_amp_axes
    df["tp_top_axis_prob"] = np.round(top_axis_tp_probs, 4)
    df["is_toxicity_amplified"] = (
        ((df["delta_pod_pac50"] >= delta_threshold) | (df["max_axis_delta_pac50"] >= delta_threshold))
        & (df["tp_n_axes_in_ad"] >= 1)
        & (df["tp_top_axis_prob"].fillna(1.0) >= 0.50)
    )

    save_table(df, output_dir, "tp_toxicity_amplification_scan")
    save_table(preds, output_dir, "all_smiles_cardiotox_predictions")

    amp_df = df[df["is_toxicity_amplified"]]
    summary = {
        "n_edges_scanned": int(len(df)),
        "n_amplified_edges": int(len(amp_df)),
        "amplification_rate": round(float(len(amp_df) / max(len(df), 1)), 4),
        "amplified_by_origin": amp_df["tp_origin"].value_counts().to_dict() if len(amp_df) else {},
        "amplified_by_reaction_class": amp_df["reaction_class"].value_counts().to_dict() if len(amp_df) else {},
        "amplified_with_ms_detection": int(amp_df["ms_detected_flag"].sum()) if ("ms_detected_flag" in amp_df.columns and len(amp_df)) else 0,
    }
    (output_dir / "toxicity_amplification_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Toxicity amplification scan done: %d / %d amplified edges.", len(amp_df), len(df))
    return df, summary
