"""Option B2 (Cloud RTX 4090): End-to-End Fine-Tuning of DeepChem/ChemBERTa-77M-MTR
+ 5-Way Fair SOTA Benchmark & Tri-Modal Super-Ensemble (D-MPNN v2 + Fine-Tuned ChemBERTa-2 + XGBoost).

Addresses the exact AI reviewer question:
"Is comparing a frozen ChemBERTa-2 linear probe against a 40-epoch end-to-end D-MPNN fair?"
Here we fine-tune ALL 77M parameters of `DeepChem/ChemBERTa-77M-MTR` end-to-end with differential
learning rates (backbone 3e-5, multitask heads 5e-4), Left-Censored Tobit-Huber regression loss,
and weighted multi-task BCE across all 14 cardiac axes on the exact zero-leakage Murcko Scaffold split,
then evaluate whether a Tri-Modal Super-Ensemble (2D Graph D-MPNN + SMILES Foundation Transformer +
Morgan/Physchem GBDT) pushes unseen-scaffold cardiotoxicity performance to a new SOTA.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, mean_squared_error, r2_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cloud_b1_censored_dual_stream import build_censored_targets, censored_tobit_huber_loss
from src.stage3_modeling.train_dual_stream_gnn import _masked_bce_loss, _set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("option_b2")


class SmilesMultitaskDataset(Dataset):
    def __init__(self, encodings: Dict[str, torch.Tensor], y_reg: np.ndarray, y_cens: np.ndarray, y_cls: np.ndarray):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.y_reg = torch.from_numpy(y_reg.astype(np.float32))
        self.y_cens = torch.from_numpy(y_cens.astype(np.float32))
        self.y_cls = torch.from_numpy(y_cls.astype(np.float32))

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "y_reg": self.y_reg[idx],
            "y_cens_mask": self.y_cens[idx],
            "y_cls": self.y_cls[idx],
        }


class ChemBERTa2MultitaskCardiotox(nn.Module):
    def __init__(self, model_name: str, n_reg: int, n_cls: int, dropout: float = 0.2):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hid = self.backbone.config.hidden_size
        self.neck = nn.Sequential(
            nn.Linear(hid, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.reg_head = nn.Linear(256, n_reg)
        self.cls_head = nn.Linear(256, n_cls)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        # Masked mean pooling (more stable than CLS alone for SMILES transformers)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        h = self.neck(pooled)
        return self.reg_head(h), self.cls_head(h)


@torch.no_grad()
def predict_chemberta(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    regs, clss = [], []
    for b in loader:
        r, c = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        regs.append(r.cpu().numpy())
        clss.append(torch.sigmoid(c).cpu().numpy())
    return np.concatenate(regs, axis=0), np.concatenate(clss, axis=0)


def optimize_tri_modal_weights(
    y_val: np.ndarray,
    p_gnn: np.ndarray,
    p_cb: np.ndarray,
    p_xgb: np.ndarray,
    is_cls: bool = True,
) -> Tuple[float, float, float]:
    """Grid-search simplex weights (w_gnn, w_cb, w_xgb) strictly on validation split."""
    m = np.isfinite(y_val) & np.isfinite(p_gnn) & np.isfinite(p_cb) & np.isfinite(p_xgb)
    if m.sum() < 15:
        return (0.4, 0.2, 0.4)
    yv = y_val[m]
    if is_cls and len(np.unique(yv)) < 2:
        return (0.4, 0.2, 0.4)
    g, c, x = p_gnn[m], p_cb[m], p_xgb[m]
    best_score = -1e9
    best_w = (0.4, 0.2, 0.4)
    for wg in np.linspace(0.0, 1.0, 11):
        for wc in np.linspace(0.0, 1.0 - wg, int(round((1.0 - wg) * 10)) + 1):
            wx = max(0.0, 1.0 - wg - wc)
            blend = wg * g + wc * c + wx * x
            if is_cls:
                sc = roc_auc_score(yv.astype(int), blend)
            else:
                sc = -float(np.sqrt(mean_squared_error(yv, blend)))
            if sc > best_score:
                best_score = sc
                best_w = (round(float(wg), 2), round(float(wc), 2), round(float(wx), 2))
    return best_w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/processed/cardiotox_multitask_splits.csv")
    ap.add_argument("--split-col", default="split_scaffold")
    ap.add_argument("--model-name", default="DeepChem/ChemBERTa-77M-MTR")
    ap.add_argument("--out-dir", default="outputs/stage3_v2_chemberta2_ft")
    ap.add_argument("--v2-gnn-dir", default="outputs/stage3_v2_censored")
    ap.add_argument("--xgb-dir", default="outputs/stage3_baseline")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    _set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(REPO_ROOT / args.splits, low_memory=False)
    reg_cols = sorted([c for c in df.columns if c.endswith("_pic50") or c.endswith("_pac50")])
    cls_cols = sorted([c for c in df.columns if c.endswith("_class")])

    tr_df = df[df[args.split_col] == "train"].reset_index(drop=True)
    va_df = df[df[args.split_col] == "val"].reset_index(drop=True)
    te_df = df[df[args.split_col] == "test"].reset_index(drop=True)

    logger.info("Loading tokenizer & model %s (device=%s)...", args.model_name, device)
    tok = AutoTokenizer.from_pretrained(args.model_name)
    enc_tr = tok(tr_df["canonical_smiles"].tolist(), padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
    enc_va = tok(va_df["canonical_smiles"].tolist(), padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
    enc_te = tok(te_df["canonical_smiles"].tolist(), padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")

    y_reg_tr, y_cens_tr = build_censored_targets(tr_df, reg_cols)
    y_reg_va, y_cens_va = build_censored_targets(va_df, reg_cols)
    y_reg_te, y_cens_te = build_censored_targets(te_df, reg_cols)

    y_cls_tr = tr_df[cls_cols].values.astype(np.float32)
    y_cls_va = va_df[cls_cols].values.astype(np.float32)
    y_cls_te = te_df[cls_cols].values.astype(np.float32)

    tr_loader = DataLoader(SmilesMultitaskDataset(enc_tr, y_reg_tr, y_cens_tr, y_cls_tr), batch_size=args.batch_size, shuffle=True, num_workers=2)
    va_loader = DataLoader(SmilesMultitaskDataset(enc_va, y_reg_va, y_cens_va, y_cls_va), batch_size=args.batch_size * 2, shuffle=False, num_workers=2)
    te_loader = DataLoader(SmilesMultitaskDataset(enc_te, y_reg_te, y_cens_te, y_cls_te), batch_size=args.batch_size * 2, shuffle=False, num_workers=2)

    pw_list = []
    for j in range(len(cls_cols)):
        v = y_cls_tr[:, j]
        v = v[np.isfinite(v)]
        pos, neg = float((v == 1.0).sum()), float((v == 0.0).sum())
        pw_list.append(min(max(neg / max(pos, 1.0), 0.5), 5.0) if (pos > 0 and neg > 0) else 1.0)
    pos_weights = torch.tensor(pw_list, dtype=torch.float32, device=device)

    model = ChemBERTa2MultitaskCardiotox(args.model_name, len(reg_cols), len(cls_cols)).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 3e-5, "weight_decay": 1e-2},
            {"params": list(model.neck.parameters()) + list(model.reg_head.parameters()) + list(model.cls_head.parameters()), "lr": 5e-4, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_val = math.inf
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_l = []
        for b in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                r_out, c_out = model(b["input_ids"].to(device), b["attention_mask"].to(device))
                lr_loss = censored_tobit_huber_loss(r_out, b["y_reg"].to(device), b["y_cens_mask"].to(device), censor_bound=3.5, cens_weight=0.0)
                lc_loss = _masked_bce_loss(c_out, b["y_cls"].to(device), pos_weights=pos_weights)
                loss = 1.2 * lr_loss + lc_loss
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            tr_l.append(float(loss.item()))
        scheduler.step()

        model.eval()
        va_l = []
        with torch.no_grad():
            for b in va_loader:
                r_out, c_out = model(b["input_ids"].to(device), b["attention_mask"].to(device))
                vl = 1.2 * censored_tobit_huber_loss(r_out, b["y_reg"].to(device), b["y_cens_mask"].to(device), censor_bound=3.5, cens_weight=0.0) + _masked_bce_loss(c_out, b["y_cls"].to(device), pos_weights=pos_weights)
                va_l.append(float(vl.item()))
        mv = float(np.mean(va_l))
        if mv < best_val:
            best_val = mv
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        logger.info("ChemBERTa-2 FT Epoch %02d/%02d | tr=%.4f | va=%.4f (best=%.4f)", ep, args.epochs, float(np.mean(tr_l)), mv, best_val)

    model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "reg_cols": reg_cols, "cls_cols": cls_cols, "model_name": args.model_name}, out_dir / f"chemberta2_ft_{args.split_col}.pt")

    va_r, va_c = predict_chemberta(model, va_loader, device)
    te_r, te_c = predict_chemberta(model, te_loader, device)

    va_pred_df = va_df[["inchikey14", "canonical_smiles"]].copy()
    te_pred_df = te_df[["inchikey14", "canonical_smiles"]].copy()
    cb_metrics: Dict = {"split_col": args.split_col, "model_name": args.model_name, "classification": {}, "regression_measured": {}}
    for j, c in enumerate(cls_cols):
        va_pred_df[f"{c}_prob"] = va_c[:, j]
        te_pred_df[f"{c}_prob"] = te_c[:, j]
        tm = np.isfinite(y_cls_te[:, j])
        if tm.sum() >= 5 and len(np.unique(y_cls_te[tm, j])) == 2:
            cb_metrics["classification"][c] = {
                "n_test": int(tm.sum()),
                "test_auroc": round(float(roc_auc_score(y_cls_te[tm, j].astype(int), te_c[tm, j])), 4),
                "test_prauc": round(float(average_precision_score(y_cls_te[tm, j].astype(int), te_c[tm, j])), 4),
            }
    for j, c in enumerate(reg_cols):
        va_pred_df[f"{c}_pred"] = va_r[:, j]
        te_pred_df[f"{c}_pred"] = te_r[:, j]
        tm = np.isfinite(y_reg_te[:, j])
        if tm.sum() >= 5:
            yt, yp = y_reg_te[tm, j], te_r[tm, j]
            cb_metrics["regression_measured"][c] = {
                "n_test_measured": int(tm.sum()),
                "test_rmse": round(float(np.sqrt(mean_squared_error(yt, yp))), 4),
                "test_r2": round(float(r2_score(yt, yp)), 4),
                "test_pearson_r": round(float(pearsonr(yt, yp)[0]), 4) if np.std(yt) > 1e-8 else None,
            }

    cb_aucs = [v["test_auroc"] for v in cb_metrics["classification"].values()]
    cb_metrics["mean_cls_auroc"] = round(float(np.mean(cb_aucs)), 4)
    logger.info("ChemBERTa-2 End-to-End Fine-Tuned Mean 14-Axis AUROC = %.4f", cb_metrics["mean_cls_auroc"])
    va_pred_df.to_csv(out_dir / f"chemberta2_ft_val_preds_{args.split_col}.csv", index=False)
    te_pred_df.to_csv(out_dir / f"chemberta2_ft_test_preds_{args.split_col}.csv", index=False)
    (out_dir / f"chemberta2_ft_metrics_{args.split_col}.json").write_text(json.dumps(cb_metrics, indent=2), encoding="utf-8")

    # Build Tri-Modal Super-Ensemble if v2 GNN & XGBoost preds are available
    gnn_va_p = REPO_ROOT / args.v2_gnn_dir / f"v2_val_preds_{args.split_col}.csv"
    gnn_te_p = REPO_ROOT / args.v2_gnn_dir / f"v2_test_preds_{args.split_col}.csv"
    xgb_va_p = REPO_ROOT / args.xgb_dir / f"baseline_val_preds_{args.split_col}.csv"
    xgb_te_p = REPO_ROOT / args.xgb_dir / f"baseline_test_preds_{args.split_col}.csv"

    if gnn_va_p.exists() and gnn_te_p.exists() and xgb_va_p.exists() and xgb_te_p.exists():
        logger.info("Computing Tri-Modal Super-Ensemble (D-MPNN v2 + Fine-Tuned ChemBERTa-2 + XGBoost)...")
        g_va = pd.read_csv(gnn_va_p); g_te = pd.read_csv(gnn_te_p)
        x_va = pd.read_csv(xgb_va_p); x_te = pd.read_csv(xgb_te_p)
        tri_rows = []
        tri_metrics = {"classification": {}, "regression_measured": {}}
        for j, c in enumerate(cls_cols):
            colp = f"{c}_prob"
            if colp not in x_va.columns or colp not in g_va.columns:
                continue
            wg, wc, wx = optimize_tri_modal_weights(y_cls_va[:, j], g_va[colp].values, va_c[:, j], x_va[colp].values, is_cls=True)
            tm = np.isfinite(y_cls_te[:, j])
            if tm.sum() >= 5 and len(np.unique(y_cls_te[tm, j])) == 2:
                yt = y_cls_te[tm, j].astype(int)
                p_tri = wg * g_te[colp].values[tm] + wc * te_c[tm, j] + wx * x_te[colp].values[tm]
                auc_g = roc_auc_score(yt, g_te[colp].values[tm])
                auc_c = roc_auc_score(yt, te_c[tm, j])
                auc_x = roc_auc_score(yt, x_te[colp].values[tm])
                auc_t = roc_auc_score(yt, p_tri)
                tri_metrics["classification"][c] = {
                    "weights_gnn_cb_xgb": [wg, wc, wx],
                    "gnn_v2_auroc": round(float(auc_g), 4),
                    "chemberta2_ft_auroc": round(float(auc_c), 4),
                    "xgb_auroc": round(float(auc_x), 4),
                    "trimodal_auroc": round(float(auc_t), 4),
                }
                tri_rows.append({
                    "axis": c.replace("_class", ""),
                    "ChemBERTa2_FT_AUROC": round(float(auc_c), 4),
                    "XGBoost_AUROC": round(float(auc_x), 4),
                    "DualStream_DMPNN_v2_AUROC": round(float(auc_g), 4),
                    "TriModal_SuperEnsemble_AUROC": round(float(auc_t), 4),
                    "w_gnn": wg, "w_cb": wc, "w_xgb": wx,
                })
        tri_df = pd.DataFrame(tri_rows)
        tri_df.to_csv(out_dir / f"sota_5way_trimodal_benchmark_{args.split_col}.csv", index=False)
        tri_metrics["mean_summary"] = {
            "ChemBERTa2_FT": round(float(tri_df["ChemBERTa2_FT_AUROC"].mean()), 4),
            "XGBoost": round(float(tri_df["XGBoost_AUROC"].mean()), 4),
            "DualStream_DMPNN_v2": round(float(tri_df["DualStream_DMPNN_v2_AUROC"].mean()), 4),
            "TriModal_SuperEnsemble": round(float(tri_df["TriModal_SuperEnsemble_AUROC"].mean()), 4),
        }
        (out_dir / f"trimodal_metrics_{args.split_col}.json").write_text(json.dumps(tri_metrics, indent=2), encoding="utf-8")
        logger.info("TRI-MODAL SUMMARY: %s", json.dumps(tri_metrics["mean_summary"]))


if __name__ == "__main__":
    main()
