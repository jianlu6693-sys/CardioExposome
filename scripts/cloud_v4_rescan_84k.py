"""CardioExposome v4.0 GPU 84,511-Edge Dark-Matter Bioactivation Rescan.

Replaces v3.1 two-stage Hurdle (uniform 3.5 floor) with v4.0 end-to-end Heteroscedastic Tobit
continuous potency (mu_i, sigma_i) + Chiral-3D graphs + ChemBERTa-2 + 9-Receptor ESM-2 Pockets
+ Tanimoto >= 0.30 Applicability Domain Guardrail.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, Descriptors
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cloud_v4_train_and_ablation import (
    V4Dataset,
    build_or_load_graphs,
    extract_or_load_chemberta,
    extract_or_load_esm2_pockets,
    predict_v4,
)
from src.stage3_modeling.cardioexposome_v4_net import (
    DEFAULT_CENSOR_BOUNDS_18,
    V4_REG_AXES_18,
    CardioExposomeV4Net,
    collate_v4_graphs,
)
from src.stage3_modeling.featurizers import compute_global_physchem

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("cardioexposome_v4_84k")
PROTON_MASS = 1.007276466812


def compute_morgan_2048_chiral(smiles_list: List[str]) -> np.ndarray:
    arr = np.zeros((len(smiles_list), 2048), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, useChirality=True)
        DataStructs.ConvertToNumpyArray(fp, arr[i])
    return arr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4_dir", default="outputs/v4_architecture_overhaul")
    parser.add_argument("--edges", default="outputs/stage4_mega_darkmatter/mega_tps_with_ms_and_seem3.csv")
    parser.add_argument("--out_dir", default="outputs/stage4_v4_19axis_84k")
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v4_dir = REPO_ROOT / args.v4_dir
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = v4_dir / "cache"

    edges_p = REPO_ROOT / args.edges
    if not edges_p.exists() and edges_p.with_suffix(".csv.gz").exists():
        edges_p = edges_p.with_suffix(".csv.gz")
    edges = pd.read_csv(edges_p, low_memory=False)
    uniq_smis = sorted(set(edges["parent_smiles"].dropna().astype(str)) | set(edges["tp_smiles"].dropna().astype(str)))
    smi_to_idx = {s: i for i, s in enumerate(uniq_smis)}
    logger.info("v4.0 Dark-Matter Scan: %d edges across %d unique molecules on %s", len(edges), len(uniq_smis), device)

    # Load scaler, 9-receptor ESM-2 pockets, and 5-Ensemble checkpoints
    with open(v4_dir / "v4_scaffold_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    pocket_feats, pocket_mask, _ = extract_or_load_esm2_pockets(
        REPO_ROOT / "data" / "processed" / "v4_9receptors_pocket_metadata.json",
        cache_dir / "v4_9receptors_esm2_pockets.pt",
        device=device,
    )
    pocket_feats = pocket_feats.to(device)
    pocket_mask = pocket_mask.to(device)

    # Build Chiral-3D graphs + Physchem + ChemBERTa-2 for all unique molecules (cached!)
    graphs = build_or_load_graphs(uniq_smis, cache_dir / "v4_84k_graphs_chiral3d.pkl", use_chiral_3d=True)
    phys_raw = compute_global_physchem(uniq_smis).astype(np.float32)
    phys_sc = scaler.transform(phys_raw).astype(np.float32)
    fnd_all = extract_or_load_chemberta(uniq_smis, cache_dir / "v4_84k_chemberta2.npy", device=device, batch_size=512)
    fnd_dim = int(fnd_all.shape[1]) if fnd_all is not None else 0
    from scripts.cloud_v4_train_and_ablation import compute_chiral_fp_matrix
    fp_all = compute_chiral_fp_matrix(uniq_smis, cache_dir / "v4_84k_chiral_morgan_maccs.npy")
    fp_dim = int(fp_all.shape[1])

    ds = V4Dataset(graphs, phys_sc, fnd_all, fp_all)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_v4_graphs, num_workers=4, pin_memory=True)

    ckpt_paths = sorted((v4_dir / "checkpoints").glob("v4_scaffold_ens*.pt"))
    assert len(ckpt_paths) > 0, f"No checkpoints found in {v4_dir / 'checkpoints'}"

    probs_ens, mus_ens, sigs_ens = [], [], []
    for cp in ckpt_paths:
        obj = torch.load(cp, map_location="cpu")
        cfg = obj["cfg"]
        mdl = CardioExposomeV4Net(
            physchem_dim=phys_sc.shape[1],
            fnd_emb_dim=fnd_dim if cfg["use_foundation_emb"] else 0,
            fp_dim=fp_dim if cfg["use_chiral_3d"] else 0,
            pocket_in_dim=int(pocket_feats.size(-1)) if cfg["use_pocket_xattn"] else 0,
            hidden_dim=cfg.get("hidden_dim", 256),
            n_experts=cfg.get("n_experts", 8),
            use_sparse_moe=cfg["use_sparse_moe"],
            use_kendall=cfg["use_kendall"],
            use_tobit=cfg["use_tobit"],
            use_chiral_3d=cfg["use_chiral_3d"],
            use_foundation_emb=cfg["use_foundation_emb"],
            use_aop_cascade=cfg["use_aop_cascade"],
            use_pocket_xattn=cfg["use_pocket_xattn"],
            censor_bounds=DEFAULT_CENSOR_BOUNDS_18,
        ).to(device)
        mdl.load_state_dict(obj["state_dict"])
        pred = predict_v4(mdl, loader, device, pocket_feats=pocket_feats, pocket_mask=pocket_mask)
        probs_ens.append(pred["prob"])
        mus_ens.append(pred["mu"])
        sigs_ens.append(pred["sigma"])
        del mdl
        torch.cuda.empty_cache()

    probs = np.mean(probs_ens, axis=0)  # (U, 19)
    mus = np.mean(mus_ens, axis=0)      # (U, 18) — continuous Tobit latent potency (NO 3.5 floor!)
    tot_sig = np.sqrt(np.mean(np.square(sigs_ens), axis=0) + np.var(mus_ens, axis=0))  # (U, 18)

    p_idx = np.array([smi_to_idx[s] for s in edges["parent_smiles"].astype(str)])
    t_idx = np.array([smi_to_idx[s] for s in edges["tp_smiles"].astype(str)])

    # Direct continuous Tobit bioactivation delta_mu = mu_TP - mu_Parent (zero artificial 3.5 truncation!)
    c_bounds = np.array(DEFAULT_CENSOR_BOUNDS_18, dtype=np.float32)[None, :]
    delta_mat = mus[t_idx] - mus[p_idx]  # (E, 18)
    # Require TP to be active (prob >= 0.50 AND mu_TP >= c_i + 0.3) to prevent noise inflation in deep inactive zone
    valid_tp_act = (probs[t_idx, :18] >= 0.50) & (mus[t_idx] >= (c_bounds + 0.30))
    masked_delta = np.where(valid_tp_act, delta_mat, -99.0)
    best_j = np.argmax(masked_delta, axis=1)
    max_delta = masked_delta[np.arange(len(edges)), best_j]
    tp_top_mu = mus[t_idx, best_j]
    par_top_mu = mus[p_idx, best_j]
    tp_top_prob = probs[t_idx, best_j]
    par_top_prob = probs[p_idx, best_j]
    tp_top_sig = tot_sig[t_idx, best_j]

    # 2nd-most-potent active axis POD
    pod_sorted = np.sort(mus, axis=1)[:, ::-1]
    pod_2nd = pod_sorted[:, 1]

    edges["parent_pod_pac50"] = np.round(pod_2nd[p_idx], 4)
    edges["tp_pod_pac50"] = np.round(pod_2nd[t_idx], 4)
    edges["delta_pod_pac50"] = np.round(pod_2nd[t_idx] - pod_2nd[p_idx], 4)
    edges["top_amplified_axis"] = [V4_REG_AXES_18[j] for j in best_j]
    edges["parent_top_axis_pac50"] = np.round(par_top_mu, 4)
    edges["tp_top_axis_pac50"] = np.round(tp_top_mu, 4)
    edges["parent_top_axis_prob"] = np.round(par_top_prob, 4)
    edges["tp_top_axis_prob"] = np.round(tp_top_prob, 4)
    edges["max_delta_pac50"] = np.round(max_delta, 4)
    edges["tp_top_axis_total_sigma"] = np.round(tp_top_sig, 4)
    edges["is_inactive_to_active_switch"] = (par_top_prob < 0.50) & (tp_top_prob >= 0.50)
    edges["is_amplified"] = (max_delta >= 0.80) & valid_tp_act[np.arange(len(edges)), best_j]

    amp = edges[edges["is_amplified"]].copy()
    # Applicability Domain Guardrail (Tanimoto >= 0.30 to axis training actives)
    train_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_v4_chiral_19axis_splits.csv", low_memory=False)
    train_df = train_df[train_df["split_scaffold"] == "train"].reset_index(drop=True)
    fp_amp = compute_morgan_2048_chiral(amp["tp_smiles"].astype(str).tolist())
    fp_amp_bits = fp_amp.sum(axis=1)
    max_tan = np.zeros(len(amp), dtype=np.float32)
    amp_axes = amp["top_amplified_axis"].astype(str).values
    for ax_nm in np.unique(amp_axes):
        cc = f"{ax_nm}_class"
        if cc not in train_df.columns:
            continue
        act_smis = train_df.loc[train_df[cc] == 1, "canonical_smiles"].dropna().astype(str).tolist()
        if not act_smis:
            continue
        fp_act = compute_morgan_2048_chiral(act_smis)
        act_bits = fp_act.sum(axis=1)
        idx_ax = np.where(amp_axes == ax_nm)[0]
        inter = fp_amp[idx_ax] @ fp_act.T
        union = fp_amp_bits[idx_ax, None] + act_bits[None, :] - inter
        max_tan[idx_ax] = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0).max(axis=1)

    amp["tp_max_tanimoto_to_axis_actives"] = np.round(max_tan, 4)
    amp["in_tanimoto_ad_030"] = amp["tp_max_tanimoto_to_axis_actives"] >= 0.30
    amp["in_tanimoto_ad_025"] = amp["tp_max_tanimoto_to_axis_actives"] >= 0.25

    # Attach locked zero-leakage v4.0 confidence tier per top_amplified_axis
    tier_map = {
        "cav12": "Tier A", "sympathomimetic_agonist": "Tier A", "herg": "Tier A",
        "ca_signaling": "Tier A", "ahr": "Tier A",
        "vegfr_angiogenesis": "Tier B", "oxidative_stress": "Tier B", "thyroid_endocrine_cardiac": "Tier B",
        "nav15": "Tier B", "hipsc_cm_functional": "Tier B", "er_stress_apoptosis": "Tier B",
        "htr2b_valvulopathy": "Tier B",
        "pparg_agonist": "Tier C", "inflammation_fibrosis": "Tier C", "vascular_endothelial": "Tier C",
        "zebrafish_cardio": "Tier C", "thrombosis_coagulation": "Tier C", "mito_mmp": "Tier C",
    }
    amp["v4_confidence_tier"] = amp["top_amplified_axis"].map(tier_map).fillna("Tier C")
    # Also compute exact [M+H]+ m/z for ALL amplified edges so HRMS suspect screening works everywhere
    all_mzs = []
    for smi in amp["tp_smiles"]:
        m = Chem.MolFromSmiles(str(smi))
        all_mzs.append(round(float(Descriptors.ExactMolWt(m)) + PROTON_MASS, 5) if m else np.nan)
    amp["hrms_mz_pos_MH"] = all_mzs

    amp_l34 = amp[amp["ms_external_hrms_flag"] == True].sort_values("max_delta_pac50", ascending=False).reset_index(drop=True)
    amp_l5 = amp[amp["ms_external_hrms_flag"] != True].sort_values("max_delta_pac50", ascending=False).reset_index(drop=True)

    amp.to_csv(out_dir / "v4_full84k_all_amplified_edges.csv", index=False)
    amp_l34.to_csv(out_dir / "v4_full84k_level34_suspect_amplified.csv", index=False)

    # Top-100 non-pharma Level-5 HRMS suspect targets in AD (T>=0.30) restricted to Tier A/B axes!
    l5_env = amp_l5[
        (amp_l5.get("is_pharma_ppcp", False) != True)
        & (amp_l5["in_tanimoto_ad_030"] == True)
        & (amp_l5["v4_confidence_tier"].isin(["Tier A", "Tier B"]))
    ].copy()
    l5_env["priority_score"] = l5_env["max_delta_pac50"] * np.log10(l5_env["seem3_u95_mgkgday"].fillna(1e-9).clip(lower=1e-9) * 1e9 + 1.0)
    l5_top = l5_env.sort_values("priority_score", ascending=False).drop_duplicates("tp_inchikey14").head(100).copy()
    l5_top.to_csv(out_dir / "v4_full84k_level5_unmonitored_top100.csv", index=False)

    summary = {
        "total_edges_scanned": int(len(edges)),
        "unique_molecules": int(len(uniq_smis)),
        "n_amplified_total": int(len(amp)),
        "n_amplified_in_ad_030": int(amp["in_tanimoto_ad_030"].sum()),
        "n_amplified_tierAB_in_ad_030": int(((amp["in_tanimoto_ad_030"]) & (amp["v4_confidence_tier"].isin(["Tier A", "Tier B"]))).sum()),
        "n_level34_suspect_matched": int(len(amp_l34)),
        "n_level34_in_ad_030": int(amp_l34["in_tanimoto_ad_030"].sum()),
        "n_level5_unmonitored": int(len(amp_l5)),
        "pct_inactive_to_active_switch": round(100.0 * float(amp["is_inactive_to_active_switch"].mean()), 2) if len(amp) else 0.0,
        "tier_counts_all_amplified": amp["v4_confidence_tier"].value_counts().to_dict(),
        "tier_counts_in_ad_030": amp[amp["in_tanimoto_ad_030"]]["v4_confidence_tier"].value_counts().to_dict(),
        "top_amplified_axis_counts": amp["top_amplified_axis"].value_counts().to_dict(),
        "top_amplified_axis_counts_ad030": amp[amp["in_tanimoto_ad_030"]]["top_amplified_axis"].value_counts().to_dict(),
    }
    (out_dir / "v4_full84k_scan_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("V4 84k Tobit Dark-Matter Scan Complete: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
