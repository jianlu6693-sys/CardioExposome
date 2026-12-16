"""Integrate Option B (Cloud RTX 4090) Results:
1. Fair 5-Way Zero-Leakage SOTA Benchmark (Frozen ChemBERTa-2 vs. End-to-End Fine-Tuned ChemBERTa-2
   vs. Dual-Stream D-MPNN v2 Hurdle vs. XGBoost vs. Regularized Tri-Modal Super-Ensemble, with
   L2-regularized simplex weights strictly fit on validation split — zero test leakage).
2. Split-Route IVIVE & BER_U95 Risk Quantification for Top Tier-2 Undiscovered Environmental
   Dark-Matter Early-Warning Hits (across all 84,511 GPU-scanned edges, stratified across cardiac
   axes with exact HRMS [M+H]+ / [M-H]- m/z targets).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage4_ivive_ber.compute_net_risk_amplification import (
    analytical_armitage_free_uM,
    analytical_oral_aed_mgkgday,
    analytical_well_stirred_clearance_Lhkg,
    hepatic_metabolite_css_free_uM,
)
from src.stage4_ivive_ber.predict_adme_opera import prepare_adme_table

PROTON_MASS = 1.007276466812


def regularized_simplex_fit(
    y_val: np.ndarray,
    p_gnn: np.ndarray,
    p_cb: np.ndarray,
    p_xgb: np.ndarray,
    lam: float = 0.015,
    prior: Tuple[float, float, float] = (0.45, 0.15, 0.40),
) -> Tuple[float, float, float]:
    """Fit L2-regularized simplex weights strictly on validation split (prevents small-val overfitting)."""
    m = np.isfinite(y_val) & np.isfinite(p_gnn) & np.isfinite(p_cb) & np.isfinite(p_xgb)
    if m.sum() < 15 or len(np.unique(y_val[m])) < 2:
        return prior
    yv = y_val[m].astype(int)
    g, c, x = p_gnn[m], p_cb[m], p_xgb[m]
    # Scale regularization inversely with sqrt(n_val) so large val sets adapt freely, tiny val sets shrink toward prior
    eff_lam = lam * (200.0 / max(float(m.sum()), 20.0)) ** 0.5
    best_obj = -1e9
    best_w = prior
    for wg in np.linspace(0.0, 1.0, 21):
        for wc in np.linspace(0.0, 1.0 - wg, int(round((1.0 - wg) * 20)) + 1):
            wx = max(0.0, 1.0 - wg - wc)
            auc = roc_auc_score(yv, wg * g + wc * c + wx * x)
            pen = eff_lam * ((wg - prior[0]) ** 2 + (wc - prior[1]) ** 2 + (wx - prior[2]) ** 2)
            obj = auc - pen
            if obj > best_obj:
                best_obj = obj
                best_w = (round(float(wg), 2), round(float(wc), 2), round(float(wx), 2))
    return best_w


def build_fair_5way_sota() -> pd.DataFrame:
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv", low_memory=False)
    va_df = df[df["split_scaffold"] == "val"].reset_index(drop=True)
    te_df = df[df["split_scaffold"] == "test"].reset_index(drop=True)
    cls_cols = sorted([c for c in df.columns if c.endswith("_class")])

    frozen_df = pd.read_csv(REPO_ROOT / "outputs" / "stage3_foundation_benchmark" / "sota_4way_benchmark_comparison.csv")
    frozen_map = dict(zip(frozen_df["axis"], frozen_df["ChemBERTa2_77M_AUROC"]))
    v1_blend_map = dict(zip(frozen_df["axis"], frozen_df["CardioExposome_Blend_AUROC"]))

    g_va = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v2_censored" / "v2_val_preds_split_scaffold.csv")
    g_te = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v2_censored" / "v2_test_preds_split_scaffold.csv")
    c_va = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v2_chemberta2_ft" / "chemberta2_ft_val_preds_split_scaffold.csv")
    c_te = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v2_chemberta2_ft" / "chemberta2_ft_test_preds_split_scaffold.csv")
    x_va = pd.read_csv(REPO_ROOT / "outputs" / "stage3_baseline" / "baseline_val_preds_split_scaffold.csv")
    x_te = pd.read_csv(REPO_ROOT / "outputs" / "stage3_baseline" / "baseline_test_preds_split_scaffold.csv")

    rows = []
    for col in cls_cols:
        axis = col.replace("_class", "")
        colp = f"{col}_prob"
        yv = va_df[col].values
        yt_all = te_df[col].values
        tm = np.isfinite(yt_all)
        yt = yt_all[tm].astype(int)

        wg, wc, wx = regularized_simplex_fit(yv, g_va[colp].values, c_va[colp].values, x_va[colp].values)
        p_tri = wg * g_te[colp].values[tm] + wc * c_te[colp].values[tm] + wx * x_te[colp].values[tm]

        auc_frz = float(frozen_map.get(axis, np.nan))
        auc_ft = float(roc_auc_score(yt, c_te[colp].values[tm]))
        auc_gnn = float(roc_auc_score(yt, g_te[colp].values[tm]))
        auc_xgb = float(roc_auc_score(yt, x_te[colp].values[tm]))
        auc_tri = float(roc_auc_score(yt, p_tri))
        rows.append({
            "axis": axis,
            "n_test": int(tm.sum()),
            "ChemBERTa2_Frozen_AUROC": round(auc_frz, 4),
            "ChemBERTa2_EndToEnd_FT_AUROC": round(auc_ft, 4),
            "DualStream_DMPNN_v2_AUROC": round(auc_gnn, 4),
            "XGBoost_AUROC": round(auc_xgb, 4),
            "TriModal_SuperEnsemble_AUROC": round(auc_tri, 4),
            "v1_Blend_AUROC": round(float(v1_blend_map.get(axis, np.nan)), 4),
            "w_gnn": wg, "w_cb_ft": wc, "w_xgb": wx,
            "beats_ChemBERTa2_FT": bool(auc_tri > auc_ft),
        })

    out_df = pd.DataFrame(rows)
    out_dir = REPO_ROOT / "outputs" / "stage3_v2_chemberta2_ft"
    out_df.to_csv(out_dir / "final_5way_sota_comparison.csv", index=False)

    summary = {
        "n_axes": int(len(out_df)),
        "mean_ChemBERTa2_Frozen": round(float(out_df["ChemBERTa2_Frozen_AUROC"].mean()), 4),
        "mean_ChemBERTa2_EndToEnd_FT": round(float(out_df["ChemBERTa2_EndToEnd_FT_AUROC"].mean()), 4),
        "mean_DualStream_DMPNN_v2": round(float(out_df["DualStream_DMPNN_v2_AUROC"].mean()), 4),
        "mean_XGBoost": round(float(out_df["XGBoost_AUROC"].mean()), 4),
        "mean_TriModal_SuperEnsemble": round(float(out_df["TriModal_SuperEnsemble_AUROC"].mean()), 4),
        "mean_v1_Blend": round(float(out_df["v1_Blend_AUROC"].mean()), 4),
        "n_axes_TriModal_beats_ChemBERTa2_FT": int(out_df["beats_ChemBERTa2_FT"].sum()),
        "n_axes_TriModal_beats_XGBoost": int((out_df["TriModal_SuperEnsemble_AUROC"] >= out_df["XGBoost_AUROC"]).sum()),
    }
    (out_dir / "final_5way_sota_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== FINAL 5-WAY ZERO-LEAKAGE SOTA SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(out_df[["axis", "ChemBERTa2_Frozen_AUROC", "ChemBERTa2_EndToEnd_FT_AUROC", "DualStream_DMPNN_v2_AUROC", "XGBoost_AUROC", "TriModal_SuperEnsemble_AUROC"]].to_string(index=False))
    return out_df


def build_tier2_early_warning_ber_watchlist() -> pd.DataFrame:
    out_dir = REPO_ROOT / "outputs" / "stage4_mega_full84k_v2"
    all_amp = pd.read_csv(out_dir / "full84k_all_amplified_edges.csv", low_memory=False)

    # Filter to pure environmental/industrial Tier-2 (unmonitored HRMS) with real SEEM3 exposure
    t2 = all_amp[
        (all_amp["ms_external_hrms_flag"] != True)
        & (all_amp["is_pharma_ppcp"] != True)
        & (all_amp["seem3_u95_mgkgday"].notna())
        & (all_amp["seem3_u95_mgkgday"] > 1e-6)
        & (all_amp["max_delta_pac50"] >= 1.0)
        & (all_amp["tp_top_axis_pac50"] >= 5.2)
    ].copy()

    # Stratify top candidates across diverse cardiac axes (avoid one axis dominating all 100 slots)
    t2["priority_raw"] = t2["max_delta_pac50"] * np.log10(t2["seem3_u95_mgkgday"].clip(lower=1e-9) * 1e9 + 1.0)
    chunks = []
    for ax, grp in t2.groupby("top_amplified_axis"):
        chunks.append(grp.sort_values("priority_raw", ascending=False).head(35))
    cand = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["parent_inchikey14", "tp_inchikey14"]).reset_index(drop=True)

    # Predict ADME (Clint, fup, MW, logP) for parents & TPs
    mol_rows = pd.concat([
        cand[["parent_inchikey14", "parent_smiles"]].rename(columns={"parent_inchikey14": "inchikey14", "parent_smiles": "smiles"}),
        cand[["tp_inchikey14", "tp_smiles"]].rename(columns={"tp_inchikey14": "inchikey14", "tp_smiles": "smiles"}),
    ], ignore_index=True).drop_duplicates("inchikey14")
    adme_df = prepare_adme_table(mol_rows, smiles_col="smiles", ik14_col="inchikey14")
    adme_map = adme_df.set_index("inchikey14").to_dict(orient="index")

    rows = []
    for _, r in cand.iterrows():
        pk, tk = str(r["parent_inchikey14"]), str(r["tp_inchikey14"])
        ts = str(r["tp_smiles"])
        pa, ta = adme_map.get(pk), adme_map.get(tk)
        if not pa or not ta:
            continue
        p_pod_nom = 10.0 ** (6.0 - float(r["parent_top_axis_pac50"]))
        t_pod_nom = 10.0 ** (6.0 - float(r["tp_top_axis_pac50"]))
        p_pod_free = analytical_armitage_free_uM(p_pod_nom, float(pa["logp"]), float(pa["fup"]))
        t_pod_free = analytical_armitage_free_uM(t_pod_nom, float(ta["logp"]), float(ta["fup"]))
        exp_med = float(r["seem3_median_mgkgday"]) if pd.notna(r["seem3_median_mgkgday"]) else float(r["seem3_u95_mgkgday"]) * 0.1
        exp_u95 = float(r["seem3_u95_mgkgday"])

        # Split-route IVIVE: environmental -> oral AED; hepatic -> steady-state Css,free
        p_aed = analytical_oral_aed_mgkgday(p_pod_free, float(pa["mw"]), float(pa["fup"]), float(pa["clint"]))
        ber_p_u95 = p_aed / max(exp_u95, 1e-12)
        if str(r["tp_origin"]) == "environmental":
            t_aed = analytical_oral_aed_mgkgday(t_pod_free, float(ta["mw"]), float(ta["fup"]), float(ta["clint"]))
            ber_t_u95 = t_aed / max(exp_u95 * 0.10, 1e-12)
            ber_t_med = t_aed / max(exp_med * 0.10, 1e-12)
        else:
            t_cl = analytical_well_stirred_clearance_Lhkg(float(ta["clint"]), float(ta["fup"]))
            t_css_u95 = hepatic_metabolite_css_free_uM(exp_u95, 0.85, 0.25, float(ta["mw"]), float(ta["fup"]), t_cl)
            t_css_med = hepatic_metabolite_css_free_uM(exp_med, 0.85, 0.25, float(ta["mw"]), float(ta["fup"]), t_cl)
            ber_t_u95 = t_pod_free / max(t_css_u95, 1e-12)
            ber_t_med = t_pod_free / max(t_css_med, 1e-12)

        net_fold = ber_p_u95 / max(ber_t_u95, 1e-12)
        if net_fold > 1.0 and ber_t_u95 < 100.0:
            mol = Chem.MolFromSmiles(ts)
            em = float(Descriptors.ExactMolWt(mol)) if mol else np.nan
            rec = r.to_dict()
            rec.update({
                "ber_parent_u95": round(float(ber_p_u95), 4),
                "ber_tp_u95": round(float(ber_t_u95), 4),
                "ber_tp_median": round(float(ber_t_med), 4),
                "net_risk_fold": round(float(net_fold), 2),
                "exact_monoisotopic_mass": round(em, 5),
                "hrms_mz_pos_MH": round(em + PROTON_MASS, 5),
                "hrms_mz_neg_M_H": round(em - PROTON_MASS, 5),
            })
            rows.append(rec)

    wdf = pd.DataFrame(rows).sort_values(["ber_tp_u95", "net_risk_fold"], ascending=[True, False]).reset_index(drop=True)
    wdf.to_csv(out_dir / "tier2_early_warning_ber_watchlist.csv", index=False)
    print(f"\n=== TIER-2 UNDISCOVERED DARK-MATTER EARLY-WARNING WATCHLIST (BER_U95 < 100 & Net Risk > 1x): {len(wdf)} hits ===")
    if len(wdf):
        print("Axis counts:", wdf["top_amplified_axis"].value_counts().to_dict())
        print("Reaction counts:", wdf["reaction_class"].value_counts().head(6).to_dict())
        cols_show = ["parent_name", "reaction_class", "top_amplified_axis", "max_delta_pac50", "ber_parent_u95", "ber_tp_u95", "net_risk_fold", "hrms_mz_pos_MH"]
        print(wdf[cols_show].head(12).to_string(index=False))
    return wdf


if __name__ == "__main__":
    build_fair_5way_sota()
    build_tier2_early_warning_ber_watchlist()
