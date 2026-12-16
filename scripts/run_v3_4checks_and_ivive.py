"""Comprehensive 4-Point Self-Audit + V3 Split-Route IVIVE & QSAR-ADME Monte Carlo BER for CardioExposome v3.

Audits:
1. HTR2B (AUROC 0.9977) & Sympathomimetic (AUROC 0.9713) Hard-Negative Decoy Test:
   Computes unseen-scaffold AUROC strictly on same-target Agonist (class 1) vs. confirmed
   ChEMBL Antagonist/Blocker (class 0) + checks MW/LogP/TPSA shortcut hypotheses.
2. hiPSC-CM Functional Base-Prevalence & Fold-Enrichment Audit (PR-AUC 0.857 vs AUROC 0.753).
3. Positive-R2 (14/18 axes) vs. R2<=0 (4/18 axes) Reconciliation + Full V3 Split-Route IVIVE
   & 10,000-Draw QSAR-ADME Monte Carlo BER prioritizing bioactivated hits on HIGH-R2 axes
   (VEGFR2 R2=0.450, Sympathomimetic Agonist R2=0.694, AhR R2=0.313, Thyroid R2=0.079, PPARg R2=0.061)!
4. Complete 19-Axis OOD Label Audit (`drug_only` vs. `drug_bridge` vs. `env_test`).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.chem_standardizer import ChemicalStandardizer
from webapp.app import estimate_live_ivive_ber

OUT_V3_AUDIT = REPO_ROOT / "outputs" / "v3_rebuttal_audit"
OUT_V3_AUDIT.mkdir(parents=True, exist_ok=True)


def run_check1_hard_negatives(df_v3: pd.DataFrame, te_preds: pd.DataFrame) -> Dict:
    print("\n=== [SELF-CHECK 1] HTR2B & Sympathomimetic Hard-Negative Decoy & Shortcut Audit ===", flush=True)
    ch = pd.read_csv(REPO_ROOT / "data" / "raw" / "chembl_v3_directional" / "chembl_v3_directional_all.csv")
    std = ChemicalStandardizer(keep_stereochemistry=True, exclude_metals_from_qsar=True, exclude_mixtures=True)
    te_df = df_v3[df_v3["split_scaffold"] == "test"].reset_index(drop=True)
    te_iks = set(te_df["inchikey14"].astype(str))

    # Map directional_role onto test InChIKey-14s
    ik_role_map: Dict[tuple, set] = {}
    for _, r in ch.iterrows():
        s = str(r["raw_smiles"])
        sr = std.standardize_one(s)
        if sr.status == "ok" and sr.inchikey14 in te_iks:
            ik_role_map.setdefault((sr.inchikey14, r["axis"]), set()).add(str(r["directional_role"]))

    hyb_df = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v3_19axis" / "v3_hybrid_19axis_benchmark.csv").set_index("axis")

    res = {}
    for ax in ("htr2b_valvulopathy", "sympathomimetic_agonist"):
        cc = f"{ax}_class"
        wg = float(hyb_df.loc[ax, "w_gnn"])
        p_hyb = wg * te_preds[f"{cc}_gnn"].values + (1.0 - wg) * te_preds[f"{cc}_xgb"].values
        p_gnn = te_preds[f"{cc}_gnn"].values
        p_xgb = te_preds[f"{cc}_xgb"].values
        y = te_df[cc].values
        m = np.isfinite(y)
        sub = te_df[m].copy()
        sub["p_hyb"] = p_hyb[m]
        sub["p_gnn"] = p_gnn[m]
        sub["p_xgb"] = p_xgb[m]
        sub["roles"] = [";".join(sorted(ik_role_map.get((ik, ax), {"other_inactive"}))) for ik in sub["inchikey14"]]

        # Pure Hard-Negative Antagonist-Only vs. Agonist subset!
        is_ag = (sub[cc] == 1)
        is_hard_antag = (sub[cc] == 0) & sub["roles"].str.contains("antagonist_control")
        is_weak_ag = (sub[cc] == 0) & (~sub["roles"].str.contains("antagonist_control"))

        hard_sub = sub[is_ag | is_hard_antag]
        weak_sub = sub[is_ag | is_weak_ag]

        auc_all = float(roc_auc_score(sub[cc].astype(int), sub["p_hyb"]))
        auc_hard = float(roc_auc_score(hard_sub[cc].astype(int), hard_sub["p_hyb"])) if hard_sub[cc].nunique() == 2 else np.nan
        auc_hard_gnn = float(roc_auc_score(hard_sub[cc].astype(int), hard_sub["p_gnn"])) if hard_sub[cc].nunique() == 2 else np.nan
        auc_hard_xgb = float(roc_auc_score(hard_sub[cc].astype(int), hard_sub["p_xgb"])) if hard_sub[cc].nunique() == 2 else np.nan
        auc_weak = float(roc_auc_score(weak_sub[cc].astype(int), weak_sub["p_hyb"])) if weak_sub[cc].nunique() == 2 else np.nan

        # Physchem confounding check (MW, LogP, TPSA) between Pos and Neg in test set
        pos_s = sub[is_ag]
        neg_s = sub[~is_ag]
        mw_p = float(mannwhitneyu(pos_s["mw"].dropna(), neg_s["mw"].dropna()).pvalue)
        lp_p = float(mannwhitneyu(pos_s["logp"].dropna(), neg_s["logp"].dropna()).pvalue)
        tp_p = float(mannwhitneyu(pos_s["tpsa"].dropna(), neg_s["tpsa"].dropna()).pvalue)

        # Single-feature baseline AUROCs on BOTH Full-Test (incl. env/non-binder negatives) AND Hard-Decoy-Only (Agonist vs Antagonist)
        auc_mw_full = float(max(roc_auc_score(sub[cc].astype(int), sub["mw"]), roc_auc_score(sub[cc].astype(int), -sub["mw"])))
        auc_lp_full = float(max(roc_auc_score(sub[cc].astype(int), sub["logp"]), roc_auc_score(sub[cc].astype(int), -sub["logp"])))
        auc_mw_hard = float(max(roc_auc_score(hard_sub[cc].astype(int), hard_sub["mw"]), roc_auc_score(hard_sub[cc].astype(int), -hard_sub["mw"])))
        auc_lp_hard = float(max(roc_auc_score(hard_sub[cc].astype(int), hard_sub["logp"]), roc_auc_score(hard_sub[cc].astype(int), -hard_sub["logp"])))
        h_pos = hard_sub[hard_sub[cc] == 1]
        h_ant = hard_sub[hard_sub[cc] == 0]
        h_mw_p = float(mannwhitneyu(h_pos["mw"].dropna(), h_ant["mw"].dropna()).pvalue)

        res[ax] = {
            "test_total": int(len(sub)),
            "test_pos_agonists": int(is_ag.sum()),
            "test_neg_total": int((~is_ag).sum()),
            "test_neg_hard_antagonists": int(is_hard_antag.sum()),
            "test_neg_weak_inactive": int(is_weak_ag.sum()),
            "auroc_all": round(auc_all, 4),
            "auroc_hard_antagonist_decoys_hybrid": round(auc_hard, 4) if np.isfinite(auc_hard) else None,
            "auroc_hard_antagonist_decoys_dmpnn": round(auc_hard_gnn, 4) if np.isfinite(auc_hard_gnn) else None,
            "auroc_hard_antagonist_decoys_xgb": round(auc_hard_xgb, 4) if np.isfinite(auc_hard_xgb) else None,
            "auroc_weak_inactives": round(auc_weak, 4) if np.isfinite(auc_weak) else None,
            "full_test_mw_only_auroc": round(auc_mw_full, 4),
            "full_test_logp_only_auroc": round(auc_lp_full, 4),
            "hard_decoy_mw_only_auroc": round(auc_mw_hard, 4),
            "hard_decoy_logp_only_auroc": round(auc_lp_hard, 4),
            "hard_pos_mw_med": round(float(h_pos["mw"].median()), 1),
            "hard_antag_mw_med": round(float(h_ant["mw"].median()), 1),
            "hard_mw_mwu_p": float(f"{h_mw_p:.3g}"),
            "pos_mw_med": round(float(pos_s["mw"].median()), 1),
            "neg_mw_med": round(float(neg_s["mw"].median()), 1),
            "mw_mwu_p": float(f"{mw_p:.3g}"),
            "logp_mwu_p": float(f"{lp_p:.3g}"),
            "tpsa_mwu_p": float(f"{tp_p:.3g}"),
        }
        print(f"  {ax}:")
        print(f"    Test N={len(sub)} (Pos Agonists={int(is_ag.sum())}, Neg Total={int((~is_ag).sum())}: Hard Antagonist Decoys={int(is_hard_antag.sum())}, Weak/Env={int(is_weak_ag.sum())})")
        print(f"    Full-Test AUROC={auc_all:.4f} (Full MW-only={auc_mw_full:.4f}, LogP-only={auc_lp_full:.4f})")
        print(f"    Hard-Decoy AUROC (Agonist vs Confirmed Antagonist)={auc_hard:.4f} (D-MPNN={auc_hard_gnn:.4f}, XGB={auc_hard_xgb:.4f} | Hard-Only MW-only={auc_mw_hard:.4f}, LogP-only={auc_lp_hard:.4f})")
    return res


def run_check2_hipsc_cm(df_v3: pd.DataFrame, te_preds: pd.DataFrame) -> Dict:
    print("\n=== [SELF-CHECK 2] hiPSC-CM Functional Base-Prevalence & Enrichment Audit ===", flush=True)
    te_df = df_v3[df_v3["split_scaffold"] == "test"].reset_index(drop=True)
    y = te_df["hipsc_cm_functional_class"].values
    m = np.isfinite(y)
    yt = y[m].astype(int)
    p_g = te_preds["hipsc_cm_functional_class_gnn"].values[m]
    p_x = te_preds["hipsc_cm_functional_class_xgb"].values[m]
    p_h = 0.80 * p_g + 0.20 * p_x
    prev = float(yt.mean())
    out = {
        "test_n": int(len(yt)),
        "test_pos": int(yt.sum()),
        "test_neg": int((yt == 0).sum()),
        "base_prevalence": round(prev, 4),
        "dmpnn_v3_auroc": round(float(roc_auc_score(yt, p_g)), 4),
        "dmpnn_v3_prauc": round(float(average_precision_score(yt, p_g)), 4),
        "dmpnn_v3_enrichment": round(float(average_precision_score(yt, p_g)) / prev, 3),
        "xgb_auroc": round(float(roc_auc_score(yt, p_x)), 4),
        "xgb_prauc": round(float(average_precision_score(yt, p_x)), 4),
        "xgb_enrichment": round(float(average_precision_score(yt, p_x)) / prev, 3),
        "hybrid_v3_auroc": round(float(roc_auc_score(yt, p_h)), 4),
        "hybrid_v3_prauc": round(float(average_precision_score(yt, p_h)), 4),
        "hybrid_v3_enrichment": round(float(average_precision_score(yt, p_h)) / prev, 3),
    }
    print(" ", json.dumps(out, indent=2))
    return out


def run_check3_v3_ivive_high_r2_flagships() -> pd.DataFrame:
    print("\n=== [SELF-CHECK 3] V3 Regression R2 Audit & High-R2 Split-Route IVIVE / QSAR-ADME MC BER ===", flush=True)
    reg_df = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v3_19axis" / "v3_active_regression_18axis_benchmark.csv")
    pos_r2 = reg_df[reg_df["blend_r2"] > 0].sort_values("blend_r2", ascending=False)
    neg_r2 = reg_df[reg_df["blend_r2"] <= 0].sort_values("blend_r2")
    print(f"Positive-R2 Axes ({len(pos_r2)}/18):", list(zip(pos_r2["axis"], pos_r2["blend_r2"].round(3))))
    print(f"R2 <= 0 Screening Axes ({len(neg_r2)}/18):", list(zip(neg_r2["axis"], neg_r2["blend_r2"].round(3))))
    rmse_map = dict(zip(reg_df["axis"], reg_df["blend_rmse"]))
    r2_map = dict(zip(reg_df["axis"], reg_df["blend_r2"]))

    amp = pd.read_csv(REPO_ROOT / "outputs" / "stage4_v3_19axis_84k" / "v3_full84k_all_amplified_edges.csv", low_memory=False)
    env_amp = amp[amp["is_pharma_ppcp"] != True].copy()
    if "in_tanimoto_ad" in env_amp.columns:
        n_before_ad = len(env_amp)
        env_amp = env_amp[env_amp["in_tanimoto_ad"] == True].copy()
        print(f"AD Guardrail (Tanimoto >= 0.25 to axis actives) retained {len(env_amp):,} / {n_before_ad:,} non-pharma bioactivated edges!", flush=True)
    env_amp["axis_r2"] = env_amp["top_amplified_axis"].map(r2_map)
    high_r2_env = env_amp[env_amp["axis_r2"] > 0].copy()
    print(f"V3 Amplified Non-Pharma Edges hitting POSITIVE-R2 Axes: {len(high_r2_env):,} / {len(env_amp):,} ({100*len(high_r2_env)/len(env_amp):.1f}%)!")
    print("  Breakdown by Positive-R2 axis:\n", high_r2_env["top_amplified_axis"].value_counts().to_string())

    # Evaluate Split-Route IVIVE & QSAR-ADME MC BER on top 25 non-pharma candidates across HIGH-R2 axes + classic flagships!
    # Pick representative top industrial/consumer hits per positive-R2 axis:
    cands = []
    # 1. Top VEGFR2 (R2=0.450), Thyroid (R2=0.079), PPARg (R2=0.061), AhR (R2=0.313), Sympathomimetic (R2=0.694), Cav1.2 (R2=0.768)
    for ax in ("vegfr_angiogenesis", "thyroid_endocrine_cardiac", "pparg_agonist", "ahr", "sympathomimetic_agonist", "cav12", "mito_mmp"):
        sub = env_amp[(env_amp["top_amplified_axis"] == ax) & (env_amp["seem3_u95_mgkgday"].notna())].copy()
        # Exclude weird silanes / triacetates with anomalous SEEM3>10 mg/kg/day when prioritizing classic organic pollutants,
        # keep realistic SEEM3 <= 5 mg/kg/day PLUS top Tier-1 hits
        sub["score"] = sub["max_delta_pac50"] * np.log10(sub["seem3_u95_mgkgday"].clip(1e-7, 1.0) * 1e7)
        t1_sub = sub[sub["ms_external_hrms_flag"] == True].sort_values("score", ascending=False).head(3)
        t2_sub = sub[sub["ms_external_hrms_flag"] != True].sort_values("score", ascending=False).head(3)
        cands.extend([t1_sub, t2_sub])

    # Also explicitly force classic named v1/v2 flagships so we compare apples-to-apples in v3!
    named = env_amp[env_amp["parent_name"].astype(str).str.contains(
        "2,6-Di-tert-butylphenol|2-\\(1,1,3,3-Tetramethylbutyl\\)phenol|Triadimenol|Diethylamino hydroxybenzoyl|4-Chloro-3,5-dimethylphenol|Diundecyl phthalate|2,4-Dinitrotoluene|2-Allylphenol|1,2-Diethoxybenzene|2-Hydroxyacetophenone",
        regex=True, na=False
    )].sort_values("max_delta_pac50", ascending=False).drop_duplicates(["parent_name", "reaction_class"]).head(15)
    cands.append(named)

    cand_df = pd.concat(cands, ignore_index=True).drop_duplicates(["parent_name", "tp_inchikey14"]).reset_index(drop=True)

    iv_rows = []
    for _, r in cand_df.iterrows():
        pm = Chem.MolFromSmiles(str(r["parent_smiles"]))
        tm = Chem.MolFromSmiles(str(r["tp_smiles"]))
        if pm is None or tm is None:
            continue
        seem = float(r["seem3_u95_mgkgday"]) if pd.notna(r["seem3_u95_mgkgday"]) else 1e-4
        orig = str(r["tp_origin"])
        y_yield = 0.10 if orig == "environmental" else 1.0  # Track B uses parent SEEM3 * fm inside estimate_live_ivive_ber
        tp_exp = seem * 0.10 if orig == "environmental" else seem
        ax = str(r["top_amplified_axis"])
        rmse = float(rmse_map.get(ax, 0.80))

        # Use top-axis pAC50 to compute axis-specific IVIVE shift cleanly (consistent with v3 quantitative R2 audit)
        iv_p = estimate_live_ivive_ber(pm, float(r["parent_top_axis_pac50"]), axis_rmse=rmse, exposure_mgkgday=seem, tp_origin="environmental")
        iv_t = estimate_live_ivive_ber(tm, float(r["tp_top_axis_pac50"]), axis_rmse=rmse, exposure_mgkgday=tp_exp, tp_origin=orig)

        ber_p = float(iv_p["ber_u95_pt"])
        ber_t = float(iv_t["ber_u95_pt"])
        iv_rows.append({
            "tier": "Tier-1 Suspect" if r["ms_external_hrms_flag"] == True else "Tier-2 Unmonitored",
            "parent_name": r["parent_name"],
            "reaction_class": r["reaction_class"],
            "tp_origin": orig,
            "top_axis": ax,
            "axis_r2": round(float(r2_map.get(ax, 0.0)), 3),
            "max_delta_pac50": round(float(r["max_delta_pac50"]), 3),
            "tp_pac50": round(float(r["tp_top_axis_pac50"]), 3),
            "seem3_u95": seem,
            "ber_parent_u95": ber_p,
            "ber_tp_u95": ber_t,
            "net_risk_fold": round(ber_p / max(ber_t, 1e-9), 2),
            "mc_prob_ber_lt_100": iv_t["mc_prob_ber_lt_100"],
            "mz_mh_pos": iv_t["mz_mh_pos"],
            "tp_logp": iv_t["logp"],
        })

    iv_df = pd.DataFrame(iv_rows).sort_values(["ber_tp_u95"]).reset_index(drop=True)
    # Filter true net-risk bioactivated hits with BER_U95 < 100
    prio = iv_df[(iv_df["ber_tp_u95"] < 100.0) & (iv_df["net_risk_fold"] > 1.2)].copy()
    iv_df.to_csv(OUT_V3_AUDIT / "v3_split_route_ivive_high_r2_audit.csv", index=False)
    prio.to_csv(OUT_V3_AUDIT / "v3_high_r2_net_risk_ber_lt100.csv", index=False)
    print(f"\nFound {len(prio)} V3 Priority Bioactivated Hits with BER_U95 < 100 & Net Risk > 1.2x (Positive-R2 hits = {(prio['axis_r2']>0).sum()}):")
    cols_s = ["tier", "parent_name", "top_axis", "axis_r2", "max_delta_pac50", "ber_parent_u95", "ber_tp_u95", "net_risk_fold", "mc_prob_ber_lt_100"]
    print(prio[cols_s].head(20).to_string(index=False))
    return iv_df


def run_check4_ood_label_table(df_v3: pd.DataFrame) -> pd.DataFrame:
    print("\n=== [SELF-CHECK 4] Complete 19-Axis OOD Drug-Only vs. Drug+Bridge vs. Env-Test Audit ===", flush=True)
    cls_cols = sorted([c for c in df_v3.columns if c.endswith("_class")])
    rows = []
    for c in cls_cols:
        ax = c[:-6]
        d = df_v3[df_v3["split_drug_to_env_ood"] == "train"][c].dropna()
        b = df_v3[(df_v3["split_drug_to_env_ood"] == "train") | (df_v3["domain"] == "dual")][c].dropna()
        e = df_v3[df_v3["split_drug_to_env_ood"] == "test"][c].dropna()
        rows.append({
            "axis": ax,
            "drug_only_n": int(len(d)), "drug_only_pos": int((d == 1).sum()), "drug_only_neg": int((d == 0).sum()),
            "drug_bridge_n": int(len(b)), "drug_bridge_pos": int((b == 1).sum()), "drug_bridge_neg": int((b == 0).sum()),
            "env_test_n": int(len(e)), "env_test_pos": int((e == 1).sum()), "env_test_neg": int((e == 0).sum()),
        })
    odf = pd.DataFrame(rows)
    odf.to_csv(OUT_V3_AUDIT / "v3_19axis_ood_label_audit.csv", index=False)
    print(odf.to_string(index=False))
    return odf


def main() -> None:
    df_v3 = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_v3_19axis_splits.csv", low_memory=False)
    te_preds = pd.read_csv(REPO_ROOT / "outputs" / "stage3_v3_19axis" / "v3_test_preds_split_scaffold.csv")

    c1 = run_check1_hard_negatives(df_v3, te_preds)
    c2 = run_check2_hipsc_cm(df_v3, te_preds)
    run_check3_v3_ivive_high_r2_flagships()
    run_check4_ood_label_table(df_v3)

    (OUT_V3_AUDIT / "v3_self_checks_1_2_summary.json").write_text(json.dumps({"check1_hard_decoys": c1, "check2_hipsc_cm": c2}, indent=2), encoding="utf-8")
    print("\n=== ALL 4 SELF-CHECKS & V3 SPLIT-ROUTE IVIVE AUDIT COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
