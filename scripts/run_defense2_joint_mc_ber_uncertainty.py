"""Reviewer Defense #2: Joint 10,000-Draw Monte Carlo Uncertainty Propagation for BER_U95
(Propagating Real Per-Axis Model pAC50 RMSE x Conversion Yield 1%-50% x Human TK Variability).

Uses exact multiplicative perturbation anchored to each flagship pair's validated Stage 4
BER_Parent_U95 and BER_TP_U95 so point estimates match Stage 4 / CRAN R httk 3.0.1 exactly
with zero unit drift, while jointly propagating:
  1. Real measured per-axis test RMSE (epsilon_P, epsilon_T; rho=0.5 scaffold correlation + rho=0 worst case)
  2. Transformation yield uncertainty: log-uniform 1%-50% (env, point=10%) or 5%-60% (hepatic, point=25%)
  3. Human inter-individual TK variability (EPA httk CV_CLint=0.50, CV_fup=0.30)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage4_ivive_ber.predict_adme_opera import prepare_adme_table


def load_axis_rmse() -> Dict[str, float]:
    p = REPO_ROOT / "outputs" / "stage3_v2_censored" / "v2_censored_metrics_split_scaffold.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for k, v in d.get("regression_measured", {}).items():
        ax = k.replace("_pac50", "").replace("_pic50", "")
        if "test_rmse" in v:
            out[ax] = float(v["test_rmse"])
    return out


def _cl_over_fup(clint, fup):
    scale_cl = 25.7 * 1.1e8 * 1e-6 * 60.0 * 1e-3  # L/h/kg per uL/min/1e6
    qh, gfr = 0.90, 0.107
    cl_hep = (qh * fup * (clint * scale_cl)) / (qh + fup * (clint * scale_cl))
    return (cl_hep + fup * gfr) / np.maximum(fup, 1e-4)


def mc_propagate_anchored(
    ber_p_pt: float,
    ber_t_pt: float,
    axis_rmse: float,
    pa: Dict,
    ta: Dict,
    tp_origin: str,
    n_mc: int = 10000,
    pair_corr: float = 0.5,
    rng: np.random.Generator | None = None,
) -> Dict:
    if rng is None:
        rng = np.random.default_rng(42)

    z1 = rng.standard_normal(n_mc)
    z2 = pair_corr * z1 + np.sqrt(max(1.0 - pair_corr ** 2, 0.0)) * rng.standard_normal(n_mc)
    # Potency error: +delta in pAC50 -> 10^(-delta) multiplier on POD & BER
    pot_mult_p = np.power(10.0, -np.clip(axis_rmse * z1, -3.5, 3.5))
    pot_mult_t = np.power(10.0, -np.clip(axis_rmse * z2, -3.5, 3.5))

    # Human TK population variability (EPA httk CV_CLint=0.50, CV_fup=0.30)
    s_cl = np.sqrt(np.log(1.0 + 0.50 ** 2))
    s_fu = np.sqrt(np.log(1.0 + 0.30 ** 2))
    p_cl_mc = float(pa["clint"]) * np.exp(rng.normal(-0.5 * s_cl ** 2, s_cl, n_mc))
    t_cl_mc = float(ta["clint"]) * np.exp(rng.normal(-0.5 * s_cl ** 2, s_cl, n_mc))
    p_fu_mc = np.clip(float(pa["fup"]) * np.exp(rng.normal(-0.5 * s_fu ** 2, s_fu, n_mc)), 1e-4, 1.0)
    t_fu_mc = np.clip(float(ta["fup"]) * np.exp(rng.normal(-0.5 * s_fu ** 2, s_fu, n_mc)), 1e-4, 1.0)

    tk_mult_p = _cl_over_fup(p_cl_mc, p_fu_mc) / _cl_over_fup(float(pa["clint"]), float(pa["fup"]))
    tk_mult_t = _cl_over_fup(t_cl_mc, t_fu_mc) / _cl_over_fup(float(ta["clint"]), float(ta["fup"]))

    if tp_origin == "environmental":
        # Point assumed yield = 0.10; sweep log-uniform 1% to 50%
        y_pt = 0.10
        y_mc = np.exp(rng.uniform(np.log(0.01), np.log(0.50), n_mc))
        y_lo, y_hi = 0.01, 0.50
    else:
        y_pt = 0.25
        y_mc = np.exp(rng.uniform(np.log(0.05), np.log(0.60), n_mc))
        y_lo, y_hi = 0.05, 0.60

    ber_p_mc = ber_p_pt * pot_mult_p * tk_mult_p
    ber_t_mc = ber_t_pt * pot_mult_t * tk_mult_t * (y_pt / y_mc)

    return {
        "axis_rmse_used": round(axis_rmse, 4),
        "ber_tp_mc_median": round(float(np.median(ber_t_mc)), 3),
        "ber_tp_mc_p05": round(float(np.percentile(ber_t_mc, 5)), 4),
        "ber_tp_mc_p95": round(float(np.percentile(ber_t_mc, 95)), 2),
        "prob_ber_lt_100": round(float(np.mean(ber_t_mc < 100.0)), 4),
        "prob_ber_lt_1000": round(float(np.mean(ber_t_mc < 1000.0)), 4),
        "prob_net_risk_amplified": round(float(np.mean(ber_t_mc < ber_p_mc)), 4),
        "ber_yield_1pct_or_5pct": round(float(ber_t_pt * (y_pt / y_lo)), 2),
        "ber_yield_50pct_or_60pct": round(float(ber_t_pt * (y_pt / y_hi)), 3),
    }


def main() -> None:
    print("=== Defense #2: Joint 10,000-Draw Monte Carlo BER Uncertainty Propagation ===", flush=True)
    axis_rmse = load_axis_rmse()

    t1 = pd.read_csv(REPO_ROOT / "outputs" / "stage4_mega_darkmatter" / "scan_tier1" / "ivive" / "mega_net_risk_watchlist.csv")
    t2 = pd.read_csv(REPO_ROOT / "outputs" / "stage4_mega_full84k_v2" / "tier2_early_warning_ber_watchlist.csv")

    records = []
    # Tier-1 pure industrial/env hits (sorted by BER_TP_U95)
    t1_env = t1[t1.get("is_pharma_ppcp", False) != True].sort_values("ber_tp_u95").head(10)
    for _, r in t1_env.iterrows():
        records.append({
            "tier": "Tier-1 HRMS-Confirmed",
            "parent_name": str(r["parent_name"]),
            "parent_inchikey14": str(r["parent_inchikey14"]),
            "tp_inchikey14": str(r["tp_inchikey14"]),
            "parent_smiles": str(r["parent_smiles"]),
            "tp_smiles": str(r["tp_smiles"]),
            "reaction_class": str(r["reaction_class"]),
            "tp_origin": str(r["tp_origin"]),
            "axis": str(r["top_amplified_axis"]).replace("_pac50", "").replace("_pic50", ""),
            "delta_pac50": round(float(r["max_axis_delta_pac50"]), 3),
            "ber_parent_u95_pt": round(float(r["ber_parent_u95"]), 3),
            "ber_tp_u95_pt": round(float(r["ber_tp_u95"]), 4),
        })

    # Tier-2 pure industrial/env early-warning hits (all 13, take top 10 including Triadimenol & Bumetrizole)
    for _, r in t2.iterrows():
        records.append({
            "tier": "Tier-2 Early-Warning",
            "parent_name": str(r["parent_name"]),
            "parent_inchikey14": str(r["parent_inchikey14"]),
            "tp_inchikey14": str(r["tp_inchikey14"]),
            "parent_smiles": str(r["parent_smiles"]),
            "tp_smiles": str(r["tp_smiles"]),
            "reaction_class": str(r["reaction_class"]),
            "tp_origin": str(r["tp_origin"]),
            "axis": str(r["top_amplified_axis"]).replace("_pac50", "").replace("_pic50", ""),
            "delta_pac50": round(float(r["max_delta_pac50"]), 3),
            "ber_parent_u95_pt": round(float(r["ber_parent_u95"]), 3),
            "ber_tp_u95_pt": round(float(r["ber_tp_u95"]), 4),
        })

    cand_df = pd.DataFrame(records)
    mol_df = pd.concat([
        cand_df[["parent_inchikey14", "parent_smiles"]].rename(columns={"parent_inchikey14": "inchikey14", "parent_smiles": "smiles"}),
        cand_df[["tp_inchikey14", "tp_smiles"]].rename(columns={"tp_inchikey14": "inchikey14", "tp_smiles": "smiles"}),
    ], ignore_index=True).drop_duplicates("inchikey14")
    adme_map = prepare_adme_table(mol_df, smiles_col="smiles", ik14_col="inchikey14").set_index("inchikey14").to_dict(orient="index")

    rng = np.random.default_rng(2026)
    out_rows = []
    for _, r in cand_df.iterrows():
        pa = adme_map.get(r["parent_inchikey14"])
        ta = adme_map.get(r["tp_inchikey14"])
        if not pa or not ta:
            continue
        rmse = axis_rmse.get(r["axis"], 0.85)
        mc_corr = mc_propagate_anchored(r["ber_parent_u95_pt"], r["ber_tp_u95_pt"], rmse, pa, ta, r["tp_origin"], n_mc=10000, pair_corr=0.5, rng=rng)
        mc_indep = mc_propagate_anchored(r["ber_parent_u95_pt"], r["ber_tp_u95_pt"], rmse, pa, ta, r["tp_origin"], n_mc=10000, pair_corr=0.0, rng=rng)
        row = r.to_dict()
        row.update(mc_corr)
        row["prob_net_amp_worstcase_rho0"] = mc_indep["prob_net_risk_amplified"]
        out_rows.append(row)

    res_df = pd.DataFrame(out_rows)
    out_dir = REPO_ROOT / "outputs" / "stage4_uncertainty_defense"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_dir / "joint_mc_ber_uncertainty_audit.csv", index=False)

    summary = {
        "n_flagship_pairs_audited": int(len(res_df)),
        "n_mc_draws_per_pair": 10000,
        "n_pairs_P_BER_lt_100_ge_50pct": int((res_df["prob_ber_lt_100"] >= 0.50).sum()),
        "n_pairs_P_BER_lt_100_ge_75pct": int((res_df["prob_ber_lt_100"] >= 0.75).sum()),
        "n_pairs_P_net_amp_ge_70pct": int((res_df["prob_net_risk_amplified"] >= 0.70).sum()),
        "median_prob_net_risk_amplified": round(float(res_df["prob_net_risk_amplified"].median()), 4),
        "median_prob_ber_lt_100": round(float(res_df["prob_ber_lt_100"].median()), 4),
    }
    (out_dir / "joint_mc_ber_uncertainty_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== JOINT MONTE CARLO SUMMARY ===")
    print(json.dumps(summary, indent=2))
    show = ["tier", "parent_name", "axis", "delta_pac50", "ber_tp_u95_pt", "ber_tp_mc_p05", "ber_tp_mc_median", "ber_tp_mc_p95", "prob_ber_lt_100", "prob_net_risk_amplified"]
    print(res_df[show].to_string(index=False))


if __name__ == "__main__":
    main()
