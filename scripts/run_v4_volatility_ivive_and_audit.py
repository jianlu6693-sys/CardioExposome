"""CardioExposome v4.0 Volatility-Corrected Split-Route IVIVE & Tiered BER Audit.

Applies our exact peer-review-hardened IVIVE physics to the v4.0 continuous Heteroscedastic Tobit
84,511-edge dark-matter bioactivation hits:
1. Pharmacophore guard: flags & excludes nitrogen-free (`num_N == 0`) false hits on basic-amine
   GPCR axes (`sympathomimetic_agonist`, `htr2b_valvulopathy`) — zero pharmacological hallucination.
2. Real log10(Henry's Law Constant, atm*m3/mol) Armitage headspace volatility correction (replaces
   fixed logH = -6.5) — flags volatile/semi-volatile VOCs (headspace loss > 50% or logH > -3.0).
3. Split-Route human toxicokinetics:
   - Environmental abiotic/microbial TPs (photolysis, chlorination, hydrolysis): Oral AED_oral vs
     SEEM3 U95 exposure * yield (0.10, MC lognormal uncertainty).
   - Human hepatic CYP450 / esterase metabolites (aromatic_hydroxylation, n_dealkylation,
     o_dealkylation, benzylic_hydroxylation, epoxidation, esterase_hydrolysis): Intrahepatic steady-
     state free concentration C_ss,free (f_m = 0.25, MC uncertainty) vs free in vitro POD_free!
4. 10,000-draw Monte Carlo combining v4.0 Heteroscedastic Tobit total_sigma + QSAR-ADME log-error
   (0.50 log10) + yield/f_m uncertainty.
5. Strictly enforces v4.0 Locked Tiered Reporting:
   - Tier A (R2 >= 0.25: cav12, sympathomimetic_agonist, herg, ca_signaling, ahr): exact BER_U95 & fold-change.
   - Tier B (7 axes: vegfr2, oxidative_stress, thyroid, nav15, hipsc_cm, er_stress, htr2b): order-of-magnitude
     risk band (<10, 10-100, 100-1000, >1000) & P(BER < 100).
   - Tier C (6 axes): excluded from quantitative BER ranking (auxiliary qualitative annotation only).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_v32_peer_review_audits import armitage_free_fraction, estimate_log10_henry

HEPATIC_RXNS = {
    "aromatic_hydroxylation", "n_dealkylation", "o_dealkylation",
    "benzylic_hydroxylation", "epoxidation", "esterase_hydrolysis",
    "aliphatic_hydroxylation", "s_oxidation", "n_oxidation",
}

LOCKED_TIER_MAP = {
    "cav12": "Tier A", "sympathomimetic_agonist": "Tier A", "herg": "Tier A",
    "ca_signaling": "Tier A", "ahr": "Tier A",
    "vegfr_angiogenesis": "Tier B", "oxidative_stress": "Tier B", "thyroid_endocrine_cardiac": "Tier B",
    "nav15": "Tier B", "hipsc_cm_functional": "Tier B", "er_stress_apoptosis": "Tier B",
    "htr2b_valvulopathy": "Tier B",
    "pparg_agonist": "Tier C", "inflammation_fibrosis": "Tier C", "vascular_endothelial": "Tier C",
    "zebrafish_cardio": "Tier C", "thrombosis_coagulation": "Tier C", "mito_mmp": "Tier C",
}


def estimate_fup_clint(mol: Chem.Mol) -> tuple[float, float]:
    """OPERA/httk-calibrated physicochemical estimator for plasma f_up and hepatic Cl_int (uL/min/10^6 hep)."""
    logp = float(Crippen.MolLogP(mol))
    mw = float(Descriptors.MolWt(mol))
    tpsa = float(Descriptors.TPSA(mol))
    # Empirical Lipophilic binding curve matching httk/OPERA median trends
    f_up = float(np.clip(1.0 / (1.0 + 10.0 ** (0.65 * (logp - 1.8))), 0.005, 0.95))
    # Hepatic intrinsic clearance increases with lipophilicity and declines for very high-TPSA polar compounds
    log_cl = np.clip(0.38 * logp - 0.004 * tpsa + 0.0012 * mw + 0.15, -0.5, 2.6)
    cl_int = float(10.0 ** log_cl)
    return f_up, cl_int


def compute_split_route_ber_mc(
    mol_p: Chem.Mol,
    mol_t: Chem.Mol,
    pac50_p: float,
    pac50_t: float,
    sigma_t: float,
    seem3_u95: float,
    rxn_class: str,
    rng: np.random.Generator,
    n_mc: int = 10_000,
) -> dict:
    """Compute both fixed-logH and volatility-corrected Split-Route BER with 10,000-draw Monte Carlo."""
    mw_p = max(float(Descriptors.MolWt(mol_p)), 50.0)
    mw_t = max(float(Descriptors.MolWt(mol_t)), 50.0)
    logp_p, logp_t = float(Crippen.MolLogP(mol_p)), float(Crippen.MolLogP(mol_t))
    logh_p, logh_t = estimate_log10_henry(mol_p), estimate_log10_henry(mol_t)

    f_fix_p, _ = armitage_free_fraction(logp_p, -6.5)
    f_fix_t, _ = armitage_free_fraction(logp_t, -6.5)
    f_vol_p, hs_p = armitage_free_fraction(logp_p, logh_p)
    f_vol_t, hs_t = armitage_free_fraction(logp_t, logh_t)

    fup_p, cl_p = estimate_fup_clint(mol_p)
    fup_t, cl_t = estimate_fup_clint(mol_t)

    # Human physiological parameters (70 kg adult, Q_h = 90 L/h, GFR = 6.7 L/h, 1.1e8 hep/g * 1500g)
    q_h = 90.0
    gfr = 6.7
    hpgl_scale = 1.1e8 * 1500.0 * 60.0 / 1e12  # converts uL/min/10^6 hep -> L/h (~9.9 L/h per unit)

    def _cl_tot_Lh(fup: float, cl_int: float) -> float:
        cl_h = q_h * (fup * cl_int * hpgl_scale) / (q_h + fup * cl_int * hpgl_scale)
        return max(cl_h + gfr * fup, 0.05)

    cl_tot_p = _cl_tot_Lh(fup_p, cl_p)
    cl_tot_t = _cl_tot_Lh(fup_t, cl_t)

    # Nominal uM -> free uM
    pod_nom_p = 10.0 ** (6.0 - pac50_p)
    pod_nom_t = 10.0 ** (6.0 - pac50_t)
    pod_free_p = pod_nom_p * f_vol_p
    pod_free_t = pod_nom_t * f_vol_t

    is_hepatic = rxn_class in HEPATIC_RXNS
    route = "Intrahepatic C_ss,free" if is_hepatic else "Oral AED (Env. TP)"

    # Steady-state free plasma concentration per 1 mg/kg/day oral intake (uM / (mg/kg/day))
    # C_ss,tot (uM) = (Dose_mgkgday * 70 / 24) / (MW * 1e-3) / CL_tot_Lh
    def _css_free_uM(dose_mgkgday: float, mw: float, fup: float, cl_tot: float, f_abs: float = 0.85) -> float:
        rate_umol_h = (dose_mgkgday * 70.0 / 24.0) * f_abs / (mw * 1e-3)
        return (rate_umol_h / cl_tot) * fup

    exp_p = max(float(seem3_u95) if pd.notna(seem3_u95) and float(seem3_u95) > 0 else 1e-7, 1e-9)

    # Point estimates (volatility-corrected)
    css_p = _css_free_uM(exp_p, mw_p, fup_p, cl_tot_p)
    ber_p = pod_free_p / max(css_p, 1e-12)

    if is_hepatic:
        # Intrahepatic formation fraction f_m = 0.25 (molar conversion from absorbed parent dose)
        f_m = 0.25
        rate_tp_umol_h = (exp_p * 70.0 / 24.0) * 0.85 * f_m / (mw_p * 1e-3)
        css_t = (rate_tp_umol_h / cl_tot_t) * fup_t
        ber_t = pod_free_t / max(css_t, 1e-12)
        aed_t_mgkgday = (pod_free_t / max(fup_t, 1e-4)) * cl_tot_t * (mw_t * 1e-3) * 24.0 / (70.0 * 0.85)
    else:
        # Environmental TP ingested orally at yield = 0.10 of parent SEEM3 exposure
        yld = 0.10
        css_t = _css_free_uM(exp_p * yld, mw_t, fup_t, cl_tot_t)
        ber_t = pod_free_t / max(css_t, 1e-12)
        aed_t_mgkgday = (pod_free_t / max(fup_t, 1e-4)) * cl_tot_t * (mw_t * 1e-3) * 24.0 / (70.0 * 0.85)

    # Fixed-logH BER_t for direct volatility comparison
    ber_t_fixed = ber_t * (f_fix_t / max(f_vol_t, 1e-6))

    # 10,000-draw Monte Carlo: Tobit heteroscedastic sigma + QSAR-ADME log10 error (0.50) + yield/f_m log10 SD (0.35)
    sig_eff = float(np.clip(sigma_t if pd.notna(sigma_t) else 0.70, 0.25, 1.50))
    tot_log_sd = float(np.sqrt(sig_eff ** 2 + 0.50 ** 2 + 0.35 ** 2))
    log_ber_draws = np.log10(max(ber_t, 1e-9)) + rng.normal(0.0, tot_log_sd, size=n_mc)
    p_ber_lt_100 = float(np.mean(log_ber_draws < 2.0))
    p_ber_lt_10 = float(np.mean(log_ber_draws < 1.0))

    fold_risk_amp = ber_p / max(ber_t, 1e-9)
    if ber_t < 10.0:
        band = "<10 (High Priority)"
    elif ber_t < 100.0:
        band = "10-100 (Moderate-High)"
    elif ber_t < 1000.0:
        band = "100-1,000 (Watchlist)"
    else:
        band = ">1,000 (Low Priority)"

    return {
        "route": route,
        "logH_parent": round(logh_p, 2),
        "logH_tp": round(logh_t, 2),
        "headspace_loss_tp_pct": round(100.0 * hs_t, 1),
        "is_volatile_voc": bool(hs_t > 0.50 or logh_t > -3.0),
        "f_free_tp_vol": round(f_vol_t, 4),
        "fup_tp": round(fup_t, 4),
        "cl_tot_tp_Lh": round(cl_tot_t, 2),
        "aed_tp_mgkgday": round(aed_t_mgkgday, 5),
        "ber_parent_vol": round(ber_p, 2),
        "ber_tp_fixed_logH": round(ber_t_fixed, 2),
        "ber_tp_vol": round(ber_t, 2),
        "risk_amp_fold_vol": round(fold_risk_amp, 2),
        "net_risk_amplified": bool(ber_t < ber_p),
        "tierB_risk_band": band,
        "p_ber_lt_100": round(p_ber_lt_100, 4),
        "p_ber_lt_10": round(p_ber_lt_10, 4),
    }


def main() -> None:
    d84 = REPO_ROOT / "outputs" / "stage4_v4_19axis_84k"
    amp = pd.read_csv(d84 / "v4_full84k_all_amplified_edges.csv", low_memory=False)
    amp["v4_confidence_tier"] = amp["top_amplified_axis"].map(LOCKED_TIER_MAP).fillna("Tier C")

    # 1. Pharmacophore guard: verify nitrogen atom presence for basic-amine GPCR axes!
    n_counts = []
    for smi in amp["tp_smiles"]:
        m = Chem.MolFromSmiles(str(smi))
        n_counts.append(sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 7) if m else 0)
    amp["tp_num_N"] = n_counts
    amine_axes = {"sympathomimetic_agonist", "htr2b_valvulopathy"}
    bad_no_n = amp["top_amplified_axis"].isin(amine_axes) & (amp["tp_num_N"] == 0)
    n_no_n_removed = int(bad_no_n.sum())
    print(f"Pharmacophore N>=1 guard on basic-amine GPCRs: flagged & removed {n_no_n_removed} nitrogen-free outliers out of {len(amp)} amplified edges.", flush=True)

    amp_clean = amp[~bad_no_n].copy().reset_index(drop=True)
    amp_clean.to_csv(d84 / "v4_full84k_all_amplified_edges_clean.csv", index=False)

    # Filter to In-Domain (T >= 0.30) + Tier A / Tier B for quantitative/semi-quantitative IVIVE!
    cand = amp_clean[(amp_clean["in_tanimoto_ad_030"] == True) & (amp_clean["v4_confidence_tier"].isin(["Tier A", "Tier B"]))].copy()
    print(f"Running Volatility-Corrected Split-Route IVIVE + 10k MC on {len(cand)} In-Domain (T>=0.30) Tier A/B bioactivated edges...", flush=True)

    rng = np.random.default_rng(42)
    ivive_rows = []
    for _, r in cand.iterrows():
        mp = Chem.MolFromSmiles(str(r["parent_smiles"]))
        mt = Chem.MolFromSmiles(str(r["tp_smiles"]))
        if mp is None or mt is None:
            continue
        res = compute_split_route_ber_mc(
            mol_p=mp, mol_t=mt,
            pac50_p=float(r["parent_top_axis_pac50"]),
            pac50_t=float(r["tp_top_axis_pac50"]),
            sigma_t=float(r.get("tp_top_axis_total_sigma", 0.70)),
            seem3_u95=float(r.get("seem3_u95_mgkgday", 1e-7)),
            rxn_class=str(r["reaction_class"]),
            rng=rng,
        )
        rec = {
            "parent_name": str(r.get("parent_name", "")),
            "parent_smiles": str(r["parent_smiles"]),
            "tp_smiles": str(r["tp_smiles"]),
            "tp_inchikey14": str(r.get("tp_inchikey14", "")),
            "hrms_mz_pos_MH": r.get("hrms_mz_pos_MH", np.nan),
            "reaction_class": str(r["reaction_class"]),
            "top_amplified_axis": str(r["top_amplified_axis"]),
            "v4_confidence_tier": str(r["v4_confidence_tier"]),
            "schymanski_level": "Level 3-4 (SusDat/Exposome)" if bool(r.get("ms_external_hrms_flag", False)) else "Level 5 (Unmonitored)",
            "is_pharma_ppcp": bool(r.get("is_pharma_ppcp", False)),
            "parent_pac50": round(float(r["parent_top_axis_pac50"]), 4),
            "tp_pac50": round(float(r["tp_top_axis_pac50"]), 4),
            "delta_pac50": round(float(r["max_delta_pac50"]), 4),
            "tobit_sigma_tp": round(float(r.get("tp_top_axis_total_sigma", 0.70)), 4),
            "tp_tanimoto_ad": round(float(r["tp_max_tanimoto_to_axis_actives"]), 4),
            "seem3_u95_mgkgday": r.get("seem3_u95_mgkgday", np.nan),
        }
        rec.update(res)
        ivive_rows.append(rec)

    iv_df = pd.DataFrame(ivive_rows).sort_values(["is_volatile_voc", "ber_tp_vol"], ascending=[True, True]).reset_index(drop=True)
    iv_df.to_csv(d84 / "v4_ivive_volatility_corrected_ber_all_ad030_tierAB.csv", index=False)

    # Summary stats
    non_vol = iv_df[~iv_df["is_volatile_voc"]].copy()
    net_amp = non_vol[non_vol["net_risk_amplified"]]
    lt100_all = non_vol[non_vol["ber_tp_vol"] < 100.0]
    lt100_tierA = lt100_all[lt100_all["v4_confidence_tier"] == "Tier A"]
    lt100_tierB = lt100_all[lt100_all["v4_confidence_tier"] == "Tier B"]
    rescued = non_vol[~non_vol["net_risk_amplified"]]

    summary = {
        "n_amplified_raw_tobit": int(len(amp)),
        "n_removed_nitrogen_free_gpcr": n_no_n_removed,
        "n_amplified_clean_tobit": int(len(amp_clean)),
        "n_clean_in_ad_030": int(amp_clean["in_tanimoto_ad_030"].sum()),
        "n_clean_tierAB_ad030_ivive": int(len(iv_df)),
        "n_volatile_voc_flagged": int(iv_df["is_volatile_voc"].sum()),
        "n_non_volatile_tierAB_ad030": int(len(non_vol)),
        "n_net_risk_amplified_non_vol": int(len(net_amp)),
        "n_ivive_rescued_non_vol": int(len(rescued)),
        "n_non_vol_ber_lt_100_total": int(len(lt100_all)),
        "n_non_vol_ber_lt_100_tierA": int(len(lt100_tierA)),
        "n_non_vol_ber_lt_100_tierB": int(len(lt100_tierB)),
        "tier_counts_clean_ad030": amp_clean[amp_clean["in_tanimoto_ad_030"]]["v4_confidence_tier"].value_counts().to_dict(),
        "axis_counts_clean_ad030": amp_clean[amp_clean["in_tanimoto_ad_030"]]["top_amplified_axis"].value_counts().to_dict(),
    }
    (d84 / "v4_ivive_ber_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ v4.0 VOLATILITY-CORRECTED IVIVE SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    show_cols = ["parent_name", "reaction_class", "top_amplified_axis", "v4_confidence_tier", "schymanski_level", "delta_pac50", "tp_tanimoto_ad", "logH_tp", "ber_parent_vol", "ber_tp_vol", "risk_amp_fold_vol", "p_ber_lt_100"]
    print("\n=== TOP 15 NON-VOLATILE TIER A + TIER B HIGH-RISK PRIORITIES (BER_vol < 100) ===", flush=True)
    print(lt100_all[show_cols].drop_duplicates("parent_name").head(15).to_string(index=False), flush=True)

    print("\n=== TOP 10 VOLATILE VOCs FLAGGED BY REAL logH CORRECTION ===", flush=True)
    print(iv_df[iv_df["is_volatile_voc"]][show_cols].drop_duplicates("parent_name").head(10).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
