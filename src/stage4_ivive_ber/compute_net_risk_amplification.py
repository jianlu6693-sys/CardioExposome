"""Stage 4C: Split-Route IVIVE Calculator & Net Risk Amplification (BER_TP < BER_parent) Engine.

Implements Adjustment 1 strictly:
- Track A (`parent` & `environmental` TPs):
    * Uses oral AED (from `run_httk_ivive.R` when available, or well-stirred 3-compartment analytical
      Python equivalent for offline/unit-test verification) vs. external exposure:
      `BER_env_TP = AED_P5 / Exposure_env_TP`
      where `Exposure_env_TP` prioritizes real monitoring (Tier 1 EMPODAT/Blood Exposome), else
      `Parent_ExpoCast * f_conv` across sensitivity fractions `f_conv in (0.01, 0.10, 0.50)`.
- Track B (`human_hepatic` metabolites generated IN VIVO in the liver):
    * Bypasses oral gut absorption & first-pass double counting!
    * Computes in vivo steady-state unbound plasma concentration directly via mass balance:
      `C_ss_free_TP (uM) = (Dose_parent_mgkgday * F_abs_parent * f_m * fup_TP) / (Cl_total_TP_Lhkg * 24 * MW_TP) * 1e6`
      and `BER_hepatic_TP = C_POD_free_uM / C_ss_free_TP`.
- Net Risk Amplification Gate:
    * `is_net_risk_amplified = (is_toxicity_amplified) & (BER_TP_nominal < BER_parent)`
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)

# Standard human physiological constants (70 kg adult, EPA HTTK defaults)
HUMAN_QH_LHKG = 1.24          # Hepatic blood flow (L/h/kg)
HUMAN_GFR_LHKG = 0.095        # Glomerular filtration rate (L/h/kg)
HEPATOCELLULARITY = 110e6     # 110 x 10^6 hepatocytes / g liver
LIVER_G_PER_KG = 21.4         # g liver / kg body weight


def analytical_armitage_free_uM(nominal_uM: float, logp: float, fup: float) -> float:
    """Analytical approximation of Armitage in vitro free-fraction partitioning (used when R httk is offline)."""
    # High logP chemicals partition strongly to serum albumin & well plastic
    f_free_media = 1.0 / (1.0 + 0.10 * (10.0 ** max(logp - 1.5, 0.0)) * 0.05)
    f_free = float(np.clip(min(f_free_media, max(fup * 5.0, 0.02)), 0.005, 1.0))
    return float(nominal_uM * f_free)


def analytical_well_stirred_clearance_Lhkg(clint_uLmin1e6: float, fup: float, is_pfas: bool = False) -> float:
    """Human total systemic clearance (L/h/kg) = well-stirred hepatic + passive renal (GFR * fup).

    For PFAS candidates, applies renal tubular reabsorption damping (0.05x passive GFR) to avoid
    underestimating long biological half-lives.
    """
    # Scale Cl_int (uL/min/10^6 cells) -> L/h/kg
    clint_Lhkg = float(clint_uLmin1e6) * 1e-6 * 60.0 * (HEPATOCELLULARITY / 1e6) * LIVER_G_PER_KG
    cl_hep = (HUMAN_QH_LHKG * fup * clint_Lhkg) / (HUMAN_QH_LHKG + fup * clint_Lhkg + 1e-12)
    renal_factor = 0.05 if is_pfas else 1.0
    cl_ren = HUMAN_GFR_LHKG * fup * renal_factor
    return float(max(cl_hep + cl_ren, 1e-5))


def analytical_oral_aed_mgkgday(
    pod_free_uM: float,
    mw: float,
    fup: float,
    clint: float,
    is_pfas: bool = False,
    f_abs: float = 0.85,
) -> float:
    """Oral Administered Equivalent Dose (mg/kg/day) using 3-compartment steady-state equation.

    C_ss_total (uM) = (Dose_mgkgday * F_oral) / (Cl_total_Lhkg * 24 * MW) * 1e6
    C_ss_free  (uM) = C_ss_total * fup
    => AED_oral (mg/kg/day) = (pod_free_uM / fup) * Cl_total_Lhkg * 24 * MW / (1e6 * F_oral)
    """
    cl_total = analytical_well_stirred_clearance_Lhkg(clint, fup, is_pfas=is_pfas)
    clint_Lhkg = float(clint) * 1e-6 * 60.0 * (HEPATOCELLULARITY / 1e6) * LIVER_G_PER_KG
    # Hepatic extraction ratio E_h -> first-pass bioavailability F_h = 1 - E_h
    e_h = (fup * clint_Lhkg) / (HUMAN_QH_LHKG + fup * clint_Lhkg + 1e-12)
    f_oral = max(f_abs * (1.0 - e_h), 0.02)
    aed = (pod_free_uM / max(fup, 1e-4)) * cl_total * 24.0 * mw / (1e6 * f_oral)
    return float(aed)


def hepatic_metabolite_css_free_uM(
    parent_dose_mgkgday: float,
    f_abs_parent: float,
    f_m: float,
    tp_mw: float,
    tp_fup: float,
    tp_cl_total_Lhkg: float,
) -> float:
    """Track B mass-balance steady-state unbound plasma concentration (uM) for a human hepatic metabolite.

    Strictly avoids double-counting oral absorption & first-pass clearance!
    Rate_formation (mg/kg/h) = (parent_dose_mgkgday * f_abs_parent * f_m) / 24
    C_ss_total_TP (mg/L)     = Rate_formation / tp_cl_total_Lhkg
    C_ss_free_TP  (uM)       = (C_ss_total_TP / tp_mw) * 1e3 * tp_fup
    """
    rate_mgkgh = (parent_dose_mgkgday * f_abs_parent * f_m) / 24.0
    css_total_mgL = rate_mgkgh / max(tp_cl_total_Lhkg, 1e-5)
    css_total_uM = (css_total_mgL / max(tp_mw, 1.0)) * 1e3  # (mg/L) / (g/mol) = mmol/L -> *1000 = uM
    return float(css_total_uM * tp_fup)


def compute_split_route_ber_and_net_risk(
    amp_df: pd.DataFrame,
    adme_df: pd.DataFrame,
    output_dir: Path,
    httk_r_output_csv: Optional[Path] = None,
    exposure_lookup: Optional[Dict[str, float]] = None,
    default_parent_exposure_mgkgday: float = 1e-4,
    env_f_conv_nominal: float = 0.10,
    hepatic_fm_nominal: float = 0.30,
) -> Tuple[pd.DataFrame, Dict]:
    """Compute Parent & TP BER via strict Split-Route IVIVE and flag Net Risk Amplification."""
    output_dir.mkdir(parents=True, exist_ok=True)
    adme_map = adme_df.set_index("inchikey14").to_dict(orient="index")

    httk_map: Dict[str, Dict] = {}
    if httk_r_output_csv is not None and httk_r_output_csv.exists():
        hdf = pd.read_csv(httk_r_output_csv)
        httk_map = hdf.set_index("inchikey14").to_dict(orient="index")
        logger.info("Loaded R httk Monte Carlo IVIVE outputs for %d compounds.", len(httk_map))

    exp_map = exposure_lookup or {}
    rows = []

    for _, r in amp_df.iterrows():
        p_ik = str(r["parent_inchikey14"])
        t_ik = str(r["tp_inchikey14"])
        origin = str(r["tp_origin"])

        p_adme = adme_map.get(p_ik)
        t_adme = adme_map.get(t_ik)
        if not p_adme or not t_adme:
            continue

        p_pod_nom = float(r["parent_pod_uM"])
        t_pod_nom = float(r["tp_pod_uM"])
        if not (np.isfinite(p_pod_nom) and np.isfinite(t_pod_nom) and p_pod_nom > 0 and t_pod_nom > 0):
            continue

        parent_in_exp = p_ik in exp_map
        parent_exp = float(exp_map[p_ik]) if parent_in_exp else float(default_parent_exposure_mgkgday)
        parent_exp_source = "expocast_seem3" if parent_in_exp else "default_fallback"

        # --- Parent (always Track A Oral) ---
        p_httk = httk_map.get(p_ik, {})
        if pd.notna(p_httk.get("aed_p5_mgkgday", np.nan)):
            p_pod_free = float(p_httk["pod_free_uM"])
            p_aed = float(p_httk["aed_p5_mgkgday"])
            ivive_engine = "r_httk_mc"
        else:
            p_pod_free = analytical_armitage_free_uM(p_pod_nom, p_adme["logp"], p_adme["fup"])
            p_aed = analytical_oral_aed_mgkgday(
                p_pod_free, p_adme["mw"], p_adme["fup"], p_adme["clint"], is_pfas=bool(p_adme["is_pfas"])
            )
            ivive_engine = "analytical_3comp_fallback"

        ber_parent = p_aed / max(parent_exp, 1e-12)

        # --- Transformation Product: STRICT SPLIT ROUTE ---
        t_httk = httk_map.get(t_ik, {})
        if pd.notna(t_httk.get("pod_free_uM", np.nan)):
            t_pod_free = float(t_httk["pod_free_uM"])
        else:
            t_pod_free = analytical_armitage_free_uM(t_pod_nom, t_adme["logp"], t_adme["fup"])

        if origin == "human_hepatic":
            # Track B: Human Hepatic Metabolite -> Mass-balance steady-state C_ss,free vs C_POD,free!
            route_used = "track_B_hepatic_mass_balance"
            if pd.notna(t_httk.get("cl_total_Lhkg", np.nan)):
                t_cl = float(t_httk["cl_total_Lhkg"])
            else:
                t_cl = analytical_well_stirred_clearance_Lhkg(
                    t_adme["clint"], t_adme["fup"], is_pfas=bool(t_adme["is_pfas"])
                )
            css_free_low = hepatic_metabolite_css_free_uM(parent_exp, 0.85, 0.10, t_adme["mw"], t_adme["fup"], t_cl)
            css_free_nom = hepatic_metabolite_css_free_uM(parent_exp, 0.85, hepatic_fm_nominal, t_adme["mw"], t_adme["fup"], t_cl)
            css_free_high = hepatic_metabolite_css_free_uM(parent_exp, 0.85, 1.00, t_adme["mw"], t_adme["fup"], t_cl)

            ber_tp_low_conv = t_pod_free / max(css_free_low, 1e-15)
            ber_tp_nom = t_pod_free / max(css_free_nom, 1e-15)
            ber_tp_high_conv = t_pod_free / max(css_free_high, 1e-15)
            tp_aed_val = np.nan
            tp_css_free_val = css_free_nom
            tp_exp_source = "hepatic_mass_balance_from_parent"
        else:
            # Track A: Environmental TP -> Oral AED vs External Exposure (monitoring or f_conv sensitivity)
            route_used = "track_A_oral_httk"
            if pd.notna(t_httk.get("aed_p5_mgkgday", np.nan)):
                t_aed = float(t_httk["aed_p5_mgkgday"])
            else:
                t_aed = analytical_oral_aed_mgkgday(
                    t_pod_free, t_adme["mw"], t_adme["fup"], t_adme["clint"], is_pfas=bool(t_adme["is_pfas"])
                )
            if t_ik in exp_map:
                tp_exp_nom = float(exp_map[t_ik])
                ber_tp_low_conv = t_aed / max(tp_exp_nom, 1e-12)
                ber_tp_nom = ber_tp_low_conv
                ber_tp_high_conv = ber_tp_low_conv
                tp_exp_source = "expocast_seem3_direct"
            else:
                ber_tp_low_conv = t_aed / max(parent_exp * 0.01, 1e-12)
                ber_tp_nom = t_aed / max(parent_exp * env_f_conv_nominal, 1e-12)
                ber_tp_high_conv = t_aed / max(parent_exp * 0.50, 1e-12)
                tp_exp_source = "parent_scaled_fconv"
            tp_aed_val = t_aed
            tp_css_free_val = np.nan

        ber_ratio = ber_tp_nom / max(ber_parent, 1e-12)  # < 1.0 means NET RISK AMPLIFICATION!
        is_net_risk_amp = bool(r.get("is_toxicity_amplified", False)) and (ber_tp_nom < ber_parent)

        row_out = r.to_dict()
        row_out.update(
            {
                "ivive_engine": ivive_engine,
                "ivive_route": route_used,
                "parent_exposure_source": parent_exp_source,
                "tp_exposure_source": tp_exp_source,
                "parent_exposure_mgkgday": parent_exp,
                "parent_pod_free_uM": round(p_pod_free, 6),
                "parent_aed_mgkgday": round(p_aed, 6),
                "ber_parent": round(ber_parent, 4),
                "tp_pod_free_uM": round(t_pod_free, 6),
                "tp_aed_mgkgday": round(tp_aed_val, 6) if np.isfinite(tp_aed_val) else np.nan,
                "tp_css_free_uM": round(tp_css_free_val, 8) if np.isfinite(tp_css_free_val) else np.nan,
                "ber_tp_conservative_low_conv": round(ber_tp_low_conv, 4),
                "ber_tp_nominal": round(ber_tp_nom, 4),
                "ber_tp_high_conv": round(ber_tp_high_conv, 4),
                "ber_tp_to_parent_ratio": round(ber_ratio, 4),
                "is_net_risk_amplified": is_net_risk_amp,
                "is_high_priority_ber_lt_100": bool(ber_tp_nom < 100.0),
                "tp_pfas_sensitivity_flag": bool(t_adme["is_pfas"]),
            }
        )
        rows.append(row_out)

    res_df = pd.DataFrame(rows)
    if len(res_df) > 0:
        res_df = res_df.sort_values(["is_net_risk_amplified", "ber_tp_nominal"], ascending=[False, True]).reset_index(drop=True)
    save_table(res_df, output_dir, "net_risk_amplification_watchlist")

    net_amp = res_df[res_df["is_net_risk_amplified"]] if len(res_df) else pd.DataFrame()
    summary = {
        "n_pairs_evaluated": int(len(res_df)),
        "n_pairs_with_real_expocast": int((res_df["parent_exposure_source"] == "expocast_seem3").sum()) if len(res_df) else 0,
        "n_net_risk_amplified": int(len(net_amp)),
        "n_net_risk_with_real_expocast": int((net_amp["parent_exposure_source"] == "expocast_seem3").sum()) if len(net_amp) else 0,
        "n_high_priority_ber_lt_100": int(res_df["is_high_priority_ber_lt_100"].sum()) if len(res_df) else 0,
        "net_risk_by_route": net_amp["ivive_route"].value_counts().to_dict() if len(net_amp) else {},
        "net_risk_with_ms_detection": int(net_amp["ms_detected_flag"].sum()) if ("ms_detected_flag" in net_amp.columns and len(net_amp)) else 0,
        "net_risk_with_external_hrms": int(net_amp["ms_external_hrms_flag"].sum()) if ("ms_external_hrms_flag" in net_amp.columns and len(net_amp)) else 0,
    }
    (output_dir / "net_risk_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Split-route IVIVE & BER complete: %d net-risk-amplified pairs.", len(net_amp))
    return res_df, summary
