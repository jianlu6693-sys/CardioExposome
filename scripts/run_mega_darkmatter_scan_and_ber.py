"""Stage 2 Mega Inference + Dual-Exposure (SEEM3 Median & 95th Upper-Bound / Sensitive-Subpop)
Split-Route IVIVE & Net Risk Amplification Scanner.

Runs on the expanded 35,000-parent NORMAN SusDat 2025 + EPA CompTox dark-matter library:
- Default `--mode tier1`: scans ALL Parent->TP edges that have BOTH real NORMAN 2025 / Blood Exposome
  HRMS detection AND real US EPA SEEM3 exposure (fast on CPU or instant on RTX 4090 GPU!).
- `--mode all`: scans the entire 100,000+ Parent->TP mega library (recommended on RTX 4090 GPU).
- Computes strict Split-Route IVIVE (Track A Oral vs Track B Hepatic Mass-Balance) under BOTH:
  1. General-population Median SEEM3 exposure (`ber_tp_median`)
  2. Sensitive / 95th-percentile Upper-Bound SEEM3 exposure (`ber_tp_u95`, `ber_tp_sensitive_u95`)
- Also exports `httk_mega_input.csv` ready for 12-core CRAN R `httk 3.0.1` Monte Carlo verification.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
from src.stage4_ivive_ber.scan_toxicity_amplification import scan_parent_tp_amplification
from src.stage5_validation.select_wetlab_pairs import select_wetlab_shortlist

logger = logging.getLogger(__name__)


def compute_dual_exposure_split_route_ber(
    amp_df: pd.DataFrame,
    adme_df: pd.DataFrame,
    output_dir: Path,
    httk_r_output_csv: Path | None = None,
    env_f_conv: float = 0.10,
    hepatic_fm: float = 0.30,
) -> tuple[pd.DataFrame, dict]:
    """Compute Split-Route IVIVE BER under BOTH SEEM3 Median AND SEEM3 95th/Sensitive Upper-Bound Exposure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    adme_map = adme_df.set_index("inchikey14").to_dict(orient="index")

    httk_map = {}
    if httk_r_output_csv is not None and httk_r_output_csv.exists():
        hdf = pd.read_csv(httk_r_output_csv, low_memory=False)
        httk_map = hdf.set_index("inchikey14").to_dict(orient="index")
        logger.info("Loaded CRAN R httk 3.0.1 outputs for %d molecules.", len(httk_map))

    rows = []
    for _, r in amp_df.iterrows():
        p_ik = str(r["parent_inchikey14"])
        t_ik = str(r["tp_inchikey14"])
        origin = str(r["tp_origin"])
        p_adme = adme_map.get(p_ik)
        t_adme = adme_map.get(t_ik)
        if not p_adme or not t_adme:
            continue

        p_pod = float(r["parent_pod_uM"])
        t_pod = float(r["tp_pod_uM"])
        if not (np.isfinite(p_pod) and np.isfinite(t_pod) and p_pod > 0 and t_pod > 0):
            continue

        exp_med = float(r["seem3_median_mgkgday"]) if pd.notna(r.get("seem3_median_mgkgday")) and float(r["seem3_median_mgkgday"]) > 0 else np.nan
        exp_u95 = float(r["seem3_u95_mgkgday"]) if pd.notna(r.get("seem3_u95_mgkgday")) and float(r["seem3_u95_mgkgday"]) > 0 else np.nan
        exp_sens = float(r["seem3_sensitive_u95_mgkgday"]) if pd.notna(r.get("seem3_sensitive_u95_mgkgday")) and float(r["seem3_sensitive_u95_mgkgday"]) > 0 else exp_u95
        if not np.isfinite(exp_med):
            continue
        if not np.isfinite(exp_u95):
            exp_u95 = exp_med * 10.0
        if not np.isfinite(exp_sens):
            exp_sens = exp_u95

        # Parent (Track A Oral)
        p_h = httk_map.get(p_ik, {})
        if pd.notna(p_h.get("aed_p5_mgkgday", np.nan)):
            p_pod_free = float(p_h["pod_free_uM"])
            p_aed = float(p_h["aed_p5_mgkgday"])
            engine = "r_httk_3.0.1_mc"
        else:
            p_pod_free = analytical_armitage_free_uM(p_pod, p_adme["logp"], p_adme["fup"])
            p_aed = analytical_oral_aed_mgkgday(p_pod_free, p_adme["mw"], p_adme["fup"], p_adme["clint"], is_pfas=bool(p_adme["is_pfas"]))
            engine = "analytical_3comp_armitage"

        ber_p_med = p_aed / max(exp_med, 1e-15)
        ber_p_u95 = p_aed / max(exp_u95, 1e-15)
        ber_p_sens = p_aed / max(exp_sens, 1e-15)

        # TP (Strict Split-Route)
        t_h = httk_map.get(t_ik, {})
        if pd.notna(t_h.get("pod_free_uM", np.nan)):
            t_pod_free = float(t_h["pod_free_uM"])
        else:
            t_pod_free = analytical_armitage_free_uM(t_pod, t_adme["logp"], t_adme["fup"])

        if origin == "human_hepatic":
            route = "track_B_hepatic_mass_balance"
            t_cl = float(t_h["cl_total_Lhkg"]) if pd.notna(t_h.get("cl_total_Lhkg", np.nan)) else analytical_well_stirred_clearance_Lhkg(
                t_adme["clint"], t_adme["fup"], is_pfas=bool(t_adme["is_pfas"])
            )
            css_med = hepatic_metabolite_css_free_uM(exp_med, 0.85, hepatic_fm, t_adme["mw"], t_adme["fup"], t_cl)
            css_u95 = hepatic_metabolite_css_free_uM(exp_u95, 0.85, hepatic_fm, t_adme["mw"], t_adme["fup"], t_cl)
            css_sens = hepatic_metabolite_css_free_uM(exp_sens, 0.85, hepatic_fm, t_adme["mw"], t_adme["fup"], t_cl)
            ber_t_med = t_pod_free / max(css_med, 1e-18)
            ber_t_u95 = t_pod_free / max(css_u95, 1e-18)
            ber_t_sens = t_pod_free / max(css_sens, 1e-18)
            t_aed_val = np.nan
        else:
            route = "track_A_oral_httk"
            if pd.notna(t_h.get("aed_p5_mgkgday", np.nan)):
                t_aed = float(t_h["aed_p5_mgkgday"])
            else:
                t_aed = analytical_oral_aed_mgkgday(t_pod_free, t_adme["mw"], t_adme["fup"], t_adme["clint"], is_pfas=bool(t_adme["is_pfas"]))
            ber_t_med = t_aed / max(exp_med * env_f_conv, 1e-15)
            ber_t_u95 = t_aed / max(exp_u95 * env_f_conv, 1e-15)
            ber_t_sens = t_aed / max(exp_sens * env_f_conv, 1e-15)
            t_aed_val = t_aed

        ratio = ber_t_med / max(ber_p_med, 1e-15)
        is_net = bool(r.get("is_toxicity_amplified", False)) and (ber_t_med < ber_p_med)

        rec = r.to_dict()
        rec.update({
            "ivive_engine": engine,
            "ivive_route": route,
            "parent_exposure_source": "expocast_seem3_full",
            "parent_pod_free_uM": round(p_pod_free, 6),
            "parent_aed_mgkgday": round(p_aed, 6),
            "tp_pod_free_uM": round(t_pod_free, 6),
            "tp_aed_mgkgday": round(t_aed_val, 6) if np.isfinite(t_aed_val) else np.nan,
            "ber_parent": round(ber_p_med, 4),
            "ber_tp_nominal": round(ber_t_med, 4),
            "ber_parent_u95": round(ber_p_u95, 4),
            "ber_tp_u95": round(ber_t_u95, 4),
            "ber_tp_sensitive_u95": round(ber_t_sens, 4),
            "ber_tp_to_parent_ratio": round(ratio, 4),
            "is_net_risk_amplified": is_net,
            "is_high_priority_ber_med_lt_100": bool(ber_t_med < 100.0),
            "is_high_priority_ber_u95_lt_100": bool(ber_t_u95 < 100.0),
            "is_high_priority_ber_sens_lt_100": bool(ber_t_sens < 100.0),
        })
        rows.append(rec)

    res = pd.DataFrame(rows)
    if len(res):
        res = res.sort_values(["is_net_risk_amplified", "ber_tp_sensitive_u95"], ascending=[False, True]).reset_index(drop=True)
    res.to_csv(output_dir / "mega_net_risk_watchlist.csv", index=False, encoding="utf-8-sig")

    net = res[res["is_net_risk_amplified"] == True]
    env_net = net[net["is_pharma_ppcp"] == False] if "is_pharma_ppcp" in net.columns else net
    summary = {
        "n_pairs_with_real_seem3_evaluated": int(len(res)),
        "n_net_risk_amplified_real_seem3": int(len(net)),
        "n_net_risk_pure_industrial_env": int(len(env_net)),
        "n_net_risk_with_external_hrms": int(net["ms_external_hrms_flag"].sum()) if "ms_external_hrms_flag" in net.columns else 0,
        "n_net_risk_pure_env_AND_hrms": int(env_net["ms_external_hrms_flag"].sum()) if "ms_external_hrms_flag" in env_net.columns else 0,
        "n_net_risk_ber_median_lt_100": int(net["is_high_priority_ber_med_lt_100"].sum()),
        "n_net_risk_ber_u95_lt_100": int(net["is_high_priority_ber_u95_lt_100"].sum()),
        "n_net_risk_ber_sensitive_u95_lt_100": int(net["is_high_priority_ber_sens_lt_100"].sum()),
        "n_pure_env_hrms_ber_u95_lt_100": int(((env_net["ms_external_hrms_flag"] == True) & (env_net["is_high_priority_ber_u95_lt_100"] == True)).sum()) if len(env_net) else 0,
        "n_pure_env_hrms_ber_sens_lt_100": int(((env_net["ms_external_hrms_flag"] == True) & (env_net["is_high_priority_ber_sens_lt_100"] == True)).sum()) if len(env_net) else 0,
        "net_risk_by_route": net["ivive_route"].value_counts().to_dict() if len(net) else {},
        "net_risk_by_reaction": net["reaction_class"].value_counts().to_dict() if len(net) else {},
    }
    (output_dir / "mega_net_risk_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return res, summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tier1", "all"], default="tier1")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--httk-r-csv", type=Path, default=None)
    args = parser.parse_args()

    mega_dir = REPO_ROOT / "outputs" / "stage4_mega_darkmatter"
    in_csv = mega_dir / ("mega_tier1_hrms_and_seem3_tps.csv" if args.mode == "tier1" else "mega_tps_with_ms_and_seem3.csv")
    tp_df = pd.read_csv(in_csv, low_memory=False)
    logger.info("Loaded %d Parent->TP edges from %s (%d unique parents, %d unique TPs).",
                len(tp_df), in_csv.name, tp_df["parent_inchikey14"].nunique(), tp_df["tp_inchikey14"].nunique())

    gnn_dir = REPO_ROOT / "outputs" / "stage3_dual_stream"
    ckpts = sorted(gnn_dir.glob("dual_stream_split_scaffold_m*.pt"))
    cp_json = gnn_dir / "conformal_calibration_split_scaffold.json"

    amp_dir = mega_dir / f"scan_{args.mode}"
    amp_df, amp_sum = scan_parent_tp_amplification(
        tp_df,
        checkpoint_paths=ckpts,
        conformal_json=cp_json,
        output_dir=amp_dir,
        delta_threshold=1.0,
        max_ad_width_log10=2.5,
        device_str=args.device,
    )

    amp_only = amp_df[amp_df["is_toxicity_amplified"] == True].copy()
    logger.info("Found %d intrinsically toxicity-amplified pairs (delta_pAC50 >= 1.0) in %s!", len(amp_only), args.mode)

    uniq_mols = pd.concat([
        amp_only[["parent_inchikey14", "parent_smiles"]].rename(columns={"parent_inchikey14": "inchikey14", "parent_smiles": "smiles"}),
        amp_only[["tp_inchikey14", "tp_smiles"]].rename(columns={"tp_inchikey14": "inchikey14", "tp_smiles": "smiles"}),
    ], ignore_index=True).drop_duplicates(subset=["inchikey14"])

    adme_df = prepare_adme_table(
        uniq_mols,
        smiles_col="smiles",
        ik14_col="inchikey14",
        comptox_opera_csv=REPO_ROOT / "data" / "raw" / "toxcast" / "comptox_dtxsid_smiles.csv",
        output_dir=amp_dir / "ivive",
    )

    # Export ready-to-run CRAN R httk 3.0.1 input table for cloud verification!
    p_part = amp_only[["parent_inchikey14", "parent_pod_uM"]].rename(columns={"parent_inchikey14": "inchikey14", "parent_pod_uM": "robust_pod_uM"})
    p_part["tp_origin"] = "parent"
    t_part = amp_only[["tp_inchikey14", "tp_pod_uM", "tp_origin"]].rename(columns={"tp_inchikey14": "inchikey14", "tp_pod_uM": "robust_pod_uM"})
    httk_mols = pd.concat([p_part, t_part], ignore_index=True).sort_values("robust_pod_uM").drop_duplicates("inchikey14")
    httk_mols.merge(adme_df, on="inchikey14", how="inner").to_csv(amp_dir / "ivive" / "httk_mega_input.csv", index=False)

    ber_df, ber_sum = compute_dual_exposure_split_route_ber(
        amp_only, adme_df, output_dir=amp_dir / "ivive", httk_r_output_csv=args.httk_r_csv
    )

    # Export Top 30 Pure Industrial/Env strict net-risk shortlist!
    if "is_pharma_ppcp" in ber_df.columns:
        select_wetlab_shortlist(ber_df[ber_df["is_pharma_ppcp"] == False].copy(), output_dir=amp_dir / "wetlab_industrial_env", top_n=30, min_axes_in_ad=1)
    select_wetlab_shortlist(ber_df, output_dir=amp_dir / "wetlab_all", top_n=30, min_axes_in_ad=1)

    print("\n================ MEGA DARK-MATTER AMPLIFICATION SUMMARY ================")
    print(json.dumps(amp_sum, indent=2, ensure_ascii=False))
    print("\n================ MEGA DUAL-EXPOSURE (MEDIAN + U95 + SENSITIVE) BER SUMMARY ================")
    print(json.dumps(ber_sum, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
