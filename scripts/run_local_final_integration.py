"""Final Publication Integration: Real NORMAN SusDat 2025 + Blood Exposome + EPA ExpoCast SEEM3 + CRAN R httk 3.0.1.

Combines:
1. GPU RTX 4090 Dual-Stream D-MPNN 5-Ensemble amplification predictions (`tp_toxicity_amplification_scan.csv`)
2. Real-world HRMS & human-blood InChIKey-14 collision (`norman_susdat_2025.csv`, `blood_exposome_matched.csv`, CompTox)
3. Real EPA ExpoCast SEEM3 median human exposure (`expocast_seem3_clean.csv`, mg/kg-bw/day)
4. Real EPA CRAN R `httk 3.0.1` Armitage + Monte Carlo 3compartmentss + Total Clearance outputs (`httk_ivive_output.csv`)
5. Chemical domain tagging (`is_pharma_ppcp` vs pure industrial/environmental) for Figure 5 wet-lab prioritization.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage2_tp_darkmatter.collide_hrms_evidence import collide_tps_with_hrms_libraries
from src.stage4_ivive_ber.compute_net_risk_amplification import compute_split_route_ber_and_net_risk
from src.stage5_validation.select_wetlab_pairs import select_wetlab_shortlist

logger = logging.getLogger(__name__)


def load_expocast_lookup(reference_dir: Path) -> dict[str, float]:
    p = reference_dir / "expocast_seem3_clean.csv"
    df = pd.read_csv(p, low_memory=False)
    lookup = {}
    for ik14, val in zip(df["inchikey14"].astype(str), pd.to_numeric(df["expocast_median_mgkgday"], errors="coerce")):
        if len(ik14) >= 14 and pd.notna(val) and val > 0:
            lookup[ik14[:14].upper()] = float(val)
    logger.info("Loaded real EPA ExpoCast SEEM3 exposure for %d unique InChIKey-14.", len(lookup))
    return lookup


def load_domain_lookup(splits_csv: Path) -> dict[str, str]:
    if not splits_csv.exists():
        return {}
    df = pd.read_csv(splits_csv, usecols=["inchikey14", "domain"], low_memory=False)
    return dict(zip(df["inchikey14"].astype(str).str[:14].str.upper(), df["domain"].astype(str)))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")

    scan_dir = REPO_ROOT / "outputs" / "stage4_darkmatter_scan"
    r_dir = REPO_ROOT / "outputs" / "stage4_r_httk"
    ref_dir = REPO_ROOT / "data" / "raw" / "screening"

    amp_csv = scan_dir / "stage3_amplification" / "tp_toxicity_amplification_scan.csv"
    adme_csv = scan_dir / "stage4_ivive" / "adme_parameters_for_httk.csv"
    httk_out_csv = r_dir / "httk_ivive_output.csv"

    amp_df = pd.read_csv(amp_csv, low_memory=False)
    adme_df = pd.read_csv(adme_csv, low_memory=False)
    logger.info("Loaded %d Parent->TP edges and %d ADME records.", len(amp_df), len(adme_df))

    # 1. Re-collide ALL 13,763 TPs against real NORMAN SusDat 2025 + Blood Exposome + CompTox
    comptox_ik14_set = set(amp_df["parent_inchikey14"].dropna().astype(str).str[:14].str.upper())
    amp_collided, coll_summary = collide_tps_with_hrms_libraries(
        amp_df,
        reference_dir=ref_dir,
        output_dir=scan_dir / "stage2_tps",
        in_memory_references={"epa_comptox_toxcast_registered": comptox_ik14_set},
    )

    # 2. Tag chemical domain (drug/dual PPCP vs pure industrial/environmental)
    domain_lookup = load_domain_lookup(REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv")
    amp_collided["parent_chemical_domain"] = (
        amp_collided["parent_inchikey14"].astype(str).str[:14].str.upper().map(domain_lookup).fillna("environmental_comptox")
    )
    amp_collided["is_pharma_ppcp"] = amp_collided["parent_chemical_domain"].isin(["drug", "dual"])
    amp_collided.to_csv(amp_csv, index=False)

    # 3. Run Split-Route BER with 100% real CRAN R httk 3.0.1 + real EPA ExpoCast SEEM3 exposure
    exp_lookup = load_expocast_lookup(ref_dir)
    amp_only = amp_collided[amp_collided["is_toxicity_amplified"] == True].copy()
    ber_df, summary = compute_split_route_ber_and_net_risk(
        amp_only,
        adme_df,
        output_dir=r_dir,
        httk_r_output_csv=httk_out_csv,
        exposure_lookup=exp_lookup,
    )

    # 4. Compute detailed R httk coverage & industrial/environmental breakdown
    httk_out = pd.read_csv(httk_out_csv, low_memory=False)
    summary["r_httk_coverage"] = {
        "n_molecules": int(len(httk_out)),
        "n_armitage_ok": int((httk_out["armitage_status"] == "ok").sum()) if "armitage_status" in httk_out.columns else 0,
        "n_aed_ok": int(httk_out["aed_p5_mgkgday"].notna().sum()),
        "n_cl_total_ok": int(httk_out["cl_total_Lhkg"].notna().sum()),
    }
    net_amp = ber_df[ber_df["is_net_risk_amplified"] == True]
    summary["n_net_risk_pure_industrial_env"] = int((net_amp["is_pharma_ppcp"] == False).sum())
    summary["n_net_risk_pharma_ppcp"] = int((net_amp["is_pharma_ppcp"] == True).sum())
    summary["n_net_risk_ext_hrms_and_seem3"] = int(
        ((net_amp["ms_external_hrms_flag"] == True) & (net_amp["parent_exposure_source"] == "expocast_seem3")).sum()
    )
    summary["n_net_risk_pure_env_ext_hrms_and_seem3"] = int(
        (
            (net_amp["is_pharma_ppcp"] == False)
            & (net_amp["ms_external_hrms_flag"] == True)
            & (net_amp["parent_exposure_source"] == "expocast_seem3")
        ).sum()
    )

    # 5. Export Top 50 Watchlist & Figure 5 Wet-Lab Shortlists (All + Pure Industrial/Environmental)
    top50 = net_amp.head(50).copy()
    top50.to_csv(r_dir / "top50_net_risk_amplified_watchlist.csv", index=False, encoding="utf-8-sig")

    wetlab_dir = r_dir / "stage5_wetlab"
    shortlist_all = select_wetlab_shortlist(ber_df, output_dir=wetlab_dir, top_n=25, min_axes_in_ad=1)
    shortlist_env = select_wetlab_shortlist(
        ber_df[ber_df["is_pharma_ppcp"] == False].copy(),
        output_dir=wetlab_dir / "industrial_env_only",
        top_n=25,
        min_axes_in_ad=1,
    )
    summary["n_wetlab_all_shortlist"] = int(len(shortlist_all))
    summary["n_wetlab_industrial_env_shortlist"] = int(len(shortlist_env))

    (r_dir / "net_risk_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Update darkmatter_master_summary.json with exact NORMAN 2025 + Blood Exposome collision stats
    dm_path = scan_dir / "darkmatter_master_summary.json"
    if dm_path.exists():
        dm = json.loads(dm_path.read_text(encoding="utf-8"))
    else:
        dm = {}
    dm["stage2_tp_collision"] = coll_summary
    dm["stage4_r_httk_real_seem3_ber"] = summary
    dm_path.write_text(json.dumps(dm, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ FINAL COLLISION SUMMARY (NORMAN 2025 + BLOOD EXPOSOME) ================")
    print(json.dumps(coll_summary, indent=2, ensure_ascii=False))
    print("\n================ FINAL REAL R HTTK 3.0.1 + REAL SEEM3 BER SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
