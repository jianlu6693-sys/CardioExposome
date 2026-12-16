"""Run real EPA R `httk` (Armitage free concentration + Monte Carlo 3compartmentss AED + total clearance)
on our dark-matter toxicity-amplified candidates and re-compute true R `httk` Split-Route Net Risk BER.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage4_ivive_ber.compute_net_risk_amplification import compute_split_route_ber_and_net_risk
from src.stage5_validation.select_wetlab_pairs import select_wetlab_shortlist

logger = logging.getLogger(__name__)


def load_expocast_lookup(reference_dir: Path) -> dict[str, float]:
    p = reference_dir / "expocast_seem3_clean.csv"
    if not p.exists():
        logger.warning("No expocast_seem3_clean.csv in %s; using default fallback exposure.", reference_dir)
        return {}
    df = pd.read_csv(p, low_memory=False)
    lookup = {}
    for ik14, val in zip(df["inchikey14"].astype(str), pd.to_numeric(df["expocast_median_mgkgday"], errors="coerce")):
        if len(ik14) >= 14 and pd.notna(val) and val > 0:
            lookup[ik14[:14].upper()] = float(val)
    logger.info("Loaded real EPA ExpoCast SEEM3 exposure for %d unique InChIKey-14.", len(lookup))
    return lookup


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    scan_dir = REPO_ROOT / "outputs" / "stage4_darkmatter_scan"
    amp_df = pd.read_csv(scan_dir / "stage3_amplification" / "tp_toxicity_amplification_scan.csv", low_memory=False)
    adme_df = pd.read_csv(scan_dir / "stage4_ivive" / "adme_parameters_for_httk.csv", low_memory=False)
    exp_lookup = load_expocast_lookup(REPO_ROOT / "data" / "raw" / "screening")

    # Tag parent_chemical_domain / is_pharma_ppcp if not already present
    if "is_pharma_ppcp" not in amp_df.columns:
        splits_csv = REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv"
        if splits_csv.exists():
            sdf = pd.read_csv(splits_csv, usecols=["inchikey14", "domain"], low_memory=False)
            dmap = dict(zip(sdf["inchikey14"].astype(str).str[:14].str.upper(), sdf["domain"].astype(str)))
            amp_df["parent_chemical_domain"] = (
                amp_df["parent_inchikey14"].astype(str).str[:14].str.upper().map(dmap).fillna("environmental_comptox")
            )
            amp_df["is_pharma_ppcp"] = amp_df["parent_chemical_domain"].isin(["drug", "dual"])

    # Focus real R httk Monte Carlo on all intrinsically toxicity-amplified pairs (parents + TPs)
    amp_only = amp_df[amp_df["is_toxicity_amplified"] == True].copy()
    logger.info("Preparing real R httk input for %d amplified pairs...", len(amp_only))

    parent_part = amp_only[["parent_inchikey14", "parent_pod_uM"]].rename(
        columns={"parent_inchikey14": "inchikey14", "parent_pod_uM": "robust_pod_uM"}
    )
    parent_part["tp_origin"] = "parent"
    tp_part = amp_only[["tp_inchikey14", "tp_pod_uM", "tp_origin"]].rename(
        columns={"tp_inchikey14": "inchikey14", "tp_pod_uM": "robust_pod_uM"}
    )
    # Deduplicate per inchikey14 keeping most sensitive POD
    mols = (
        pd.concat([parent_part, tp_part], ignore_index=True)
        .sort_values("robust_pod_uM", ascending=True)
        .drop_duplicates(subset=["inchikey14"])
    )
    httk_in = mols.merge(adme_df, on="inchikey14", how="inner")

    r_dir = scan_dir / "stage4_r_httk"
    r_dir.mkdir(parents=True, exist_ok=True)
    in_csv = r_dir / "httk_input.csv"
    out_csv = r_dir / "httk_ivive_output.csv"
    httk_in.to_csv(in_csv, index=False)

    rscript = "/usr/local/miniconda3/envs/r_httk/bin/Rscript"
    cmd = [rscript, str(REPO_ROOT / "src" / "stage4_ivive_ber" / "run_httk_ivive.R"), str(in_csv), str(out_csv)]
    logger.info("Invoking real EPA R httk: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)

    ber_df, summary = compute_split_route_ber_and_net_risk(
        amp_only,
        adme_df,
        output_dir=r_dir,
        httk_r_output_csv=out_csv,
        exposure_lookup=exp_lookup,
    )

    # Export Top 50 Net-Risk Watchlist & Figure 5 Wet-Lab Shortlists (All + Pure Industrial/Environmental)
    top50 = ber_df[ber_df["is_net_risk_amplified"] == True].head(50).copy()
    top50.to_csv(r_dir / "top50_net_risk_amplified_watchlist.csv", index=False, encoding="utf-8-sig")

    wetlab_dir = r_dir / "stage5_wetlab"
    shortlist_all = select_wetlab_shortlist(ber_df, output_dir=wetlab_dir, top_n=25, min_axes_in_ad=1)
    if "is_pharma_ppcp" in ber_df.columns:
        env_only = ber_df[ber_df["is_pharma_ppcp"] == False].copy()
        shortlist_env = select_wetlab_shortlist(env_only, output_dir=wetlab_dir / "industrial_env_only", top_n=20, min_axes_in_ad=1)
        summary["n_net_risk_pure_industrial_env"] = int(
            ber_df[(ber_df["is_net_risk_amplified"] == True) & (ber_df["is_pharma_ppcp"] == False)].shape[0]
        )
        summary["n_wetlab_industrial_env_shortlist"] = int(len(shortlist_env))

    httk_out = pd.read_csv(out_csv)
    summary["r_httk_coverage"] = {
        "n_molecules": int(len(httk_out)),
        "n_armitage_ok": int((httk_out["armitage_status"] == "ok").sum()),
        "n_aed_ok": int(httk_out["aed_p5_mgkgday"].notna().sum()),
        "n_cl_total_ok": int(httk_out["cl_total_Lhkg"].notna().sum()),
    }
    (r_dir / "net_risk_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ REAL R HTTK SPLIT-ROUTE BER SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
