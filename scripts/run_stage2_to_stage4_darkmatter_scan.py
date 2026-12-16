"""End-to-End Stage 2 -> Stage 3 GPU Inference -> Stage 4 Split-Route IVIVE/BER -> Stage 5 Wet-Lab Shortlist.

Runs directly on the 8,311 real EPA CompTox environmental parents (with official OPERA physchem)
using the trained RTX 4090 Dual-Stream D-MPNN 5-Model Ensemble + Split Conformal calibration:
  1. Generates curated 1-step (and targeted 2-step oxidation) Environmental & Human Hepatic TPs.
  2. Collides generated TPs via InChIKey-14 against EPA CompTox registered chemicals + any local
     NORMAN/Blood Exposome/MassBank files in `data/raw/screening/`.
  3. Runs GPU Dual-Stream 5-Ensemble inference + probability-gated Conformal Robust POD + delta-pAC50 scan.
  4. Prepares ADME table (incorporating CompTox OPERA predictions) + runs Split-Route IVIVE & BER
     (Track A oral for environmental TPs vs Track B hepatic steady-state mass-balance for hepatic metabolites).
  5. Outputs the Global Net-Risk-Amplified Watchlist (Top 50) & Figure 5 Wet-Lab Candidate Shortlist (Top 15).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage2_tp_darkmatter.collide_hrms_evidence import collide_tps_with_hrms_libraries
from src.stage2_tp_darkmatter.generate_tps import generate_curated_tps
from src.stage4_ivive_ber.compute_net_risk_amplification import compute_split_route_ber_and_net_risk
from src.stage4_ivive_ber.predict_adme_opera import prepare_adme_table
from src.stage4_ivive_ber.scan_toxicity_amplification import scan_parent_tp_amplification
from src.stage5_validation.select_wetlab_pairs import select_wetlab_shortlist
from src.utils.chem_standardizer import ChemicalStandardizer

logger = logging.getLogger(__name__)


def load_comptox_parents(comptox_csv: Path) -> tuple[pd.DataFrame, set]:
    df = pd.read_csv(comptox_csv, low_memory=False)
    bad = {"", "nan", "n/a", "na", "-", "none"}
    std = ChemicalStandardizer()

    rows = []
    seen_ik14 = set()
    for _, r in df.iterrows():
        dtx = str(r.get("DTXSID", "")).strip()
        if not dtx.startswith("DTXSID"):
            continue
        s_qsar = str(r.get("QSAR_READY_SMILES", "")).strip()
        s_raw = str(r.get("SMILES", "")).strip()
        smi = s_qsar if s_qsar.lower() not in bad else (s_raw if s_raw.lower() not in bad else "")
        if not smi:
            continue
        rec = std.standardize_one(smi)
        if rec.status != "ok" or not rec.inchikey14 or rec.inchikey14 in seen_ik14:
            continue
        seen_ik14.add(rec.inchikey14)
        rows.append(
            {
                "dtxsid": dtx,
                "compound_name": str(r.get("PREFERRED_NAME", dtx)).strip(),
                "inchikey14": rec.inchikey14,
                "canonical_smiles": rec.canonical_smiles,
                "is_high_freq": True,  # ToxCast environmental inventory represents high-priority environmental chemicals
            }
        )
    parents_df = pd.DataFrame(rows)
    logger.info("Loaded %d unique standardized EPA CompTox environmental parents.", len(parents_df))
    return parents_df, seen_ik14


def load_expocast_lookup(reference_dir: Path) -> dict[str, float]:
    """Load real EPA ExpoCast SEEM3 median human exposure (mg/kg-bw/day) keyed by InChIKey-14."""
    p = reference_dir / "expocast_seem3_clean.csv"
    if not p.exists():
        logger.warning("No expocast_seem3_clean.csv found in %s; using default fallback exposure.", reference_dir)
        return {}
    df = pd.read_csv(p, low_memory=False)
    lookup = {}
    for ik14, val in zip(df["inchikey14"].astype(str), pd.to_numeric(df["expocast_median_mgkgday"], errors="coerce")):
        if len(ik14) >= 14 and pd.notna(val) and val > 0:
            lookup[ik14[:14].upper()] = float(val)
    logger.info("Loaded real EPA ExpoCast SEEM3 median exposure for %d unique InChIKey-14.", len(lookup))
    return lookup


def load_domain_lookup(splits_csv: Path) -> dict[str, str]:
    """Map InChIKey-14 -> domain ('drug', 'dual', 'environmental') from Stage 1 golden dataset."""
    if not splits_csv.exists():
        return {}
    df = pd.read_csv(splits_csv, usecols=["inchikey14", "domain"], low_memory=False)
    return dict(zip(df["inchikey14"].astype(str).str[:14].str.upper(), df["domain"].astype(str)))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run full Stage 2 -> Stage 4 -> Stage 5 dark-matter scan.")
    parser.add_argument("--comptox-csv", type=Path, default=REPO_ROOT / "data" / "raw" / "toxcast" / "comptox_dtxsid_smiles.csv")
    parser.add_argument("--gnn-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_dual_stream")
    parser.add_argument("--split", type=str, default="split_scaffold")
    parser.add_argument("--reference-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "screening")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "stage4_darkmatter_scan")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max-parents", type=int, default=None, help="Optional cap for quick test.")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & standardize real EPA CompTox parents
    parents_df, comptox_ik14_set = load_comptox_parents(args.comptox_csv)
    if args.max_parents is not None:
        parents_df = parents_df.head(args.max_parents).copy()

    # 2. Generate 1-step & targeted 2-step Environmental + Human Hepatic TPs
    tp_df = generate_curated_tps(
        parents_df,
        smiles_col="canonical_smiles",
        name_col="compound_name",
        high_freq_col="is_high_freq",
        enable_targeted_step2=True,
        max_products_per_rule=2,
    )

    # 3. Collide generated TPs by InChIKey-14 against EPA CompTox registered inventory + any NORMAN/MassBank files
    tp_collided, coll_summary = collide_tps_with_hrms_libraries(
        tp_df,
        reference_dir=args.reference_dir,
        output_dir=out_dir / "stage2_tps",
        in_memory_references={"epa_comptox_toxcast_registered": comptox_ik14_set},
    )

    # 4. Run RTX 4090 Dual-Stream D-MPNN 5-Ensemble Inference + Probability-Gated Conformal Robust POD + delta-pAC50
    ckpts = sorted(args.gnn_dir.glob(f"dual_stream_{args.split}_m*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints matching dual_stream_{args.split}_m*.pt in {args.gnn_dir}")
    cp_json = args.gnn_dir / f"conformal_calibration_{args.split}.json"

    amp_df, amp_summary = scan_parent_tp_amplification(
        tp_collided,
        checkpoint_paths=ckpts,
        conformal_json=cp_json,
        output_dir=out_dir / "stage3_amplification",
        delta_threshold=1.0,
        max_ad_width_log10=2.5,
        device_str=args.device,
    )

    # 5. Prepare ADME table (incorporating CompTox OPERA physchem) + Split-Route IVIVE & Net Risk BER
    unique_mols = pd.concat(
        [
            amp_df[["parent_inchikey14", "parent_smiles"]].rename(columns={"parent_inchikey14": "inchikey14", "parent_smiles": "smiles"}),
            amp_df[["tp_inchikey14", "tp_smiles"]].rename(columns={"tp_inchikey14": "inchikey14", "tp_smiles": "smiles"}),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["inchikey14"])

    adme_df = prepare_adme_table(
        unique_mols,
        smiles_col="smiles",
        ik14_col="inchikey14",
        comptox_opera_csv=args.comptox_csv,
        output_dir=out_dir / "stage4_ivive",
    )

    exp_lookup = load_expocast_lookup(args.reference_dir)
    domain_lookup = load_domain_lookup(REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv")
    if domain_lookup:
        amp_df["parent_chemical_domain"] = (
            amp_df["parent_inchikey14"].astype(str).str[:14].str.upper().map(domain_lookup).fillna("environmental_comptox")
        )
        amp_df["is_pharma_ppcp"] = amp_df["parent_chemical_domain"].isin(["drug", "dual"])
        amp_df.to_csv(out_dir / "stage3_amplification" / "tp_toxicity_amplification_scan.csv", index=False)

    ber_df, ber_summary = compute_split_route_ber_and_net_risk(
        amp_df,
        adme_df,
        output_dir=out_dir / "stage4_ivive",
        exposure_lookup=exp_lookup,
    )

    # 6. Export Top 50 Net-Risk Watchlist & Top 15 Figure 5 Wet-Lab Candidates
    top50 = ber_df[ber_df["is_net_risk_amplified"]].head(50).copy()
    top50.to_csv(out_dir / "top50_net_risk_amplified_watchlist.csv", index=False, encoding="utf-8-sig")

    shortlist = select_wetlab_shortlist(ber_df, output_dir=out_dir / "stage5_wetlab", top_n=15, min_axes_in_ad=1)

    master_summary = {
        "n_comptox_parents": int(len(parents_df)),
        "stage2_tp_collision": coll_summary,
        "stage3_toxicity_amplification": amp_summary,
        "stage4_split_route_ber": ber_summary,
        "n_top50_watchlist": int(len(top50)),
        "n_wetlab_shortlist": int(len(shortlist)),
    }
    (out_dir / "darkmatter_master_summary.json").write_text(
        json.dumps(master_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n================ DARK-MATTER SCAN MASTER SUMMARY ================")
    print(json.dumps(master_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
