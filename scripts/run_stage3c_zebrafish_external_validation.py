"""Stage 3C: External Live-Animal Validation on Oregon State University (Tanguay Lab / PNNL 2023)
104-PAH Embryonic Zebrafish Cardiac Edema (`EDEM`) Dataset + Expanded Zebrafish Benchmark.

1. Extracts concentration-response pericardial/yolk-sac edema (`EDEM`) incidence & potency (pEC25)
   from 19,968 real live zebrafish embryo wells across 104 alkylated/parent PAHs.
2. Resolves CASRN -> standardized SMILES via local NORMAN SusDat 2025 & EPA CompTox tables.
3. Evaluates ZERO-SHOT external live-animal prediction of our trained 5-Model Dual-Stream D-MPNN
   Ensemble (verifying which mechanistic axis — AhR, Vascular Endothelial, Mito MMP, Zebrafish —
   best predicts real in vivo PAH cardiac edema in live zebrafish embryos!).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage4_ivive_ber.scan_toxicity_amplification import predict_smiles_ensemble
from src.utils.chem_standardizer import ChemicalStandardizer

logger = logging.getLogger(__name__)
OUT_DIR = REPO_ROOT / "outputs" / "stage5_zebrafish_external"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_cas_to_smiles_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    bad = {"", "nan", "n/a", "na", "-", "none"}
    # 1. NORMAN SusDat 2025 (120k rows)
    sus = pd.read_csv(
        REPO_ROOT / "data" / "raw" / "新建文件夹" / "susdat_2025-06-03-092022.csv",
        usecols=["CAS_RN", "CAS_RN_Dashboard", "MS_Ready_SMILES", "SMILES", "Name"],
        low_memory=False,
    )
    for _, r in sus.iterrows():
        smi = str(r["MS_Ready_SMILES"]).strip()
        if smi.lower() in bad:
            smi = str(r["SMILES"]).strip()
        if smi.lower() in bad:
            continue
        for ccol in ("CAS_RN", "CAS_RN_Dashboard"):
            cas = str(r[ccol]).strip().replace("CAS_RN:", "").strip()
            if cas and cas.lower() not in bad and cas not in lookup:
                lookup[cas] = smi
        nm = str(r["Name"]).strip().lower()
        if nm and nm not in bad and f"name:{nm}" not in lookup:
            lookup[f"name:{nm}"] = smi

    # 2. CompTox ToxCast
    cmp = pd.read_csv(
        REPO_ROOT / "data" / "raw" / "toxcast" / "comptox_dtxsid_smiles.csv",
        usecols=["PREFERRED_NAME", "QSAR_READY_SMILES", "SMILES"],
        low_memory=False,
    )
    for _, r in cmp.iterrows():
        smi = str(r["QSAR_READY_SMILES"]).strip()
        if smi.lower() in bad:
            smi = str(r["SMILES"]).strip()
        if smi.lower() in bad:
            continue
        nm = str(r["PREFERRED_NAME"]).strip().lower()
        if nm and nm not in bad and f"name:{nm}" not in lookup:
            lookup[f"name:{nm}"] = smi
    return lookup


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    zf_dir = REPO_ROOT / "data" / "raw" / "zebrafish_tanguay"
    ids = pd.read_csv(zf_dir / "phase4_104pah_ids.csv")
    morph = pd.read_csv(zf_dir / "phase4_104pah_morph.csv")

    # Compute exact per-chemical EDEM (cardiac/pericardial edema) & MORT incidence curves
    edem = morph[morph["endpoint"] == "EDEM"].copy()
    edem["val_num"] = pd.to_numeric(edem["value"], errors="coerce")
    edem = edem.dropna(subset=["val_num"])

    chem_rows = []
    cas_map = build_cas_to_smiles_lookup()
    std = ChemicalStandardizer()

    for _, idr in ids.iterrows():
        cid = idr["chemical.id"]
        cas = str(idr["casrn"]).strip()
        cname = str(idr["chemical.name"]).strip()
        sub = edem[edem["chemical.id"] == cid]
        if len(sub) < 10:
            continue
        by_c = sub.groupby("conc")["val_num"].agg(["mean", "count"]).reset_index().sort_values("conc")
        ctrl_rate = float(by_c.loc[by_c["conc"] == 0, "mean"].iloc[0]) if (by_c["conc"] == 0).any() else 0.0
        treated = by_c[by_c["conc"] > 0]
        if len(treated) == 0:
            continue
        net_rates = np.maximum(treated["mean"].values - ctrl_rate, 0.0)
        max_edem = float(np.max(net_rates))
        active_edem = int(max_edem >= 0.25)  # Standard Tanguay >=25% net incidence over DMSO control
        # Lowest effective concentration (LOEC25) -> pEC25 potency
        hit_concs = treated.loc[net_rates >= 0.25, "conc"].values
        ec25_uM = float(hit_concs[0]) if len(hit_concs) > 0 else np.nan
        pec25 = float(6.0 - np.log10(ec25_uM)) if np.isfinite(ec25_uM) and ec25_uM > 0 else 3.5

        # Resolve SMILES via CAS or cleaned chemical name
        smi = cas_map.get(cas) or cas_map.get(f"name:{cname.lower()}") or cas_map.get(f"name:{cname.replace('_', ',').lower()}")
        if not smi:
            continue
        rec = std.standardize_one(smi)
        if rec.status != "ok" or not rec.canonical_smiles:
            continue

        chem_rows.append({
            "chemical_id": int(cid),
            "chemical_name": cname,
            "casrn": cas,
            "inchikey14": rec.inchikey14,
            "canonical_smiles": rec.canonical_smiles,
            "ctrl_edem_rate": round(ctrl_rate, 4),
            "max_net_edem_rate": round(max_edem, 4),
            "zebrafish_edem_active": active_edem,
            "edem_ec25_uM": round(ec25_uM, 4) if np.isfinite(ec25_uM) else np.nan,
            "edem_pec25": round(pec25, 4),
        })

    zdf = pd.DataFrame(chem_rows).drop_duplicates(subset=["inchikey14"]).reset_index(drop=True)
    # Check overlap with Stage 1 training set to verify strict zero-shot unseen compounds!
    s1 = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv", usecols=["inchikey14", "zebrafish_cardio_class"])
    seen_zf = set(s1.loc[s1["zebrafish_cardio_class"].notna(), "inchikey14"])
    zdf["unseen_by_zebrafish_head"] = ~zdf["inchikey14"].isin(seen_zf)
    logger.info(
        "Resolved %d / %d Tanguay 104-PAH live zebrafish chemicals (%d active EDEM, %d strictly unseen by zebrafish head!).",
        len(zdf), len(ids), int(zdf["zebrafish_edem_active"].sum()), int(zdf["unseen_by_zebrafish_head"].sum()),
    )

    # Run trained 5-Model Dual-Stream D-MPNN Ensemble predictions
    ckpts = sorted((REPO_ROOT / "outputs" / "stage3_dual_stream").glob("dual_stream_split_scaffold_m*.pt"))
    cp_json = REPO_ROOT / "outputs" / "stage3_dual_stream" / "conformal_calibration_split_scaffold.json"
    preds = predict_smiles_ensemble(
        zdf["canonical_smiles"].tolist(), checkpoint_paths=ckpts, conformal_json=cp_json, device_str="cpu"
    )
    merged = pd.concat([zdf, preds.drop(columns=["smiles"])], axis=1)
    merged.to_csv(OUT_DIR / "tanguay_104pah_external_validation.csv", index=False)

    # Evaluate Zero-Shot External Live-Animal AUROC & Spearman rho across mechanistic axes!
    eval_axes = [
        ("ahr_class_prob", "AhR Activation (L3)"),
        ("vascular_endothelial_class_prob", "Vascular BioMAP (L3)"),
        ("mito_mmp_class_prob", "Mito MMP (L2)"),
        ("er_stress_apoptosis_class_prob", "ER/Apoptosis (L2)"),
        ("ppar_lxr_fxr_class_prob", "PPAR/LXR/FXR (L3)"),
        ("zebrafish_cardio_class_prob", "Zebrafish Cardio (L4)"),
        ("robust_pod_pac50", "CardioExposome Robust POD"),
    ]
    # Also compute mechanistic multi-axis composite (AhR + Vascular + Mito mean rank/prob)
    merged["composite_pah_cardio_score"] = (
        merged["ahr_class_prob"] + merged["vascular_endothelial_class_prob"] + merged["mito_mmp_class_prob"]
    ) / 3.0
    eval_axes.append(("composite_pah_cardio_score", "Multi-Axis Composite (AhR+Vasc+Mito)"))

    summary = {
        "n_resolved_pahs": int(len(merged)),
        "n_unseen_pahs": int(merged["unseen_by_zebrafish_head"].sum()),
        "n_active_edem": int(merged["zebrafish_edem_active"].sum()),
        "all_pahs_metrics": {},
        "strictly_unseen_pahs_metrics": {},
    }
    for sub_key, sub_df in [("all_pahs_metrics", merged), ("strictly_unseen_pahs_metrics", merged[merged["unseen_by_zebrafish_head"]])]:
        y_bin = sub_df["zebrafish_edem_active"].values
        y_rate = sub_df["max_net_edem_rate"].values
        for col, pretty in eval_axes:
            if col not in sub_df.columns or len(np.unique(y_bin)) < 2:
                continue
            sc = sub_df[col].fillna(sub_df[col].median()).values
            auc = float(roc_auc_score(y_bin, sc))
            pr = float(average_precision_score(y_bin, sc))
            rho, pval = spearmanr(y_rate, sc)
            summary[sub_key][col] = {
                "label": pretty,
                "auroc": round(auc, 4),
                "prauc": round(pr, 4),
                "spearman_rho_vs_edem_rate": round(float(rho), 4),
                "spearman_p": float(f"{pval:.3e}"),
            }

    (OUT_DIR / "tanguay_external_zebrafish_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ EXTERNAL LIVE ZEBRAFISH (TANGUAY OSU 104-PAH) VALIDATION ================")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
