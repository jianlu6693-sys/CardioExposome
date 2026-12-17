"""Build CardioExposome v4.0 Stereochemistry-Preserving 19-Axis Master Dataset.

Key P1 upgrades over v3.1:
1. Cancels InChIKey-14 folding for all stereochemically resolved ChEMBL ion-channel & directional GPCR
   records (`herg`, `nav15`, `cav12`, `htr2b_valvulopathy`, `sympathomimetic_agonist`), aggregating
   by full 27-character stereochemical InChIKey instead of planar InChIKey-14.
2. Recovers true enantiomer/diastereomer "chiral activity cliffs" (same InChIKey-14, different full
   InChIKey, |delta pIC50| > 1.0 log10) that were previously collapsed or dropped as replicate conflicts!
3. Enforces STRICT zero-leakage group splitting: every stereoisomer inherits its parent planar
   Murcko scaffold & InChIKey-14 split assignment so no stereoisomer pair EVER straddles train/val/test.
4. Logs exact stereoisomer counts, chiral center prevalence, recovered chiral activity cliffs, and
   empirical per-axis right-censoring thresholds (in AC50 -> left-censoring bound c_i in pAC50)
   for Heteroscedastic Tobit Regression.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.chem_standardizer import ChemicalStandardizer


V4_LAYER_TAXONOMY = {
    "electrophysiology_calcium": ["herg", "nav15", "cav12", "ca_signaling"],
    "cardiomyocyte_function_stress": ["hipsc_cm_functional", "mito_mmp", "oxidative_stress", "er_stress_apoptosis"],
    "vascular_thrombosis_endocrine": [
        "vascular_endothelial",
        "thrombosis_coagulation",
        "vegfr_angiogenesis",
        "htr2b_valvulopathy",
        "inflammation_fibrosis",
        "ahr",
        "pparg_agonist",
        "thyroid_endocrine_cardiac",
        "sympathomimetic_agonist",
    ],
    "in_vivo_clinical": ["zebrafish_cardio", "dictrank"],
}

# Source-grounded censoring upper bounds in pAC50 (inactive means true pAC50 <= c_i, i.e., AC50 >= 10^(6-c_i) uM)
# ChEMBL receptor/channel assays: 10 uM threshold (pAC50 = 5.0)
# ToxCast / Tox21 assays: 100 uM upper screening concentration (pAC50 = 4.0)
# hiPSC-CM functional screen: 30 uM cutoff (pAC50 = 4.52 -> conservative c_i = 4.30)
AXIS_CENSOR_BOUNDS = {
    "herg": 5.0,
    "nav15": 5.0,
    "cav12": 5.0,
    "ca_signaling": 4.0,
    "hipsc_cm_functional": 4.3,
    "mito_mmp": 4.0,
    "oxidative_stress": 4.0,
    "er_stress_apoptosis": 4.3,
    "vascular_endothelial": 4.0,
    "thrombosis_coagulation": 4.0,
    "vegfr_angiogenesis": 4.0,
    "htr2b_valvulopathy": 5.0,
    "inflammation_fibrosis": 4.0,
    "ahr": 4.0,
    "pparg_agonist": 4.0,
    "thyroid_endocrine_cardiac": 4.0,
    "sympathomimetic_agonist": 5.0,
    "zebrafish_cardio": 4.0,
}


def count_chiral_centers(smi: str) -> Tuple[int, int]:
    """Return (total_chiral_centers, specified_chiral_centers)."""
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return 0, 0
    all_c = Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)
    spec_c = [c for c in all_c if c[1] in ("R", "S")]
    return len(all_c), len(spec_c)


def extract_chiral_chembl_records(std: ChemicalStandardizer) -> pd.DataFrame:
    """Extract full-stereochemistry ChEMBL records across herg, nav15, cav12, htr2b, sympathomimetic."""
    rows = []

    # 1. ChEMBL ion channels (herg, nav15, cav12)
    for ax, fname in [
        ("herg", "chembl_herg.csv"),
        ("nav15", "chembl_nav15.csv"),
        ("cav12", "chembl_cav12.csv"),
    ]:
        p = REPO_ROOT / "data" / "raw" / "chembl" / fname
        if not p.exists():
            continue
        df = pd.read_csv(p, low_memory=False)
        for _, r in df.iterrows():
            smi = r.get("raw_smiles")
            val = r.get("value")
            if pd.isna(smi) or pd.isna(val):
                continue
            val_f = float(val)
            # In chembl_herg/nav15/cav12, value is pIC50; active >= 5.0 (IC50 <= 10 uM)
            if not (2.0 <= val_f <= 12.0):
                continue
            cls = 1 if val_f >= 5.0 else 0
            rows.append({
                "raw_smiles": str(smi),
                "compound_name": str(r.get("compound_name", "") or ""),
                "axis": ax,
                "class_label": cls,
                "pac50": val_f if cls == 1 else np.nan,
                "raw_pac50_all": val_f,
                "source_db": f"chembl_{ax}",
            })

    # 2. ChEMBL v3 directional GPCRs (htr2b_valvulopathy, sympathomimetic_agonist)
    p_dir = REPO_ROOT / "data" / "raw" / "chembl_v3_directional" / "chembl_v3_directional_all.csv"
    if p_dir.exists():
        df_dir = pd.read_csv(p_dir, low_memory=False)
        for _, r in df_dir.iterrows():
            smi = r.get("raw_smiles")
            ax = str(r.get("axis", ""))
            cls = r.get("class_label")
            if pd.isna(smi) or pd.isna(cls) or ax not in ("htr2b_valvulopathy", "sympathomimetic_agonist"):
                continue
            pac = r.get("pac50")
            pac_f = float(pac) if pd.notna(pac) else np.nan
            rows.append({
                "raw_smiles": str(smi),
                "compound_name": str(r.get("compound_name", "") or ""),
                "axis": ax,
                "class_label": int(cls),
                "pac50": pac_f if int(cls) == 1 else np.nan,
                "raw_pac50_all": pac_f,
                "source_db": "chembl_v3_directional",
            })

    raw_df = pd.DataFrame(rows)
    print(f"Loaded {len(raw_df):,} raw stereochemical ChEMBL records across 5 chiral receptor/channel axes.", flush=True)

    # Standardize preserving full stereochemistry
    uniq_smi = raw_df["raw_smiles"].unique().tolist()
    cache = {}
    for smi in uniq_smi:
        res = std.standardize_one(smi)
        if res.status == "ok" and not res.has_metal and not res.is_mixture and res.inchikey:
            cache[smi] = res

    raw_df["std"] = raw_df["raw_smiles"].map(cache)
    raw_df = raw_df[raw_df["std"].notna()].copy()
    raw_df["inchikey"] = raw_df["std"].apply(lambda r: r.inchikey)
    raw_df["inchikey14"] = raw_df["std"].apply(lambda r: r.inchikey14)
    raw_df["canonical_smiles"] = raw_df["std"].apply(lambda r: r.canonical_smiles)
    raw_df["flat_smiles"] = raw_df["std"].apply(lambda r: r.flat_smiles)
    raw_df["murcko_scaffold"] = raw_df["std"].apply(lambda r: r.murcko_scaffold)
    raw_df["mw"] = raw_df["std"].apply(lambda r: r.mw)
    raw_df["logp"] = raw_df["std"].apply(lambda r: r.logp)
    raw_df["tpsa"] = raw_df["std"].apply(lambda r: r.tpsa)
    return raw_df


def main() -> None:
    print("=== Building CardioExposome v4.0 Stereochemistry-Preserving 19-Axis Dataset ===", flush=True)
    v3_path = REPO_ROOT / "data" / "processed" / "cardiotox_v3_19axis_splits.csv"
    v3 = pd.read_csv(v3_path, low_memory=False)
    print(f"Loaded v3.1 base table: {len(v3):,} planar InChIKey-14 compounds.", flush=True)

    std = ChemicalStandardizer(keep_stereochemistry=True, exclude_metals_from_qsar=True, exclude_mixtures=True)
    raw_ch = extract_chiral_chembl_records(std)

    # Aggregate by FULL 27-char stereochemical InChIKey per axis
    agg_rows = []
    within_iso_discord = 0
    for (ik_full, ax), grp in raw_ch.groupby(["inchikey", "axis"]):
        ik14 = grp["inchikey14"].iloc[0]
        smi = grp["canonical_smiles"].iloc[0]
        vals_cls = grp["class_label"].values
        vals_pac = grp["pac50"].dropna().values
        vals_all = grp["raw_pac50_all"].dropna().values

        if ax in ("htr2b_valvulopathy", "sympathomimetic_agonist"):
            n1 = int((vals_cls == 1).sum())
            n0 = int((vals_cls == 0).sum())
            if n1 > 0 and n0 > 0:
                if n1 == n0:
                    continue
                c_val = 1 if n1 > n0 else 0
            else:
                c_val = 1 if n1 > 0 else 0
            p_val = np.nan
            if c_val == 1 and len(vals_pac) > 0:
                if len(vals_pac) >= 2 and (float(np.max(vals_pac) - np.min(vals_pac)) > 1.0):
                    within_iso_discord += 1
                    p_val = float(np.median(vals_pac))
                else:
                    p_val = float(np.max(vals_pac))
        else:
            # Ion channels: aggregate by median if replicates agree within 1.0 log10
            if len(vals_all) == 0:
                continue
            if len(vals_all) >= 2 and (float(np.max(vals_all) - np.min(vals_all)) > 1.0):
                within_iso_discord += 1
                # Use median for robust stereoisomer potency if true same-stereoisomer assay variance
                p_med = float(np.median(vals_all))
                c_val = 1 if p_med >= 5.0 else 0
                p_val = p_med if c_val == 1 else np.nan
            else:
                p_med = float(np.median(vals_all))
                c_val = 1 if p_med >= 5.0 else 0
                p_val = p_med if c_val == 1 else np.nan

        agg_rows.append({
            "inchikey": ik_full,
            "inchikey14": ik14,
            "canonical_smiles": smi,
            "flat_smiles": grp["flat_smiles"].iloc[0],
            "murcko_scaffold": grp["murcko_scaffold"].iloc[0],
            "compound_name": grp["compound_name"].iloc[0],
            "mw": grp["mw"].iloc[0],
            "logp": grp["logp"].iloc[0],
            "tpsa": grp["tpsa"].iloc[0],
            "axis": ax,
            "class_label": float(c_val),
            "pac50": p_val,
            "raw_pac50_med": float(np.median(vals_all)) if len(vals_all) > 0 else np.nan,
        })

    iso_df = pd.DataFrame(agg_rows)
    print(f"Aggregated {len(iso_df):,} unique (full-InChIKey, axis) records (within-stereoisomer replicate spreads >1.0: {within_iso_discord}).", flush=True)

    # Quantify recovered stereoisomer pairs and chiral activity cliffs!
    chiral_cliff_records = []
    multi_iso_ik14s = set()
    for (ik14, ax), grp in iso_df.groupby(["inchikey14", "axis"]):
        if grp["inchikey"].nunique() < 2:
            continue
        multi_iso_ik14s.add(ik14)
        pvals = grp["raw_pac50_med"].dropna().values
        cvals = grp["class_label"].dropna().values
        cls_flip = (len(set(cvals)) > 1)
        delta_p = float(np.max(pvals) - np.min(pvals)) if len(pvals) >= 2 else 0.0
        if cls_flip or delta_p >= 0.5:
            chiral_cliff_records.append({
                "inchikey14": ik14,
                "axis": ax,
                "n_stereoisomers": int(grp["inchikey"].nunique()),
                "class_flip": bool(cls_flip),
                "delta_pac50": round(delta_p, 4),
                "is_cliff_gt_1log": bool(delta_p >= 1.0),
                "compound_names": " | ".join(sorted(set(str(x) for x in grp["compound_name"].dropna() if str(x))))[:120],
            })

    cliff_df = pd.DataFrame(chiral_cliff_records)
    n_multi_pairs = len(multi_iso_ik14s)
    n_cliffs_1log = int(cliff_df["is_cliff_gt_1log"].sum()) if len(cliff_df) else 0
    n_cls_flips = int(cliff_df["class_flip"].sum()) if len(cliff_df) else 0
    print(f"Discovered {n_multi_pairs:,} multi-stereoisomer InChIKey-14 families | "
          f"Class-flip stereoisomer pairs: {n_cls_flips:,} | "
          f"Chiral activity cliffs (|delta pAC50| >= 1.0 log10): {n_cliffs_1log:,}", flush=True)

    # Expand v3 base table so EVERY distinct stereoisomer in ChEMBL/directional gets its own row
    # while inheriting the EXACT planar Murcko scaffold & InChIKey-14 splits!
    v3_by_ik14 = v3.set_index("inchikey14", drop=False)
    iso_by_ik14 = {ik14: g for ik14, g in iso_df.groupby("inchikey14")}

    axis_reg_col = {
        "herg": "herg_pic50",
        "nav15": "nav15_pic50",
        "cav12": "cav12_pic50",
        "htr2b_valvulopathy": "htr2b_valvulopathy_pac50",
        "sympathomimetic_agonist": "sympathomimetic_agonist_pac50",
    }

    expanded_rows = []
    n_added_stereoisomers = 0
    n_updated_existing = 0

    for idx, base_row in v3.iterrows():
        ik14 = str(base_row["inchikey14"])
        if ik14 not in iso_by_ik14:
            expanded_rows.append(base_row.to_dict())
            continue

        sub = iso_by_ik14[ik14]
        uniq_iks = sub["inchikey"].unique().tolist()
        if len(uniq_iks) == 1:
            # Single stereoisomer: update its canonical_smiles / full inchikey & exact chiral labels
            ik_full = uniq_iks[0]
            g1 = sub[sub["inchikey"] == ik_full]
            rd = base_row.to_dict()
            # Keep stereochemical SMILES if it has chiral specification and base didn't
            smi_new = g1["canonical_smiles"].iloc[0]
            if "@" in str(smi_new) and "@" not in str(rd.get("canonical_smiles", "")):
                rd["canonical_smiles"] = smi_new
                rd["inchikey"] = ik_full
                n_updated_existing += 1
            for _, ir in g1.iterrows():
                ax = ir["axis"]
                rd[f"{ax}_class"] = ir["class_label"]
                rd[axis_reg_col[ax]] = ir["pac50"]
            expanded_rows.append(rd)
        else:
            # Multiple distinct stereoisomers for this InChIKey-14 -> emit one row per stereoisomer!
            # Non-ChEMBL ToxCast/Zebrafish/DICTrank labels (which lack stereo differentiation) remain on
            # the primary stereoisomer only, OR are preserved without inflating ToxCast test counts:
            # CRITICAL INTEGRITY RULE: Do NOT duplicate non-chiral ToxCast/DICTrank/Zebrafish labels across
            # synthetic extra stereoisomer rows (that would double-count ToxCast test samples!).
            # Only put ChEMBL stereoisomer-resolved axis labels on the newly spawned extra stereoisomer rows!
            chiral_axes_cols = set()
            for ax, rcol in axis_reg_col.items():
                chiral_axes_cols.add(f"{ax}_class")
                chiral_axes_cols.add(rcol)

            all_19_axes = [a for lst in V4_LAYER_TAXONOMY.values() for a in lst]
            non_chiral_label_cols = []
            for ax in all_19_axes:
                if ax not in axis_reg_col:
                    non_chiral_label_cols.append(f"{ax}_class")
                    if f"{ax}_pac50" in v3.columns:
                        non_chiral_label_cols.append(f"{ax}_pac50")
                    if f"{ax}_pic50" in v3.columns:
                        non_chiral_label_cols.append(f"{ax}_pic50")

            # Order so primary row matches base_row's existing full inchikey if present
            base_ik = str(base_row.get("inchikey", ""))
            uniq_iks_sorted = sorted(uniq_iks, key=lambda x: (0 if x == base_ik else 1, x))

            for k, ik_full in enumerate(uniq_iks_sorted):
                g_iso = sub[sub["inchikey"] == ik_full]
                rd = base_row.to_dict()
                rd["inchikey"] = ik_full
                rd["canonical_smiles"] = g_iso["canonical_smiles"].iloc[0]
                if k > 0:
                    # Extra stereoisomer row: clear non-chiral labels so ToxCast/hiPSC/Zebrafish/DICTrank
                    # sample counts & test sets remain 100% identical and uninflated!
                    for col in non_chiral_label_cols:
                        rd[col] = np.nan
                    for col in chiral_axes_cols:
                        rd[col] = np.nan
                    n_added_stereoisomers += 1
                else:
                    # Primary row: clear chiral axes present in sub before re-populating exact isomer labels
                    for ax in sub["axis"].unique():
                        rd[f"{ax}_class"] = np.nan
                        rd[axis_reg_col[ax]] = np.nan

                for _, ir in g_iso.iterrows():
                    ax = ir["axis"]
                    rd[f"{ax}_class"] = ir["class_label"]
                    rd[axis_reg_col[ax]] = ir["pac50"]
                expanded_rows.append(rd)

    v4 = pd.DataFrame(expanded_rows)

    # Deduplicate by exact full 27-char inchikey just in case
    v4 = v4.drop_duplicates(subset=["inchikey"], keep="first").reset_index(drop=True)

    # Add chiral metadata columns
    ch_tot, ch_spec = [], []
    for smi in v4["canonical_smiles"]:
        t, s = count_chiral_centers(smi)
        ch_tot.append(t)
        ch_spec.append(s)
    v4["n_chiral_centers"] = ch_tot
    v4["n_specified_chiral"] = ch_spec
    v4["has_stereo_specified"] = (v4["n_specified_chiral"] > 0) | v4["canonical_smiles"].astype(str).str.contains(r"/|\\", regex=True)

    # STRICT ZERO-LEAKAGE ASSERTIONS (both Murcko scaffold AND planar InChIKey-14!)
    tr_ik14 = set(v4.loc[v4["split_scaffold"] == "train", "inchikey14"].dropna())
    va_ik14 = set(v4.loc[v4["split_scaffold"] == "val", "inchikey14"].dropna())
    te_ik14 = set(v4.loc[v4["split_scaffold"] == "test", "inchikey14"].dropna())
    assert len(tr_ik14 & te_ik14) == 0, f"InChIKey-14 train/test leak: {len(tr_ik14 & te_ik14)}"
    assert len(va_ik14 & te_ik14) == 0, f"InChIKey-14 val/test leak: {len(va_ik14 & te_ik14)}"
    assert len(tr_ik14 & va_ik14) == 0, f"InChIKey-14 train/val leak: {len(tr_ik14 & va_ik14)}"

    tr_sc = set(v4.loc[v4["split_scaffold"] == "train", "murcko_scaffold"].dropna()) - {""}
    va_sc = set(v4.loc[v4["split_scaffold"] == "val", "murcko_scaffold"].dropna()) - {""}
    te_sc = set(v4.loc[v4["split_scaffold"] == "test", "murcko_scaffold"].dropna()) - {""}
    assert len(tr_sc & te_sc) == 0 and len(va_sc & te_sc) == 0 and len(tr_sc & va_sc) == 0, "Murcko scaffold leakage!"

    # Also verify OOD split zero InChIKey-14 leakage
    ood_tr = set(v4.loc[v4["split_drug_to_env_ood"] == "train", "inchikey14"].dropna())
    ood_te = set(v4.loc[v4["split_drug_to_env_ood"] == "test", "inchikey14"].dropna())
    assert len(ood_tr & ood_te) == 0, f"OOD InChIKey-14 leak: {len(ood_tr & ood_te)}"

    out_csv = REPO_ROOT / "data" / "processed" / "cardiotox_v4_chiral_19axis_splits.csv"
    v4.to_csv(out_csv, index=False)

    out_cliffs = REPO_ROOT / "data" / "processed" / "v4_chiral_activity_cliffs.csv"
    cliff_df.to_csv(out_cliffs, index=False)

    # Audit every axis's exact counts & empirical min active pAC50 vs. censoring bound c_i
    all_19_axes = [a for lst in V4_LAYER_TAXONOMY.values() for a in lst]
    axis_audit = []
    print("\n================ CARDIOEXPOSOME v4.0 CHIRAL 19-AXIS AUDIT ================", flush=True)
    for layer, axes in V4_LAYER_TAXONOMY.items():
        for ax in axes:
            cc = f"{ax}_class"
            rc = f"{ax}_pic50" if f"{ax}_pic50" in v4.columns else (f"{ax}_pac50" if f"{ax}_pac50" in v4.columns else None)
            s_c = v4[cc].dropna()
            te_c = v4.loc[v4["split_scaffold"] == "test", cc].dropna()
            n_reg = int(v4[rc].notna().sum()) if rc else 0
            min_act = float(v4[rc].min()) if (rc and n_reg > 0) else np.nan
            c_bound = AXIS_CENSOR_BOUNDS.get(ax, np.nan)
            print(
                f"  {ax:26s} | N={len(s_c):6,d} (Pos={int((s_c==1).sum()):5,d}) | "
                f"Test={len(te_c):4d} (Pos={int((te_c==1).sum()):3d}) | "
                f"Reg={n_reg:5,d} | min_act={min_act:4.2f} | c_i={c_bound}"
            )
            axis_audit.append({
                "layer": layer,
                "axis": ax,
                "n_total": int(len(s_c)),
                "n_pos": int((s_c == 1).sum()),
                "test_n": int(len(te_c)),
                "test_pos": int((te_c == 1).sum()),
                "n_reg": n_reg,
                "min_active_pac50": round(min_act, 4) if pd.notna(min_act) else None,
                "censor_bound_c_i": c_bound if pd.notna(c_bound) else None,
            })

    summary = {
        "n_compounds_v3_planar": int(len(v3)),
        "n_compounds_v4_chiral": int(len(v4)),
        "n_added_stereoisomers": int(n_added_stereoisomers),
        "n_updated_existing_stereo_smiles": int(n_updated_existing),
        "n_chiral_center_molecules": int((v4["n_chiral_centers"] > 0).sum()),
        "pct_chiral_center_molecules": round(100.0 * (v4["n_chiral_centers"] > 0).mean(), 2),
        "n_stereo_specified_molecules": int(v4["has_stereo_specified"].sum()),
        "n_multi_stereoisomer_families": int(n_multi_pairs),
        "n_chiral_class_flip_pairs": int(n_cls_flips),
        "n_chiral_activity_cliffs_ge_1log": int(n_cliffs_1log),
        "zero_scaffold_and_ik14_leakage_verified": True,
        "axis_censor_bounds": AXIS_CENSOR_BOUNDS,
        "axis_audit": axis_audit,
    }
    out_meta = REPO_ROOT / "data" / "processed" / "cardiotox_v4_chiral_summary.json"
    out_meta.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_csv} ({len(v4):,} stereochemically resolved molecules; +{n_added_stereoisomers:,} extra stereoisomers; ZERO scaffold/IK14 leakage)!", flush=True)


if __name__ == "__main__":
    main()
