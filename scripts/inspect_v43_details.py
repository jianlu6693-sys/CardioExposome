"""Inspect exact zebrafish/cardio assay names and Analytical QC value distributions in invitrodb v4.3."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ann = pd.read_excel(ROOT / "data" / "raw" / "toxcast" / "assay_annotations_invitrodb_v4_3_AUG2025.xlsx")
aenm_col = "assay_component_endpoint_name" if "assay_component_endpoint_name" in ann.columns else ann.columns[0]
all_aenm = sorted(ann[aenm_col].dropna().astype(str).unique().tolist())

print("=== All Zebrafish / Cardio / Vascular / Heart / BioMAP BSK assays ===")
zf = [a for a in all_aenm if any(k in a.lower() for k in ["tanguay", "padilla", "cardio", "heart", "acea_ar", "pe_legacy", "yse_legacy"])]
print(f"ZF/Cardio ({len(zf)}):")
for x in zf:
    print(" ", x)

bsk = [a for a in all_aenm if a.startswith("BSK_3C_") or a.startswith("BSK_4H_") or a.startswith("BSK_CASM3C_")]
print(f"\nBioMAP Vascular/CASM3C ({len(bsk)}):")
for x in bsk[:35]:
    print(" ", x)

print("\n=== Analytical QC value counts ===")
qc = pd.read_excel(ROOT / "data" / "raw" / "toxcast" / "analytical_qc_invitrodb_v4_3_AUG2025.xlsx")
for col in ["qc_level", "pass_or_caution", "t0", "t4", "stability_call"]:
    if col in qc.columns:
        print(f"  {col}:", qc[col].value_counts(dropna=False).head(10).to_dict())

print("\n=== DICTrank DICT _ Concern value counts ===")
dr = pd.read_excel(ROOT / "data" / "raw" / "dictrank" / "dictrank_dataset_508.xlsx")
print("Total rows:", len(dr))
for col in ["DICT _ Concern", "DIC Severity Level"]:
    if col in dr.columns:
        print(f"  {col}:", dr[col].value_counts(dropna=False).to_dict())
