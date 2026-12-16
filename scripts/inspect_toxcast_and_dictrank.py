"""Quick schema & assay coverage inspector for downloaded FDA DICTrank & EPA invitrodb v4.3 files."""

from __future__ import annotations

import re
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    print("=== 1. FDA DICTrank ===")
    dict_path = ROOT / "data" / "raw" / "dictrank" / "dictrank_dataset_508.xlsx"
    xl = pd.ExcelFile(dict_path)
    print("Sheets:", xl.sheet_names)
    for sh in xl.sheet_names:
        df = xl.parse(sh, nrows=5)
        print(f"  Sheet '{sh}' cols ({len(df.columns)}):", list(df.columns))
        print(df.head(2).to_string())

    print("\n=== 2. Cytotox v4.3 ===")
    cyto_path = ROOT / "data" / "raw" / "toxcast" / "cytotox_invitrodb_v4_3_AUG2025.xlsx"
    cyto = pd.read_excel(cyto_path, nrows=5)
    print("Cols:", list(cyto.columns))
    print(cyto.head(2).to_string())

    print("\n=== 3. Analytical QC v4.3 ===")
    qc_path = ROOT / "data" / "raw" / "toxcast" / "analytical_qc_invitrodb_v4_3_AUG2025.xlsx"
    qc = pd.read_excel(qc_path, nrows=5)
    print("Cols:", list(qc.columns))
    print(qc.head(2).to_string())

    print("\n=== 4. Assay Annotations v4.3 & Pattern Match Check ===")
    ann_path = ROOT / "data" / "raw" / "toxcast" / "assay_annotations_invitrodb_v4_3_AUG2025.xlsx"
    ann = pd.read_excel(ann_path)
    print("Total assays in v4.3:", len(ann), "| Cols:", list(ann.columns)[:15])

    aenm_col = "assay_component_endpoint_name" if "assay_component_endpoint_name" in ann.columns else ann.columns[0]
    all_aenm = ann[aenm_col].dropna().astype(str).unique().tolist()

    with open(ROOT / "configs" / "stage1_config.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    for axis, pats in cfg["toxcast"]["endpoint_assay_patterns"].items():
        rxs = [re.compile(p, re.IGNORECASE) for p in pats]
        matched = sorted([a for a in all_aenm if any(rx.search(a) for rx in rxs)])
        print(f"  Axis '{axis}': {len(matched)} matched assays -> sample: {matched[:6]}")

    # Also check zebrafish & cardiac assays in annotations so we don't miss real assay names!
    zf_all = sorted([a for a in all_aenm if any(k in a.lower() for k in ["zf", "zebra", "tanguay", "heart", "cardio", "pericard"])])
    print(f"\n  [Discovery] Zebrafish/Cardio-named assays ({len(zf_all)}): {zf_all[:25]}")

if __name__ == "__main__":
    main()
