"""Unit tests verifying Stage 1 chemical standardization, conflict resolution, and zero leakage."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1_data.build_splits import build_anti_leakage_splits
from src.stage1_data.download_sources import build_demo_dataset, load_local_toxcast_files
from src.stage1_data.harmonize_and_clean import harmonize_and_clean
from src.utils.chem_standardizer import ChemicalStandardizer


def test_standardizer_salts_pfas_and_metals() -> None:
    std = ChemicalStandardizer()

    # Salt stripping: Astemizole HCl and freebase must share inchikey14
    r_free = std.standardize_one("COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1")
    r_hcl = std.standardize_one("COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1.Cl")
    assert r_free.status == "ok" and r_hcl.status == "ok"
    assert r_free.inchikey14 == r_hcl.inchikey14

    # PFAS candidate flagging
    r_pfoa = std.standardize_one("O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")
    assert r_pfoa.status == "ok"
    assert r_pfoa.is_pfas_candidate is True
    assert r_pfoa.murcko_scaffold.startswith("ACYCLIC::")

    # Metal / organometallic separation
    r_cd = std.standardize_one("[Cd+2].[Cl-].[Cl-]")
    assert r_cd.status == "inorganic"
    r_tbt = std.standardize_one("CCCC[Sn](CCCC)(CCCC)O")
    assert r_tbt.status == "organometallic_or_metal"
    assert r_tbt.has_metal is True


def test_end_to_end_demo_harmonization_and_zero_leakage(tmp_path: Path) -> None:
    with open(REPO_ROOT / "configs" / "stage1_config.yaml", "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    long_df = build_demo_dataset()
    master_df, multitask_df, summary = harmonize_and_clean(long_df, config, tmp_path)

    # Aspirin conflict between chembl_curated (authority 90, inactive) and sider (authority 50, active)
    # must resolve in favor of chembl_curated (0.0) and be logged.
    aspirin_row = multitask_df[multitask_df["compound_name"].str.contains("Aspirin", na=False)].iloc[0]
    assert aspirin_row["herg_class"] == 0.0
    assert summary["n_conflicts_logged"] >= 1
    assert summary["n_pfas_candidates"] == 2  # PFOA & PFOS
    assert (tmp_path / "organometallic_registry.parquet").exists() or (
        tmp_path / "organometallic_registry.csv"
    ).exists()

    # Confirm multi-assay axis aggregation (Benzo[a]pyrene has BSK_3C_VCAM1=12uM & BSK_CASM3C_uPAR=0.8uM;
    # under "most_sensitive" mode it must retain pAC50 for 0.8uM (~6.097) without flagging an intra-assay conflict).
    bap_row = multitask_df[multitask_df["compound_name"] == "Benzo_a_pyrene"].iloc[0]
    assert abs(bap_row["vascular_endothelial_pac50"] - 6.09691) < 1e-3

    # Confirm ChEMBL multi-target aggregation into `neurohumoral` axis (Propranolol ADRB1=5nM, ADRB2=2nM -> max pIC50 ~8.699)
    prop_row = multitask_df[multitask_df["compound_name"] == "Propranolol"].iloc[0]
    assert abs(prop_row["neurohumoral_pic50"] - 8.69897) < 1e-3

    splits_df, audit = build_anti_leakage_splits(multitask_df, config, tmp_path)
    assert audit["internal_scaffold_split"]["leakage_passed"] is True
    assert audit["drug_to_env_ood_split"]["leakage_passed"] is True

    # Confirm Drug->Env OOD split strictly trains on drugs and tests on environmental chemicals
    ood_train_domains = set(splits_df.loc[splits_df["split_drug_to_env_ood"] == "train", "domain"])
    ood_test_domains = set(splits_df.loc[splits_df["split_drug_to_env_ood"] == "test", "domain"])
    assert ood_train_domains == {"drug"}
    assert ood_test_domains == {"environmental"}


def test_toxcast_cytotoxicity_burst_filter(tmp_path: Path) -> None:
    import pandas as pd

    with open(REPO_ROOT / "configs" / "stage1_config.yaml", "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    tox_dir = tmp_path / "toxcast"
    tox_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            # Non-specific cytotoxicity burst hit (zscore=1.2 < 3.0) on vascular_endothelial -> must be demoted to 0 & no pac50
            {
                "smiles": "Cc1ccc(O)cc1",
                "chnm": "NonSpecific_Burst_Chem",
                "aenm": "BSK_3C_VCAM1",
                "hitc": 1,
                "ac50": 20.0,
                "zscore": 1.2,
            },
            # Specific activation (zscore=5.5 >= 3.0) on vascular_endothelial -> must be kept as active + pac50
            {
                "smiles": "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
                "chnm": "Specific_Vascular_Chem",
                "aenm": "BSK_3C_VCAM1",
                "hitc": 1,
                "ac50": 2.0,
                "zscore": 5.5,
            },
            # Apoptosis axis (er_stress_apoptosis) is exempt from cytotoxicity burst filter
            {
                "smiles": "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34",
                "chnm": "Apoptosis_Chem",
                "aenm": "TOX21_Casp3_7_HepG2",
                "hitc": 1,
                "ac50": 5.0,
                "zscore": 1.5,
            },
        ]
    ).to_csv(tox_dir / "sample_toxcast.csv", index=False)

    out = load_local_toxcast_files(tmp_path, config)
    burst_rows = out[out["compound_name"] == "NonSpecific_Burst_Chem"]
    assert list(burst_rows["endpoint"]) == ["vascular_endothelial_class"]
    assert burst_rows["value"].iloc[0] == 0.0

    spec_rows = out[out["compound_name"] == "Specific_Vascular_Chem"]
    assert set(spec_rows["endpoint"]) == {"vascular_endothelial_class", "vascular_endothelial_pac50"}
    assert spec_rows[spec_rows["endpoint"] == "vascular_endothelial_class"]["value"].iloc[0] == 1.0

    apop_rows = out[out["compound_name"] == "Apoptosis_Chem"]
    assert set(apop_rows["endpoint"]) == {"er_stress_apoptosis_class", "er_stress_apoptosis_pac50"}
    assert apop_rows[apop_rows["endpoint"] == "er_stress_apoptosis_class"]["value"].iloc[0] == 1.0
