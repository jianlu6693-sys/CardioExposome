"""End-to-end unit & integration tests for Stage 4 (Split-Route IVIVE/BER + Amplification)
and Stage 5 (NHANES Prospective Weighted Cox + 2-Year Lag + WQS Axis Attribution + Wet-Lab Selector).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage4_ivive_ber.compute_net_risk_amplification import (
    compute_split_route_ber_and_net_risk,
    hepatic_metabolite_css_free_uM,
)
from src.stage4_ivive_ber.predict_adme_opera import prepare_adme_table
from src.stage5_validation.nhanes_validation import (
    compute_axis_burdens,
    compute_ckdepi_2021_egfr,
    run_nhanes_prospective_validation,
)
from src.stage5_validation.select_wetlab_pairs import select_wetlab_shortlist
from src.utils.chem_standardizer import ChemicalStandardizer


def test_stage4_split_route_ivive_and_net_risk(tmp_path: Path) -> None:
    std = ChemicalStandardizer()
    p_6ppd = std.standardize_one("CC(C)CC(C)Nc1ccc(Nc2ccccc2)cc1")
    t_6ppdq = std.standardize_one("CC(C)CC(C)NC1=CC(=O)C(Nc2ccccc2)=CC1=O")
    p_cpf = std.standardize_one("CCOP(=S)(OCC)Oc1nc(Cl)c(Cl)cc1Cl")
    t_oxon = std.standardize_one("CCOP(=O)(OCC)Oc1nc(Cl)c(Cl)cc1Cl")

    mols = pd.DataFrame(
        [
            {"inchikey14": p_6ppd.inchikey14, "smiles": p_6ppd.canonical_smiles},
            {"inchikey14": t_6ppdq.inchikey14, "smiles": t_6ppdq.canonical_smiles},
            {"inchikey14": p_cpf.inchikey14, "smiles": p_cpf.canonical_smiles},
            {"inchikey14": t_oxon.inchikey14, "smiles": t_oxon.canonical_smiles},
        ]
    )
    adme_df = prepare_adme_table(mols, output_dir=tmp_path)
    assert len(adme_df) == 4
    assert (adme_df["fup"] > 0).all() and (adme_df["clint"] > 0).all()

    amp_df = pd.DataFrame(
        [
            {
                "parent_inchikey14": p_6ppd.inchikey14,
                "parent_smiles": p_6ppd.canonical_smiles,
                "parent_name": "6PPD",
                "tp_inchikey14": t_6ppdq.inchikey14,
                "tp_smiles": t_6ppdq.canonical_smiles,
                "tp_origin": "environmental",
                "reaction_class": "quinone_oxidation",
                "ms_detected_flag": True,
                "parent_pod_pac50": 4.2,
                "parent_pod_uM": 63.1,
                "tp_pod_pac50": 6.5,
                "tp_pod_uM": 0.316,
                "delta_pod_pac50": 2.3,
                "top_amplified_axis": "vascular_endothelial_pac50",
                "tp_n_axes_in_ad": 5,
                "is_toxicity_amplified": True,
            },
            {
                "parent_inchikey14": p_cpf.inchikey14,
                "parent_smiles": p_cpf.canonical_smiles,
                "parent_name": "Chlorpyrifos",
                "tp_inchikey14": t_oxon.inchikey14,
                "tp_smiles": t_oxon.canonical_smiles,
                "tp_origin": "human_hepatic",
                "reaction_class": "desulfuration_oxon",
                "ms_detected_flag": True,
                "parent_pod_pac50": 4.5,
                "parent_pod_uM": 31.6,
                "tp_pod_pac50": 6.4,
                "tp_pod_uM": 0.398,
                "delta_pod_pac50": 1.9,
                "top_amplified_axis": "mito_mmp_pac50",
                "tp_n_axes_in_ad": 4,
                "is_toxicity_amplified": True,
            },
        ]
    )

    ber_df, summary = compute_split_route_ber_and_net_risk(amp_df, adme_df, output_dir=tmp_path)
    assert len(ber_df) == 2

    # Verify strict split-route enforcement (Adjustment 1!)
    env_row = ber_df[ber_df["tp_origin"] == "environmental"].iloc[0]
    hep_row = ber_df[ber_df["tp_origin"] == "human_hepatic"].iloc[0]
    assert env_row["ivive_route"] == "track_A_oral_httk"
    assert pd.notna(env_row["tp_aed_mgkgday"]) and pd.isna(env_row["tp_css_free_uM"])
    assert hep_row["ivive_route"] == "track_B_hepatic_mass_balance"
    assert pd.isna(hep_row["tp_aed_mgkgday"]) and pd.notna(hep_row["tp_css_free_uM"])

    # Verify wet-lab selector routes vascular_endothelial -> HUVEC + Zebrafish
    shortlist = select_wetlab_shortlist(ber_df, output_dir=tmp_path, top_n=5)
    assert len(shortlist) == 2
    assert "HUVEC" in shortlist[shortlist["parent_name"] == "6PPD"]["recommended_wetlab_assay"].iloc[0]


def test_stage5_nhanes_weighted_cox_lag_and_wqs(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 600
    age = rng.uniform(35, 80, size=n)
    is_female = rng.integers(0, 2, size=n)
    scr = rng.uniform(0.6, 1.8, size=n)
    egfr = compute_ckdepi_2021_egfr(scr, age, is_female.astype(bool))
    assert np.all((egfr > 20) & (egfr < 150))

    # Synthetic urinary metabolite cohort with true vascular-driven CVD hazard
    urine_cr = rng.lognormal(4.5, 0.4, size=n)
    oh_pah = rng.lognormal(0.5, 1.0, size=n)
    mehp = rng.lognormal(0.2, 0.9, size=n)
    dap = rng.lognormal(0.0, 0.8, size=n)

    exp_df = pd.DataFrame(
        {
            "age": age,
            "is_female": is_female,
            "bmi": rng.normal(28, 5, size=n),
            "egfr": egfr,
            "log_creatinine": np.log(urine_cr),
            "survey_weight": rng.uniform(0.5, 2.5, size=n),
            "URX_OHPAH": oh_pah,
            "URX_MEHP": mehp,
            "URX_DAP": dap,
        }
    )
    cfree_tbl = pd.DataFrame(
        [
            {"biomarker_col": "URX_OHPAH", "matrix": "urine", "axis": "vascular_endothelial", "c_free_uM": 0.5},
            {"biomarker_col": "URX_MEHP", "matrix": "urine", "axis": "mito_mmp", "c_free_uM": 2.0},
            {"biomarker_col": "URX_DAP", "matrix": "urine", "axis": "inflammation_fibrosis", "c_free_uM": 5.0},
        ]
    )
    burdens = compute_axis_burdens(exp_df, cfree_tbl, matrix_type="urine")
    cohort = pd.concat([exp_df, burdens], axis=1)

    # Simulate survival times driven by age + vascular_endothelial burden
    linpred = 0.05 * (age - 55) + 0.65 * cohort["burden_urine_vascular_endothelial"].values
    hazard = 0.002 * np.exp(linpred)
    raw_time = rng.exponential(1.0 / hazard)
    censor_time = rng.uniform(36, 140, size=n)
    cohort["permth_exm"] = np.minimum(raw_time, censor_time)
    cohort["cvd_death"] = (raw_time <= censor_time).astype(int)

    rep = run_nhanes_prospective_validation(
        cohort_df=cohort,
        axis_burden_cols=[
            "burden_urine_vascular_endothelial",
            "burden_urine_mito_mmp",
            "burden_urine_inflammation_fibrosis",
        ],
        total_burden_col="total_urine_burden_z",
        base_covariates=["age", "is_female", "bmi", "egfr", "log_creatinine"],
        output_dir=tmp_path,
        tag="urine",
    )
    assert rep["primary_prospective_cox"]["converged"] is True
    assert rep["sensitivity_lag_2yr_cox"]["converged"] is True
    hr = rep["primary_prospective_cox"]["coefficients"]["total_urine_burden_z"]["HR"]
    assert hr > 1.15
    # Vascular endothelial axis (true driver) must hold the largest WQS attribution weight!
    wqs = rep["wqs_axis_attribution_weights"]
    assert wqs["burden_urine_vascular_endothelial"] > wqs["burden_urine_inflammation_fibrosis"]
