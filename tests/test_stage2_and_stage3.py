"""Unit & integration tests for Stage 2 (TP Dark Matter & InChIKey-14 Collision)
and Stage 3 (Featurizers, Split Conformal Prediction, Tree Baseline, Dual-Stream D-MPNN).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1_data.build_splits import build_anti_leakage_splits
from src.stage1_data.download_sources import build_demo_dataset
from src.stage1_data.harmonize_and_clean import harmonize_and_clean
from src.stage2_tp_darkmatter.collide_hrms_evidence import collide_tps_with_hrms_libraries
from src.stage2_tp_darkmatter.generate_tps import generate_curated_tps
from src.stage3_modeling.conformal import MondrianConformalClassifier, SplitConformalRegressor
from src.stage3_modeling.train_dual_stream_gnn import train_dual_stream_ensemble
from src.utils.chem_standardizer import ChemicalStandardizer


def test_stage2_tp_generation_and_inchikey14_collision(tmp_path: Path) -> None:
    parents = pd.DataFrame(
        [
            {"compound_name": "6PPD", "canonical_smiles": "CC(C)CC(C)Nc1ccc(Nc2ccccc2)cc1", "is_high_freq": True},
            {"compound_name": "Chlorpyrifos", "canonical_smiles": "CCOP(=S)(OCC)Oc1nc(Cl)c(Cl)cc1Cl", "is_high_freq": True},
            {"compound_name": "DEHP", "canonical_smiles": "CCCCC(CC)COC(=O)c1ccccc1C(=O)OCC(CC)CCCC", "is_high_freq": True},
            {"compound_name": "Hydroquinone", "canonical_smiles": "Oc1ccc(O)cc1", "is_high_freq": True},
        ]
    )
    tp_df = generate_curated_tps(parents, high_freq_col="is_high_freq", enable_targeted_step2=True)
    assert len(tp_df) > 0
    assert set(tp_df["tp_origin"]).issubset({"environmental", "human_hepatic"})
    assert "environmental" in set(tp_df["tp_origin"])
    assert "human_hepatic" in set(tp_df["tp_origin"])

    # Verify iconic toxic bioactivation products are generated
    std = ChemicalStandardizer()
    ik_6ppdq = std.standardize_one("CC(C)CC(C)NC1=CC(=O)C(Nc2ccccc2)=CC1=O").inchikey14
    ik_oxon = std.standardize_one("CCOP(=O)(OCC)Oc1nc(Cl)c(Cl)cc1Cl").inchikey14
    ik_mehp = std.standardize_one("CCCCC(CC)COC(=O)c1ccccc1C(=O)O").inchikey14
    ik_pbq = std.standardize_one("O=C1C=CC(=O)C=C1").inchikey14

    generated_iks = set(tp_df["tp_inchikey14"])
    assert ik_6ppdq in generated_iks, "Expected 6PPD -> 6PPD-quinone"
    assert ik_oxon in generated_iks, "Expected Chlorpyrifos -> Chlorpyrifos-oxon"
    assert ik_mehp in generated_iks, "Expected DEHP -> MEHP"
    assert ik_pbq in generated_iks, "Expected Hydroquinone -> p-Benzoquinone (step 2)"

    # Verify InChIKey-14 collision detects known HRMS hits
    collided, summary = collide_tps_with_hrms_libraries(
        tp_df,
        reference_dir=tmp_path / "empty_ref_dir",
        output_dir=tmp_path / "out_stage2",
        in_memory_references={"norman_mock": {ik_6ppdq, ik_oxon}},
    )
    assert summary["n_unique_ms_detected_tp_ik14"] == 2
    assert collided[collided["tp_inchikey14"] == ik_6ppdq]["ms_detected_flag"].all()


def test_split_conformal_coverage_and_ad_gating() -> None:
    rng = np.random.default_rng(123)
    n_cal, n_test = 400, 400
    sigma_cal = rng.uniform(0.1, 0.8, size=n_cal)
    sigma_test = rng.uniform(0.1, 0.8, size=n_test)
    y_pred_cal = rng.normal(6.0, 1.0, size=n_cal)
    y_cal = y_pred_cal + rng.normal(0.0, sigma_cal)
    y_pred_test = rng.normal(6.0, 1.0, size=n_test)
    y_test = y_pred_test + rng.normal(0.0, sigma_test)

    cp = SplitConformalRegressor(alpha=0.10, max_ad_width_log10=2.0)
    cp.calibrate(y_cal, y_pred_cal, sigma_calib=sigma_cal)
    metrics = cp.evaluate(y_test, y_pred_test, sigma=sigma_test)
    assert 0.84 <= metrics["empirical_coverage"] <= 0.96

    # High-sigma OOD point must produce wider interval & fail AD gate
    ood_out = cp.predict(np.array([6.0, 6.0]), sigma=np.array([0.05, 5.0]))
    assert ood_out.interval_width[1] > ood_out.interval_width[0]
    assert bool(ood_out.in_applicability_domain[0]) is True
    assert bool(ood_out.in_applicability_domain[1]) is False

    # Mondrian classifier conformal check
    y_bin_cal = rng.integers(0, 2, size=300)
    p_cal = np.clip(y_bin_cal * 0.7 + rng.uniform(0.0, 0.3, size=300), 0.01, 0.99)
    y_bin_te = rng.integers(0, 2, size=300)
    p_te = np.clip(y_bin_te * 0.7 + rng.uniform(0.0, 0.3, size=300), 0.01, 0.99)
    mcp = MondrianConformalClassifier(alpha=0.10)
    mcp.calibrate(y_bin_cal, p_cal)
    m_res = mcp.evaluate(y_bin_te, p_te)
    assert m_res["empirical_coverage"] >= 0.84


def test_dual_stream_gnn_end_to_end_smoke(tmp_path: Path) -> None:
    with open(REPO_ROOT / "configs" / "stage1_config.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    long_df = build_demo_dataset()
    _, mt_df, _ = harmonize_and_clean(long_df, cfg, tmp_path / "stage1")
    splits_df, _ = build_anti_leakage_splits(mt_df, cfg, tmp_path / "stage1")

    metrics = train_dual_stream_ensemble(
        splits_df=splits_df,
        split_col="split_scaffold",
        layer_taxonomy=cfg["cardiotoxome_layers"],
        output_dir=tmp_path / "stage3_gnn",
        n_ensembles=2,
        epochs=2,
        batch_size=8,
        graph_hidden=64,
        depth=2,
        device_str="cpu",
        use_amp=False,
    )
    assert len(metrics["checkpoints"]) == 2
    assert (tmp_path / "stage3_gnn" / "dual_stream_metrics_split_scaffold.json").exists()
    assert (tmp_path / "stage3_gnn" / "dual_stream_split_scaffold_m0.pt").exists()


def test_three_layer_live_docking_catalog_and_guardrails() -> None:
    from src.stage3_modeling.live_docking import (
        RECEPTOR_CATALOG,
        dock_single_or_pair,
        resolve_target_for_compound,
    )

    assert len(RECEPTOR_CATALOG) == 9
    for cfg in RECEPTOR_CATALOG.values():
        assert (REPO_ROOT / cfg["receptor_path"]).exists(), f"Missing receptor: {cfg['receptor_path']}"

    # Phenotypic endpoint must raise phenotypic_warning=True and route to best direct receptor
    rec_cfg, note, pheno_warn = resolve_target_for_compound(
        requested_target="auto",
        top_axis="mito_mmp",
        axis_probs={"vegfr_angiogenesis": 0.91, "herg": 0.42},
    )
    assert pheno_warn is True
    assert rec_cfg["key"] == "VEGFR2_4ASD"
    assert "phenotypic" in note.lower()

    # Guardrail check: rigid tetraiododiphenyl ether (MW ~ 705.6 > 700 Da, RotBonds=2) clamps exh=16 -> exh=4 quickly
    res = dock_single_or_pair(
        parent_smiles="Oc1c(I)cc(Oc2c(I)cc(I)cc2I)cc1I",
        target_key="TRbeta_3GWS",
        mode="publication",
    )
    assert res["exhaustiveness"] == 4
    assert "guardrail" in res["guardrail_note"].lower()
    assert res["receptor_pdb"] and res["tp_pdb"]


def test_chiral_cip_and_morgan_features() -> None:
    from src.stage3_modeling.chiral_3d_features import compute_chiral_cip_features, compute_chiral_morgan_fp

    # (S)-propranolol vs (R)-propranolol vs (E)-stilbene
    smis = [
        "CC(C)NC[C@H](O)COc1cccc2ccccc12",
        "CC(C)NC[C@@H](O)COc1cccc2ccccc12",
        "C(/c1ccccc1)=C/c1ccccc1",
    ]
    feats = compute_chiral_cip_features(smis)
    assert feats.shape == (3, 12)
    assert feats[0, 0] == 1 and feats[1, 0] == 1  # both have 1 chiral center
    assert (feats[0, 1] + feats[1, 1]) == 1 and (feats[0, 2] + feats[1, 2]) == 1  # opposite R/S
    assert feats[2, 5] == 1  # E/Z double bond detected
    fp = compute_chiral_morgan_fp(smis, n_bits=256)
    assert fp.shape == (3, 256) and not np.array_equal(fp[0], fp[1])
