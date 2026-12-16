"""Stage 4D: Real 5-Ensemble D-MPNN Atom-Level Toxicophore Attribution, Full 14-Axis Mechanistic
Profiles, Chemical Space PCA, and AOP (MIE -> KE -> AO) Dossier Generator.

Uses the trained RTX 4090 Dual-Stream D-MPNN 5-Model Ensemble checkpoints (`dual_stream_split_scaffold_m0..m4.pt`)
to compute:
1. Exact per-atom occlusion saliency scores (and native attentive readout weights) for priority
   Parent -> TP pairs on their exact top amplified mechanistic axis.
2. Full 13-axis gated pAC50 + 14-axis active probability profiles for Parent & TP (enabling 14-axis
   heatmaps, mechanism-switching analysis, and spider/radar plots).
3. Structured Adverse Outcome Pathway (AOP) annotations (Toxicophore -> MIE -> KE -> Organ/Clinical AO).
4. Full 14-axis mechanistic fingerprint matrix for all 24 real NHANES 2005-2016 biomarkers.
5. Real TruncatedSVD/PCA chemical space coordinates across the 24,115-compound multi-scale dataset
   (Drug vs. Environmental vs. Dual vs. PFAS).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.decomposition import TruncatedSVD

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage3_modeling.featurizers import compute_global_physchem, compute_morgan_fingerprints
from src.stage3_modeling.train_dual_stream_gnn import (
    ATOM_FEAT_DIM,
    collate_mol_graphs,
    smiles_to_mol_graph,
)
from src.stage4_ivive_ber.scan_toxicity_amplification import (
    load_dual_stream_ensemble,
    predict_smiles_ensemble,
)

logger = logging.getLogger(__name__)

# Curated Cardiovascular Adverse Outcome Pathway (AOP) Knowledge Base mapped to our 14 Mechanistic Axes
AXIS_AOP_KB: Dict[str, Dict[str, str]] = {
    "mito_mmp": {
        "layer": "L2 Cardiomyocyte Injury",
        "mie": "Mitochondrial protonophore uncoupling / Complex I–III electron-transport disruption",
        "ke": "Collapse of mitochondrial membrane potential (ΔΨm), ATP depletion, mtROS surge",
        "ao": "Cardiomyocyte bioenergetic failure, contractile dysfunction & heart failure",
        "wetlab": "hiPSC-CM (TMRM/JC-1 ΔΨm + Seahorse OCR + Casp3/7) & Zebrafish (PE/FS)",
    },
    "cav12": {
        "layer": "L1 Electrophysiology & Ca2+",
        "mie": "L-type voltage-gated calcium channel (Cav1.2 / CACNA1C) modulation/blockade",
        "ke": "Impaired systolic Ca2+ influx, shortened action potential plateau & E-C uncoupling",
        "ao": "Negative inotropy, hypotension, bradyarrhythmia & AV conduction block",
        "wetlab": "hiPSC-CM (MEA FPDc + Fluo-4 Ca2+ transient) & Zebrafish (heart rate/AV block)",
    },
    "herg": {
        "layer": "L1 Electrophysiology & Ca2+",
        "mie": "hERG (KCNH2 / IKr) potassium channel pore blockade or trafficking inhibition",
        "ke": "Delayed ventricular repolarization & action potential duration (APD90) prolongation",
        "ao": "QT prolongation, Torsades de Pointes (TdP) & sudden cardiac death",
        "wetlab": "hiPSC-CM (MEA FPDc prolongation) & Automated patch-clamp IKr",
    },
    "nav15": {
        "layer": "L1 Electrophysiology & Ca2+",
        "mie": "Cardiac voltage-gated sodium channel (Nav1.5 / SCN5A) blockade",
        "ke": "Reduced upstroke velocity (dV/dt max) & slowed myocardial conduction",
        "ao": "QRS widening, Brugada-like arrhythmia & conduction arrest",
        "wetlab": "hiPSC-CM (MEA conduction velocity & spike amplitude)",
    },
    "ca_signaling": {
        "layer": "L1 Electrophysiology & Ca2+",
        "mie": "Sarcoplasmic reticulum Ca2+ release (RyR2) / SERCA2a dysregulation",
        "ke": "Diastolic Ca2+ leak, delayed afterdepolarizations (DADs) & Ca2+ overload",
        "ao": "Triggered ventricular arrhythmia & maladaptive cardiac remodeling",
        "wetlab": "hiPSC-CM (Fluo-4 Ca2+ spark/transient kinetics)",
    },
    "vascular_endothelial": {
        "layer": "L3 Vascular & Systemic",
        "mie": "Vascular endothelial activation & nitric oxide (eNOS) bioavailability impairment",
        "ke": "Upregulation of VCAM-1, ICAM-1, E-selectin, uPAR & endothelial permeability",
        "ao": "Atherosclerosis progression, arterial thrombosis, hypertension & CVD mortality",
        "wetlab": "Primary HUVEC (VCAM-1/ICAM-1/ROS/eNOS) & Zebrafish (pericardial edema/circulation)",
    },
    "inflammation_fibrosis": {
        "layer": "L3 Vascular & Systemic",
        "mie": "NF-κB / AP-1 transcriptional activation & pro-inflammatory cytokine cascade",
        "ke": "IL-6 / TNF-α / MMP induction, macrophage recruitment & cardiac fibroblast activation",
        "ao": "Myocardial fibrosis, left ventricular stiffening & heart failure (HFpEF)",
        "wetlab": "HUVEC/Cardiac fibroblast co-culture (IL-6/NF-κB/COL1A1) & Zebrafish",
    },
    "er_stress_apoptosis": {
        "layer": "L2 Cardiomyocyte Injury",
        "mie": "Unfolded protein response (UPR) / DNA damage stress (p53 / CHOP)",
        "ke": "Caspase-3/7 effector activation & irreversible cardiomyocyte apoptosis",
        "ao": "Irreversible cardiomyocyte loss, wall thinning & dilated cardiomyopathy",
        "wetlab": "hiPSC-CM (Caspase-3/7 Glo + CHOP/BiP qPCR + Troponin-I release)",
    },
    "oxidative_stress": {
        "layer": "L2 Cardiomyocyte Injury",
        "mie": "Redox cycling / electrophilic GSH depletion triggering Nrf2-ARE pathway",
        "ke": "Lipid peroxidation, protein carbonylation & oxidative DNA/mitochondrial injury",
        "ao": "Endothelial dysfunction, ischemia-reperfusion vulnerability & atherogenesis",
        "wetlab": "hiPSC-CM & HUVEC (DCFH-DA / MitoSOX ROS + GSH/GSSG ratio)",
    },
    "ahr": {
        "layer": "L3 Vascular & Systemic",
        "mie": "Aryl hydrocarbon receptor (AhR) agonism by planar aromatic xenobiotics",
        "ke": "CYP1A1/1B1 induction, vascular ROS generation & developmental valve malformation",
        "ao": "Vascular inflammation, hypertension & developmental cardiac teratogenicity",
        "wetlab": "HUVEC (CYP1A1/VCAM-1) & Zebrafish (72–120 hpf looping/edema)",
    },
    "ppar_lxr_fxr": {
        "layer": "L3 Vascular & Systemic",
        "mie": "PPARα/γ & LXR/FXR nuclear receptor dysregulation of lipid/fatty-acid oxidation",
        "ke": "Myocardial lipotoxicity, dyslipidemia & impaired reverse cholesterol transport",
        "ao": "Metabolic cardiomyopathy, coronary plaque burden & cardiometabolic CVD",
        "wetlab": "hiPSC-CM (BODIPY lipid accumulation / FAO assay) & Zebrafish yolk/heart",
    },
    "neurohumoral": {
        "layer": "L3 Vascular & Systemic",
        "mie": "β1/β2-Adrenergic (ADRB1/2) or Angiotensin II (AGTR1) GPCR agonism/antagonism",
        "ke": "Sympathetic/RAAS overactivation, chronotropic/vasopressor imbalance",
        "ao": "Hypertension, tachycardia/bradycardia, hypertrophy & ischemic heart disease",
        "wetlab": "hiPSC-CM (beat-rate chronotropy) & Zebrafish (heart rate/vasoconstriction)",
    },
    "zebrafish_cardio": {
        "layer": "L4 In Vivo & Clinical",
        "mie": "Multi-pathway developmental cardiotoxicity during cardiogenesis",
        "ke": "Pericardial edema, impaired cardiac looping & reduced fractional shortening",
        "ao": "Congenital structural heart defects & hemodynamic collapse",
        "wetlab": "Zebrafish embryo (Tg(cmlc2:GFP), 48–120 hpf PE/HR/FS)",
    },
}

TOXICOPHORE_SMARTS = [
    ("Dinitrophenol mitochondrial uncoupler (protonophore)", "[OX2H]c1c([N+](=O)[O-])cccc1[N+](=O)[O-];[OX2H]c1cc([N+](=O)[O-])ccc1[N+](=O)[O-];[OX2H]c1ccc([N+](=O)[O-])cc1[N+](=O)[O-];[OX2H]c1c([N+](=O)[O-])cc([N+](=O)[O-])cc1"),
    ("Nitro-phenol redox/mitochondrial toxicophore", "[OX2H]c1ccccc1[N+](=O)[O-];[OX2H]c1ccc([N+](=O)[O-])cc1;[OX2H]c1cccc([N+](=O)[O-])c1"),
    ("Organophosphate oxon phosphoryl (P=O)", "[PX4](=O)(O)(O)"),
    ("Ortho-chlorinated phenolic DBP motif", "Clc1c([OX2H])cccc1;Clc1cc([OX2H])ccc1"),
    ("Hydroxylated planar PAH / biaryl phenol", "[OX2H]c1ccc2c(c1)Cc1ccccc1-2;[OX2H]c1ccc2ccccc2c1"),
    ("Catechol / hydroquinone redox-cycling motif", "[OX2H]c1ccccc1[OX2H];[OX2H]c1ccc([OX2H])cc1"),
    ("Quinone Michael acceptor electrophile", "O=C1C=CC(=O)C=C1;O=C1C=CC=CC1=O"),
    ("Epoxide electrophile", "C1OC1"),
    ("Trifluoromethyl/halogenated aryl amine", "FC(F)(F)c1ccccc1"),
    ("Phenolic hydroxyl bioactivation", "[OX2H]c1ccccc1"),
]


def detect_toxicophore(smiles: str, reaction_class: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return f"Transformed {reaction_class} motif"
    for label, smarts_group in TOXICOPHORE_SMARTS:
        for sma in smarts_group.split(";"):
            pat = Chem.MolFromSmarts(sma)
            if pat is not None and mol.HasSubstructMatch(pat):
                return label
    return f"Bioactivated {reaction_class.replace('_', ' ')} substructure"


@torch.no_grad()
def compute_atom_occlusion_saliency(
    smiles: str,
    target_axis_col: str,
    models: Sequence[torch.nn.Module],
    meta: Dict,
    device: torch.device,
) -> Tuple[List[float], List[float], float]:
    """Compute exact 5-Ensemble Atom Feature Occlusion saliency on `target_axis_col`
    plus native D-MPNN attentive readout weights.

    Returns (occlusion_scores_per_atom, attention_weights_per_atom, baseline_pred).
    Positive occlusion score = atom actively drives toxicity on `target_axis_col`.
    """
    reg_cols: List[str] = meta["reg_cols"]
    cls_cols: List[str] = meta["cls_cols"]
    base_ax = target_axis_col.replace("_pic50", "").replace("_pac50", "").replace("_class", "")

    reg_idx = next((i for i, c in enumerate(reg_cols) if c.startswith(base_ax)), 0)
    cls_idx = next((i for i, c in enumerate(cls_cols) if c.startswith(base_ax)), None)

    g0 = smiles_to_mol_graph(smiles)
    n_atoms = g0.atom_feats.shape[0]
    raw_phys = compute_global_physchem([smiles])
    scale = np.where(meta["scaler_scale"] == 0, 1.0, meta["scaler_scale"])
    x_phys = np.clip(np.nan_to_num((raw_phys - meta["scaler_mean"]) / scale, nan=0.0), -10.0, 10.0).astype(np.float32)[0]

    # Build batch of [original_graph, occluded_atom_0, occluded_atom_1, ..., occluded_atom_{A-1}]
    items = [(g0, x_phys, None, None)]
    for k in range(n_atoms):
        af = g0.atom_feats.copy()
        af[k, :] = 0.0
        ef = g0.edge_feats.copy()
        if len(g0.edge_src) > 0:
            mask_src = g0.edge_src == k
            ef[mask_src, :ATOM_FEAT_DIM] = 0.0
        from src.stage3_modeling.train_dual_stream_gnn import MolGraph
        gk = MolGraph(
            atom_feats=af,
            edge_feats=ef,
            edge_src=g0.edge_src.copy(),
            edge_dst=g0.edge_dst.copy(),
            rev_edge_idx=g0.rev_edge_idx.copy(),
        )
        items.append((gk, x_phys, None, None))

    batch = collate_mol_graphs(items)
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    # Average across all 5 ensemble models (combining regression potency + classification logit signal)
    score_accum = np.zeros(n_atoms + 1, dtype=np.float64)
    attn_accum = np.zeros(n_atoms, dtype=np.float64)

    for m in models:
        r_out, c_logits, att_w = m(batch)
        r_vals = r_out[:, reg_idx].cpu().numpy()
        if cls_idx is not None:
            p_vals = torch.sigmoid(c_logits[:, cls_idx]).cpu().numpy()
            # Combine quantitative potency and probability shift so occlusion reflects both potency & activity
            comb = r_vals + 1.5 * p_vals
        else:
            comb = r_vals
        score_accum += comb
        # First graph in batch occupies atom indices [0 : n_atoms]
        attn_accum += att_w[:n_atoms].cpu().numpy()

    score_mean = score_accum / len(models)
    attn_mean = attn_accum / len(models)

    base_val = float(score_mean[0])
    occ_scores = [float(base_val - score_mean[k + 1]) for k in range(n_atoms)]
    return occ_scores, [float(x) for x in attn_mean], base_val


def compute_chemical_space_pca(splits_csv: Path, out_csv: Path) -> None:
    """Compute real 2D chemical-space projection (TruncatedSVD on Morgan-512 + 24 Physchem)
    across the 24,115-compound golden dataset (Drug vs. Environmental vs. Dual vs. PFAS).
    """
    logger.info("Computing real chemical-space PCA across 24,115 golden-dataset compounds...")
    df = pd.read_csv(splits_csv, usecols=["inchikey14", "canonical_smiles", "domain", "is_pfas_candidate"], low_memory=False)
    fps = compute_morgan_fingerprints(df["canonical_smiles"].tolist(), radius=2, n_bits=512)
    phys = compute_global_physchem(df["canonical_smiles"].tolist())
    # Standardize physchem lightly & concatenate with binary Morgan fingerprint
    p_mean = np.nanmean(phys, axis=0, keepdims=True)
    p_std = np.nanstd(phys, axis=0, keepdims=True)
    p_std = np.where(p_std < 1e-6, 1.0, p_std)
    phys_z = np.clip((phys - p_mean) / p_std, -5.0, 5.0) * 0.35
    X = np.hstack([fps, phys_z]).astype(np.float32)

    svd = TruncatedSVD(n_components=2, random_state=42)
    coords = svd.fit_transform(X)
    out = df[["inchikey14", "domain", "is_pfas_candidate"]].rename(columns={"is_pfas_candidate": "is_pfas"}).copy()
    out["pc1"] = np.round(coords[:, 0], 4)
    out["pc2"] = np.round(coords[:, 1], 4)
    out["mw"] = np.round(phys[:, 0], 2)
    out["logp"] = np.round(phys[:, 1], 3)
    out["tpsa"] = np.round(phys[:, 2], 2)
    out["hbd"] = phys[:, 3].astype(int)
    out["hba"] = phys[:, 4].astype(int)
    out["rotatable_bonds"] = phys[:, 5].astype(int)
    out["halogen_fraction"] = np.round(phys[:, 16], 4)
    out.to_csv(out_csv, index=False)
    logger.info(
        "Saved real 24,115-compound chemical space coordinates (explained var: %.1f%%, %.1f%%) -> %s",
        100.0 * svd.explained_variance_ratio_[0],
        100.0 * svd.explained_variance_ratio_[1],
        out_csv,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    out_dir = REPO_ROOT / "outputs" / "stage4_r_httk" / "mechanisms"
    out_dir.mkdir(parents=True, exist_ok=True)

    gnn_dir = REPO_ROOT / "outputs" / "stage3_dual_stream"
    ckpts = sorted(gnn_dir.glob("dual_stream_split_scaffold_m*.pt"))
    cp_json = gnn_dir / "conformal_calibration_split_scaffold.json"

    models, meta, device = load_dual_stream_ensemble(ckpts, device_str="cpu")
    reg_cols: List[str] = meta["reg_cols"]
    cls_cols: List[str] = meta["cls_cols"]

    # 1. Load Top 25 Pure Industrial/Env strict net-risk shortlist + add key cross-scale showcase pairs
    env_short = pd.read_csv(
        REPO_ROOT / "outputs" / "stage4_r_httk" / "stage5_wetlab" / "industrial_env_only" / "figure5_wetlab_candidate_pairs.csv"
    )
    watch_all = pd.read_csv(REPO_ROOT / "outputs" / "stage4_r_httk" / "net_risk_amplification_watchlist.csv", low_memory=False)

    # Ensure Fluorene -> OH-Fluorene (cross-scale NHANES bridge), PBDE-47 (IVIVE clearance reversal contrast),
    # and the chlorinated bisphenol DBP (BER=13.79 < 100) are included in showcase records
    extra_names = [
        "Fluorene",
        "2,2',4,4'-Tetrabromodiphenyl ether",
        "4,4'-Octahydro-1H-4,7-methanoindene-5,5-diyldiphenol",
        "Chlorpromazine",
        "Verapamil hydrochloride",
    ]
    extra_rows = []
    for nm in extra_names:
        sub = watch_all[watch_all["parent_name"] == nm]
        if len(sub) > 0:
            if nm in {"Fluorene", "2,2',4,4'-Tetrabromodiphenyl ether"}:
                sub = sub.sort_values(["ms_external_hrms_flag", "delta_pod_pac50"], ascending=False)
            else:
                sub = sub.sort_values(["is_net_risk_amplified", "ber_tp_nominal"], ascending=[False, True])
            extra_rows.append(sub.iloc[0])

    # Deduplicate by parent_name keeping top priority row per parent
    top_unique = env_short.drop_duplicates(subset=["parent_name"]).head(20).copy()
    if extra_rows:
        extra_df = pd.DataFrame(extra_rows)
        combined = pd.concat([top_unique, extra_df], ignore_index=True).drop_duplicates(subset=["parent_name", "tp_inchikey14"])
    else:
        combined = top_unique

    # 2. Predict FULL 13-axis gated pAC50 + 14-axis probabilities for every Parent & TP in combined
    uniq_smiles = sorted(set(combined["parent_smiles"].dropna().tolist() + combined["tp_smiles"].dropna().tolist()))
    logger.info("Predicting full 14-axis mechanistic profiles for %d unique Parent/TP molecules...", len(uniq_smiles))
    pred_df = predict_smiles_ensemble(
        uniq_smiles,
        checkpoint_paths=ckpts,
        conformal_json=cp_json,
        batch_size=64,
        device_str="cpu",
        max_ad_width_log10=2.5,
    ).set_index("smiles")

    # 3. Build full Mechanistic Dossier + run Atom-Level Occlusion Attribution on top 12 showcase pairs
    dossier_rows = []
    attribution_records: Dict[str, Dict] = {}

    showcase_parents = [
        "2,4-Dinitrotoluene",
        "1,2-Dinitrobenzene",
        "Chlorethoxyfos",
        "Fluorene",
        "2,3-Dinitrotoluene",
        "Triflumizole",
        "4,4'-Octahydro-1H-4,7-methanoindene-5,5-diyldiphenol",
        "Nitrothal-isopropyl",
        "2,4-Dinitroanisole",
        "2,2',4,4'-Tetrabromodiphenyl ether",
        "Tocophersolan",
        "Chlorpromazine",
    ]

    for _, row in combined.iterrows():
        p_smi = str(row["parent_smiles"])
        t_smi = str(row["tp_smiles"])
        p_name = str(row["parent_name"])
        top_ax_col = str(row["top_amplified_axis"])
        top_ax = top_ax_col.replace("_pic50", "").replace("_pac50", "")
        rxn = str(row["reaction_class"])

        p_pred = pred_df.loc[p_smi]
        t_pred = pred_df.loc[t_smi]

        axis_deltas = {}
        rec = {
            "parent_name": p_name,
            "is_pharma_ppcp": bool(row.get("is_pharma_ppcp", False)),
            "parent_smiles": p_smi,
            "tp_smiles": t_smi,
            "reaction_class": rxn,
            "ivive_route": str(row.get("ivive_route", "")),
            "parent_exposure_source": str(row.get("parent_exposure_source", "")),
            "ms_evidence_sources": str(row.get("ms_evidence_sources", "")),
            "is_net_risk_amplified": bool(row.get("is_net_risk_amplified", False)),
            "delta_pod_pac50": round(float(row["delta_pod_pac50"]), 4),
            "ber_parent": float(row.get("ber_parent", np.nan)),
            "ber_tp_nominal": float(row.get("ber_tp_nominal", np.nan)),
            "ber_tp_to_parent_ratio": float(row.get("ber_tp_to_parent_ratio", np.nan)),
            "top_amplified_axis": top_ax,
        }

        for rcol in reg_cols:
            ax = rcol.replace("_pic50", "").replace("_pac50", "")
            pv = float(p_pred[f"{rcol}_gated"])
            tv = float(t_pred[f"{rcol}_gated"])
            dv = tv - pv
            rec[f"parent_{ax}_pac50"] = round(pv, 3)
            rec[f"tp_{ax}_pac50"] = round(tv, 3)
            rec[f"delta_{ax}_pac50"] = round(dv, 3)
            axis_deltas[ax] = (dv, tv)

        # Rank top 3 amplified axes for this compound
        top3 = sorted(axis_deltas.items(), key=lambda kv: kv[1][0], reverse=True)[:3]
        rec["top3_amplified_axes_summary"] = " | ".join(
            [f"{ax} (+{dv:.2f} log, TP AC50={10**(6-tv):.2f} uM)" for ax, (dv, tv) in top3]
        )
        rec["detected_toxicophore"] = detect_toxicophore(t_smi, rxn)
        aop = AXIS_AOP_KB.get(top_ax, AXIS_AOP_KB["mito_mmp"])
        rec["aop_layer"] = aop["layer"]
        rec["aop_mie"] = aop["mie"]
        rec["aop_ke"] = aop["ke"]
        rec["aop_ao"] = aop["ao"]
        rec["recommended_wetlab_assay"] = aop["wetlab"]
        dossier_rows.append(rec)

        if p_name in showcase_parents and p_name not in attribution_records:
            logger.info("Computing 5-Ensemble Atom Occlusion Saliency for %s -> TP on axis '%s'...", p_name, top_ax)
            p_occ, p_att, p_base = compute_atom_occlusion_saliency(p_smi, top_ax_col, models, meta, device)
            t_occ, t_att, t_base = compute_atom_occlusion_saliency(t_smi, top_ax_col, models, meta, device)
            attribution_records[p_name] = {
                "parent_name": p_name,
                "parent_smiles": p_smi,
                "tp_smiles": t_smi,
                "reaction_class": rxn,
                "top_axis": top_ax,
                "delta_pod_pac50": round(float(row["delta_pod_pac50"]), 3),
                "ber_ratio": round(float(row.get("ber_tp_to_parent_ratio", np.nan)), 4),
                "ms_sources": str(row.get("ms_evidence_sources", "")),
                "exp_source": str(row.get("parent_exposure_source", "")),
                "toxicophore": rec["detected_toxicophore"],
                "aop_mie": aop["mie"],
                "aop_ke": aop["ke"],
                "aop_ao": aop["ao"],
                "parent_atom_occlusion": p_occ,
                "parent_atom_attention": p_att,
                "tp_atom_occlusion": t_occ,
                "tp_atom_attention": t_att,
            }

    dossier_df = pd.DataFrame(dossier_rows)
    dossier_df.to_csv(out_dir / "top25_mechanistic_dossier.csv", index=False, encoding="utf-8-sig")
    (out_dir / "atom_attribution_showcase.json").write_text(
        json.dumps(attribution_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved full 14-axis mechanistic dossier (%d pairs) & atom saliency (%d showcase pairs).", len(dossier_df), len(attribution_records))

    # 4. Build full 14-axis mechanistic profile matrix for all real NHANES 2005-2016 biomarkers
    nhanes_cfree = REPO_ROOT / "outputs" / "stage5_nhanes_real" / "nhanes_biomarker_cfree_predictions.csv"
    if nhanes_cfree.exists():
        ndf = pd.read_csv(nhanes_cfree)
        piv = ndf.pivot_table(index=["biomarker_col", "name", "matrix"], columns="axis", values="pred_pac50_gated", aggfunc="mean").reset_index()
        piv.to_csv(out_dir / "nhanes_biomarkers_14axis_matrix.csv", index=False)
        logger.info("Saved NHANES biomarker x 14-axis matrix (%d biomarkers).", len(piv))

    # 5. Compute real 24,115-compound chemical space PCA for Figure 1b & Extended Data Fig 2
    compute_chemical_space_pca(
        REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv",
        out_dir / "chemical_space_24k_pca.csv",
    )


if __name__ == "__main__":
    main()
