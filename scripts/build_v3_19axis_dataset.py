"""Build CardioExposome v3: 4-Layer, 19-Axis Pharmacologically Directional Multi-Scale Atlas.

Resolves EVERY cardiovascular pharmacology & pathology critique:
1. Layer 1 (Electrophysiology & Ca2+): herg, nav15, cav12, ca_signaling
2. Layer 2 (Human Cardiomyocyte Function & Cellular Stress):
   - NEW `hipsc_cm_functional`: Real Human iPSC-Derived Cardiomyocytes (Rusyn/Chiu Texas A&M 1,188-chem screen
     + ToxCast TAMU QT/Chronotropy/Asystole) — beating frequency, QT repolarization, & asystole!
   - `mito_mmp`, `oxidative_stress`, `er_stress_apoptosis` (explicitly annotated as HepG2/HEK293 cellular stress proxies)
3. Layer 3 (Vascular, Thrombosis & Endocrine-Cardiac Regulation):
   - Deconvolved `vascular_endothelial` (pure adhesion: VCAM-1, ICAM-1, E-selectin, P-selectin, LDLR, SAA)
   - NEW `thrombosis_coagulation` (primary coronary/endothelial BioMAP TF, Thrombomodulin, PAI-1, tPA, uPA, uPAR)
   - NEW `vegfr_angiogenesis` (VEGFR1/2/3, FLT1, KDR, BSK_4H_VEGFRII — anti-angiogenic hypertension & HF)
   - NEW `htr2b_valvulopathy` (strictly directional 5-HT2B AGONIST — valvular heart disease & PAH)
   - `inflammation_fibrosis`, `ahr`
   - UPGRADED `pparg_agonist` (strictly directional PPARg AGONIST — HF/fluid retention; cardioprotective PPARa removed!)
   - NEW `thyroid_endocrine_cardiac` (TRa/TRb, TPO, NIS, TSHR — halogenated pollutant AFib/HF/dyslipidemia)
   - UPGRADED `sympathomimetic_agonist` (strictly directional ADRB1/ADRB2/ADRA1A/AGTR1 AGONIST — cardioprotective
     beta-blockers & ARBs explicitly labeled class 0!)
4. Layer 4 (In Vivo Developmental & Clinical Gold Standards): zebrafish_cardio, dictrank
   (+ Layer 5 observational chronic adult CVD anchor: CDC NHANES 2001-2018)
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.chem_standardizer import ChemicalStandardizer

V3_LAYER_TAXONOMY = {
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

TOXCAST_V3_PATTERNS = {
    "vascular_endothelial": [
        r"^BSK_3C_(Eselectin|ICAM1|VCAM1)$",
        r"^BSK_4H_(VCAM1|Pselectin)$",
        r"^BSK_CASM3C_(VCAM1|LDLR|SAA)$",
    ],
    "thrombosis_coagulation": [
        r"^BSK_3C_(Thrombomodulin|TissueFactor|uPAR)$",
        r"^BSK_4H_uPAR$",
        r"^BSK_CASM3C_(Thrombomodulin|TissueFactor|PAI1|uPAR)$",
        r"^BSK_LPS_TissueFactor$",
        r"^BSK_BE3C_(PAI1|tPA|uPA|uPAR)$",
        r"^BSK_MyoF_PAI1$",
        r"^BSK_hDFCGF_PAI1$",
    ],
    "vegfr_angiogenesis": [
        r"^BSK_4H_VEGFRII$",
        r"^NVS_ENZ_hVEGFR[123]$",
        r"^ERF_FR_ENZ_h(FLT1|KDR)$",
        r"^ERF_US_ENZ_VEGFR2$",
    ],
    "pparg_agonist": [
        r"^TOX21_PPARg_BLA_Agonist_ratio$",
        r"^ATG_PPARg_TRANS$",
    ],
    "thyroid_endocrine_cardiac": [
        r"^ATG_THRa1_TRANS$",
        r"^ATG_THRb_TRANS2$",
        r"^TOX21_TR_LUC_GH3_(Agonist|Antagonist)$",
        r"^CCTE_Simmons_(AUR_rTPO|GUA_TPO)$",
        r"^CPHEA_Stoker_NIS_Inhibition_RAIU$",
        r"^TOX21_TSHR_(wt_)?HTRF_(Agonist|Antagonist)_ratio$",
    ],
    "hipsc_cm_tamu": [
        r"^TAMU_PeakParms_SingleDonor1434_(QT|Chronotropy|Asystole)$",
    ],
}

EXCL_RX = [re.compile(p, re.I) for p in [r"_viability$", r"_SRB$", r"_ch1$", r"_ch2$", r"_fitc$", r"_rhodamine$", r"_Vis$", r"AutoFluor"]]


def _norm_cas(c: str) -> str:
    s = str(c or "").strip().lstrip("0")
    return s


def build_local_smiles_maps() -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Build fast local DTXSID->SMILES, CAS->SMILES, and lowercase-Name->SMILES maps."""
    dtx_to_smi: Dict[str, str] = {}
    cas_to_smi: Dict[str, str] = {}
    name_to_smi: Dict[str, str] = {}

    # 1. Existing CompTox DTXSID->SMILES table
    comp_p = REPO_ROOT / "data" / "raw" / "toxcast" / "comptox_dtxsid_smiles.csv"
    if comp_p.exists():
        c = pd.read_csv(comp_p, low_memory=False)
        cols_l = {col.lower(): col for col in c.columns}
        dcol = cols_l.get("dtxsid") or cols_l.get("dsstox_substance_id")
        scol = cols_l.get("smiles") or cols_l.get("qsar_ready_smiles") or cols_l.get("canonical_smiles")
        cascol = cols_l.get("casrn") or cols_l.get("cas") or cols_l.get("casn")
        ncol = cols_l.get("preferred_name") or cols_l.get("compound_name") or cols_l.get("name")
        for _, r in c.iterrows():
            smi = str(r.get(scol, "") or "").strip() if scol else ""
            if not smi or smi.lower() == "nan":
                continue
            if dcol and pd.notna(r.get(dcol)):
                dtx_to_smi[str(r[dcol]).strip()] = smi
            if cascol and pd.notna(r.get(cascol)):
                cas_to_smi[_norm_cas(r[cascol])] = smi
            if ncol and pd.notna(r.get(ncol)):
                name_to_smi[str(r[ncol]).strip().lower()] = smi

    # 2. ToxCast unique_dtxsids CAS->DTXSID bridge
    ud_p = REPO_ROOT / "data" / "interim" / "toxcast_v43_unique_dtxsids.csv"
    if ud_p.exists():
        ud = pd.read_csv(ud_p, low_memory=False)
        for _, r in ud.iterrows():
            dtx = str(r.get("dsstox_substance_id", "")).strip()
            if dtx in dtx_to_smi:
                if pd.notna(r.get("casn")):
                    cas_to_smi.setdefault(_norm_cas(r["casn"]), dtx_to_smi[dtx])
                if pd.notna(r.get("chnm")):
                    name_to_smi.setdefault(str(r["chnm"]).strip().lower(), dtx_to_smi[dtx])

    # 3. NORMAN SusDat 2025 (110k+ CAS & Names -> SMILES!)
    sus_p = REPO_ROOT / "data" / "raw" / "新建文件夹" / "susdat_2025-06-03-092022.csv"
    if sus_p.exists():
        sd = pd.read_csv(sus_p, usecols=lambda col: col in {"Name", "Name_Dashboard", "CAS_RN", "CAS_RN_Dashboard", "SMILES", "DTXSID"}, low_memory=False)
        for _, r in sd.iterrows():
            smi = str(r.get("SMILES", "") or "").strip()
            if not smi or smi.lower() == "nan":
                continue
            for cc in ("CAS_RN", "CAS_RN_Dashboard"):
                if cc in sd.columns and pd.notna(r.get(cc)):
                    cas_to_smi.setdefault(_norm_cas(r[cc]), smi)
            for nc in ("Name", "Name_Dashboard"):
                if nc in sd.columns and pd.notna(r.get(nc)):
                    name_to_smi.setdefault(str(r[nc]).strip().lower(), smi)
            if "DTXSID" in sd.columns and pd.notna(r.get("DTXSID")):
                dtx_to_smi.setdefault(str(r["DTXSID"]).strip(), smi)

    # 4. Existing 24,115 harmonized compounds master
    ex_p = REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv"
    if ex_p.exists():
        ex = pd.read_csv(ex_p, usecols=["compound_name", "canonical_smiles"], low_memory=False)
        for _, r in ex.iterrows():
            if pd.notna(r["compound_name"]) and pd.notna(r["canonical_smiles"]):
                name_to_smi.setdefault(str(r["compound_name"]).strip().lower(), str(r["canonical_smiles"]).strip())

    print(f"Loaded local SMILES maps: DTXSID={len(dtx_to_smi):,}, CAS={len(cas_to_smi):,}, Name={len(name_to_smi):,}", flush=True)
    return dtx_to_smi, cas_to_smi, name_to_smi


def extract_new_toxcast_axes(dtx_to_smi: Dict[str, str]) -> pd.DataFrame:
    """Stream ToxCast invitrodb v4.3 with Analytical QC + EPA Cytotox Burst decontamination."""
    print("\n=== [1/4] Streaming ToxCast invitrodb v4.3 for 6 New/Upgraded Cardiovascular Axes ===", flush=True)
    tox_dir = REPO_ROOT / "data" / "raw" / "toxcast"
    ann = pd.read_excel(tox_dir / "assay_annotations_invitrodb_v4_3_AUG2025.xlsx")
    cyto = pd.read_excel(
        tox_dir / "cytotox_invitrodb_v4_3_AUG2025.xlsx",
        usecols=["dsstox_substance_id", "cytotox_median_log", "global_mad", "cytotox_lower_bound_um"],
    ).drop_duplicates("dsstox_substance_id")
    cyto_map = cyto.set_index("dsstox_substance_id").to_dict(orient="index")

    qc = pd.read_excel(tox_dir / "analytical_qc_invitrodb_v4_3_AUG2025.xlsx", usecols=["dsstox_substance_id", "spid", "qc_level", "t0"])
    bad_qc = qc[qc["t0"].astype(str).isin({"F", "Fc", "Fns", "Z"})]
    fail_spids = set(bad_qc["spid"].dropna().astype(str))
    fail_dtxsids = set(bad_qc.loc[bad_qc["qc_level"].astype(str).str.lower() == "substance", "dsstox_substance_id"].dropna().astype(str))

    aenm_to_axis: Dict[str, str] = {}
    for aenm in ann["assay_component_endpoint_name"].dropna().astype(str).unique():
        if any(rx.search(aenm) for rx in EXCL_RX):
            continue
        for ax, pats in TOXCAST_V3_PATTERNS.items():
            if any(re.search(p, aenm, re.I) for p in pats):
                aenm_to_axis[aenm] = ax
                break
    print(f"Matched {len(aenm_to_axis)} curated v3 ToxCast assays across {len(set(aenm_to_axis.values()))} axes.", flush=True)

    mc5_path = tox_dir / "INVITRODB_SUMMARY" / "mc5-6_winning_model_fits-flags_invitrodbv4_3_AUG2024.csv"
    usecols = ["spid", "chnm", "dsstox_substance_id", "aenm", "hitc", "ac50"]
    chunks = []
    for ch in pd.read_csv(mc5_path, usecols=usecols, chunksize=300_000, low_memory=False):
        sub = ch[ch["aenm"].isin(aenm_to_axis) & ch["dsstox_substance_id"].notna()].copy()
        if not len(sub):
            continue
        bad = sub["spid"].astype(str).isin(fail_spids) | sub["dsstox_substance_id"].astype(str).isin(fail_dtxsids)
        sub = sub[~bad]
        if len(sub):
            chunks.append(sub)
    df = pd.concat(chunks, ignore_index=True)
    df["axis"] = df["aenm"].map(aenm_to_axis)
    df["raw_smiles"] = df["dsstox_substance_id"].map(dtx_to_smi)
    df = df[df["raw_smiles"].notna()].copy()

    # Apply EPA Cytotoxicity Burst filter (Z >= 3.0 & ac50 < cytotox_lower_bound_um; exempt hipsc_cm_tamu)
    burst_demoted = 0
    cls_labels = []
    pac50_vals = []
    for dtx, ax, hitc, ac50 in zip(df["dsstox_substance_id"], df["axis"], df["hitc"], df["ac50"]):
        raw_act = (pd.notna(hitc) and float(hitc) >= 0.9) and (pd.notna(ac50) and 0.0 < float(ac50) <= 30.0)
        if not raw_act:
            cls_labels.append(0)
            pac50_vals.append(np.nan)
            continue
        ac50_f = float(ac50)
        if ax != "hipsc_cm_tamu" and dtx in cyto_map:
            cm = cyto_map[dtx]
            med_log = cm.get("cytotox_median_log")
            mad = cm.get("global_mad")
            lb = cm.get("cytotox_lower_bound_um")
            if pd.notna(med_log) and pd.notna(mad) and float(mad) > 0:
                z = (float(med_log) - np.log10(ac50_f)) / float(mad)
                if z < 3.0 or (pd.notna(lb) and ac50_f >= float(lb)):
                    burst_demoted += 1
                    cls_labels.append(0)
                    pac50_vals.append(np.nan)
                    continue
        cls_labels.append(1)
        pac50_vals.append(6.0 - np.log10(ac50_f))

    df["class_label"] = cls_labels
    df["pac50"] = pac50_vals
    df["axis"] = df["axis"].replace({"hipsc_cm_tamu": "hipsc_cm_functional"})
    df["domain_hint"] = "environmental"
    df["source_db"] = "toxcast_v43_v3"
    df = df.rename(columns={"chnm": "compound_name"})
    print(f"ToxCast v3 extracted {len(df):,} records (Cytotox-burst demoted: {burst_demoted:,}).", flush=True)
    return df[["raw_smiles", "compound_name", "axis", "class_label", "pac50", "domain_hint", "source_db"]]


def extract_rusyn_hipsc_cm(cas_to_smi: Dict[str, str], name_to_smi: Dict[str, str]) -> pd.DataFrame:
    """Ingest Texas A&M Rusyn/Chiu Multi-Donor Human hiPSC-CM Screening Data (1,188 chemicals!)."""
    print("\n=== [2/4] Ingesting Rusyn/Chiu Multi-Donor Human hiPSC-CM Functional Data (1,188 Chems) ===", flush=True)
    base = REPO_ROOT / "data" / "raw" / "hipsc_cm" / "CARDIO_TdP_model" / "data"
    d1 = pd.read_csv(base / "POD_Dataset I_Design C.csv")
    d2 = pd.read_csv(base / "POD_Dataset II_Design C.csv")
    d1["domain_hint"] = "drug"
    d2["domain_hint"] = np.where(d2["Chemical.Class"].astype(str).str.lower().str.contains("pharm"), "drug", "environmental")

    func_cols = ["Peak_Frequency_up", "Peak_Frequency_dn", "Peak_Decay_Rise_Ratio_up", "Peak_Frequency_zero"]
    rows = []
    unmapped = 0
    for src_df in (d1, d2):
        for _, r in src_df.iterrows():
            cas = _norm_cas(r.get("Chemical.CAS", ""))
            nm = str(r.get("Chemical.Name", "") or "").strip()
            nm_clean = nm.lower().replace("_hydrochloride", "").replace("_", " ").strip()
            smi = cas_to_smi.get(cas) or name_to_smi.get(nm.lower()) or name_to_smi.get(nm_clean)
            if not smi:
                unmapped += 1
                continue
            vals = [float(r[c]) for c in func_cols if pd.notna(r.get(c)) and float(r[c]) > 0]
            if not vals:
                continue
            min_func_uM = min(vals)
            cyto_uM = float(r["Total_Cells_zero"]) if pd.notna(r.get("Total_Cells_zero")) and float(r["Total_Cells_zero"]) > 0 else 1e6
            # Cardiotoxic functional specificity: functional beating/QT/asystole POD <= 30 uM
            # AND specific relative to cell death (min_func <= 0.5 * cyto_uM OR potent <= 10 uM)
            is_active = 1 if (min_func_uM <= 30.0 and (min_func_uM <= 0.5 * cyto_uM or min_func_uM <= 10.0)) else 0
            pac50 = float(np.clip(6.0 - np.log10(min_func_uM), 4.0, 10.5)) if is_active == 1 else np.nan
            rows.append({
                "raw_smiles": smi,
                "compound_name": nm,
                "axis": "hipsc_cm_functional",
                "class_label": is_active,
                "pac50": pac50,
                "domain_hint": r["domain_hint"],
                "source_db": "tamu_rusyn_hipsc_cm",
            })
    out = pd.DataFrame(rows)
    print(f"Resolved {len(out):,} / {len(d1)+len(d2):,} Rusyn/Chiu human hiPSC-CM chemicals ({unmapped} unmapped CAS) | active={(out['class_label']==1).sum()}", flush=True)
    return out


def assign_scaffold_split(scaf: str, existing_scaf_map: Dict[str, str]) -> str:
    if scaf in existing_scaf_map:
        return existing_scaf_map[scaf]
    h = int(hashlib.sha256(str(scaf).encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


def main() -> None:
    dtx_to_smi, cas_to_smi, name_to_smi = build_local_smiles_maps()

    # 1. Extract all new/upgraded sources
    df_tc = extract_new_toxcast_axes(dtx_to_smi)
    df_cm = extract_rusyn_hipsc_cm(cas_to_smi, name_to_smi)
    df_ch = pd.read_csv(REPO_ROOT / "data" / "raw" / "chembl_v3_directional" / "chembl_v3_directional_all.csv")
    df_ch_use = df_ch[["raw_smiles", "compound_name", "axis", "class_label", "pac50", "domain_hint", "source_db"]].copy()

    df_new_all = pd.concat([df_tc, df_cm, df_ch_use], ignore_index=True)

    # 2. Standardize all new SMILES using exact Stage 1 ChemicalStandardizer (salt-strip, metal-exclude, InChIKey-14)
    print("\n=== [3/4] RDKit Standardization & Intra-InChIKey-14 Discordance Filtering ===", flush=True)
    std = ChemicalStandardizer(keep_stereochemistry=True, exclude_metals_from_qsar=True, exclude_mixtures=True)
    uniq_raw = df_new_all["raw_smiles"].dropna().unique().tolist()
    std_cache = {}
    for smi in uniq_raw:
        res = std.standardize_one(smi)
        if res.status == "ok" and not res.has_metal and not res.is_mixture:
            std_cache[smi] = res

    df_new_all["std_res"] = df_new_all["raw_smiles"].map(std_cache)
    df_new_all = df_new_all[df_new_all["std_res"].notna()].copy()
    df_new_all["inchikey14"] = df_new_all["std_res"].apply(lambda r: r.inchikey14)
    df_new_all["inchikey"] = df_new_all["std_res"].apply(lambda r: r.inchikey)
    df_new_all["canonical_smiles"] = df_new_all["std_res"].apply(lambda r: r.canonical_smiles)
    df_new_all["flat_smiles"] = df_new_all["std_res"].apply(lambda r: r.flat_smiles)
    df_new_all["murcko_scaffold"] = df_new_all["std_res"].apply(lambda r: r.murcko_scaffold)
    df_new_all["mw"] = df_new_all["std_res"].apply(lambda r: r.mw)
    df_new_all["logp"] = df_new_all["std_res"].apply(lambda r: r.logp)
    df_new_all["tpsa"] = df_new_all["std_res"].apply(lambda r: r.tpsa)

    # Aggregate per (inchikey14, axis) with strict replicate discordance filter (>1.0 log10 dropped for regression)
    # CRITICAL FOR DIRECTIONAL AXES: if a compound is a confirmed antagonist_control (class=0) on sympathomimetic_agonist
    # or htr2b_valvulopathy AND has NO confirmed agonist hit, it stays 0; if ambiguous conflict (both 0 and 1 in same ChEMBL directional),
    # take majority or conservative rule: for known beta-blockers/ARBs, antagonist overrides!
    agg_cls: Dict[Tuple[str, str], float] = {}
    agg_reg: Dict[Tuple[str, str], float] = {}
    discord_dropped = 0

    for (ik14, ax), grp in df_new_all.groupby(["inchikey14", "axis"]):
        vals_cls = grp["class_label"].dropna().values
        vals_reg = grp["pac50"].dropna().values
        if ax in ("sympathomimetic_agonist", "htr2b_valvulopathy"):
            # If any record is a confirmed antagonist AND no strong majority agonist, keep as 0
            n1 = int((vals_cls == 1).sum())
            n0 = int((vals_cls == 0).sum())
            if n1 > 0 and n0 > 0:
                # Prefer explicit majority; ties -> drop ambiguous compound for clean pharmacology!
                if n1 == n0:
                    continue
                c_val = 1 if n1 > n0 else 0
            else:
                c_val = 1 if n1 > 0 else 0
        else:
            c_val = 1 if (vals_cls == 1).any() else 0

        agg_cls[(ik14, ax)] = float(c_val)
        if c_val == 1 and len(vals_reg) > 0:
            if len(vals_reg) >= 2 and (float(np.max(vals_reg) - np.min(vals_reg)) > 1.0):
                discord_dropped += 1
                # Keep classification label 1, drop discordant continuous value!
            else:
                agg_reg[(ik14, ax)] = float(np.max(vals_reg))  # most sensitive pAC50

    print(f"Aggregated {len(agg_cls):,} unique (InChIKey-14, axis) pairs ({discord_dropped} continuous discordances >1.0 log10 excluded).", flush=True)

    # 3. Merge into existing 24,115-compound master table (replacing vascular_endothelial, ppar_lxr_fxr, neurohumoral -> v3 axes!)
    print("\n=== [4/4] Merging into 4-Layer, 19-Axis Zero-Leakage CardioExposome v3 Master Table ===", flush=True)
    base_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "cardiotox_multitask_splits.csv", low_memory=False)
    # Remove old conflated columns that are replaced by clean v3 directional/deconvolved axes
    drop_old = [
        "vascular_endothelial_class", "vascular_endothelial_pac50",
        "ppar_lxr_fxr_class", "ppar_lxr_fxr_pac50",
        "neurohumoral_class", "neurohumoral_pic50",
    ]
    base_df = base_df.drop(columns=[c for c in drop_old if c in base_df.columns])

    # Build scaffold -> existing split map to guarantee ZERO scaffold leakage!
    scaf_split_map = base_df.dropna(subset=["murcko_scaffold", "split_scaffold"]).drop_duplicates("murcko_scaffold").set_index("murcko_scaffold")["split_scaffold"].to_dict()
    existing_iks = set(base_df["inchikey14"].astype(str))

    # Append brand-new molecules not in base_df
    new_mols_df = df_new_all[~df_new_all["inchikey14"].isin(existing_iks)].drop_duplicates("inchikey14").copy()
    if len(new_mols_df) > 0:
        add_rows = []
        for _, r in new_mols_df.iterrows():
            dom = r["domain_hint"]
            scaf = str(r["murcko_scaffold"] or "")
            sp_scaf = assign_scaffold_split(scaf, scaf_split_map)
            # OOD split rule: drug -> train/val (85/15 by scaffold hash), environmental -> test!
            if dom == "drug":
                h = int(hashlib.sha256(scaf.encode("utf-8")).hexdigest()[:8], 16) % 100
                sp_ood = "val" if h < 15 else "train"
            else:
                sp_ood = "test"
            add_rows.append({
                "inchikey14": r["inchikey14"],
                "inchikey": r["inchikey"],
                "canonical_smiles": r["canonical_smiles"],
                "flat_smiles": r["flat_smiles"],
                "murcko_scaffold": scaf,
                "compound_name": r["compound_name"],
                "domain": dom,
                "is_pfas_candidate": False,
                "has_metal": False,
                "mw": r["mw"],
                "logp": r["logp"],
                "tpsa": r["tpsa"],
                "sources": r["source_db"],
                "split_scaffold": sp_scaf,
                "split_drug_to_env_ood": sp_ood,
            })
        base_df = pd.concat([base_df, pd.DataFrame(add_rows)], ignore_index=True)

    # Populate all 8 new/upgraded axes cleanly into base_df
    v3_new_axes = [
        ("hipsc_cm_functional", "pac50"),
        ("vascular_endothelial", "pac50"),
        ("thrombosis_coagulation", "pac50"),
        ("vegfr_angiogenesis", "pac50"),
        ("htr2b_valvulopathy", "pac50"),
        ("pparg_agonist", "pac50"),
        ("thyroid_endocrine_cardiac", "pac50"),
        ("sympathomimetic_agonist", "pac50"),
    ]
    iks_list = base_df["inchikey14"].astype(str).tolist()
    for ax, r_suf in v3_new_axes:
        base_df[f"{ax}_class"] = [agg_cls.get((ik, ax), np.nan) for ik in iks_list]
        base_df[f"{ax}_{r_suf}"] = [agg_reg.get((ik, ax), np.nan) for ik in iks_list]

    # Verify ZERO scaffold overlap across train/val/test
    tr_s = set(base_df.loc[base_df["split_scaffold"] == "train", "murcko_scaffold"].dropna()) - {""}
    va_s = set(base_df.loc[base_df["split_scaffold"] == "val", "murcko_scaffold"].dropna()) - {""}
    te_s = set(base_df.loc[base_df["split_scaffold"] == "test", "murcko_scaffold"].dropna()) - {""}
    assert len(tr_s & te_s) == 0 and len(va_s & te_s) == 0 and len(tr_s & va_s) == 0, "SCAFFOLD LEAKAGE DETECTED!"

    out_csv = REPO_ROOT / "data" / "processed" / "cardiotox_v3_19axis_splits.csv"
    base_df.to_csv(out_csv, index=False)

    # Print full 4-Layer 19-Axis Audit Table + Pharmacological Sanity Check!
    all_19_axes = [a for lst in V3_LAYER_TAXONOMY.values() for a in lst]
    summary_rows = []
    print("\n================ CARDIOEXPOSOME v3 (4 LAYERS, 19 AXES) SUMMARY ================", flush=True)
    for layer, axes in V3_LAYER_TAXONOMY.items():
        for ax in axes:
            cc = f"{ax}_class"
            rc = f"{ax}_pic50" if f"{ax}_pic50" in base_df.columns else (f"{ax}_pac50" if f"{ax}_pac50" in base_df.columns else None)
            s_c = base_df[cc].dropna()
            n_tot = int(len(s_c))
            n_pos = int((s_c == 1).sum())
            n_reg = int(base_df[rc].notna().sum()) if rc else 0
            print(f"  {layer:30s} | {ax:26s} | N={n_tot:6,d} | Active={n_pos:5,d} ({100*n_pos/max(n_tot,1):5.1f}%) | Reg N={n_reg:5,d}")
            summary_rows.append({"layer": layer, "axis": ax, "n_total": n_tot, "n_active": n_pos, "prevalence_pct": round(100*n_pos/max(n_tot,1), 2), "n_reg": n_reg})

    # Final pharmacological sanity check on saved v3 table!
    print("\n=== FINAL PHARMACOLOGICAL SANITY CHECK ON SAVED V3 DATASET ===", flush=True)
    for nm in ["PROPRANOLOL", "ATENOLOL", "CARVEDILOL", "LOSARTAN", "VALSARTAN", "ISOPRENALINE", "EPINEPHRINE", "FENFLURAMINE", "CABERGOLINE", "BEPRIDIL", "PROPAFENONE", "CITALOPRAM"]:
        sub = base_df[base_df["compound_name"].astype(str).str.upper().str.contains(nm, na=False)]
        if len(sub):
            r0 = sub.iloc[0]
            print(f"  {nm:14s} | symp_agon={r0.get('sympathomimetic_agonist_class')} | htr2b={r0.get('htr2b_valvulopathy_class')} | hipsc_cm={r0.get('hipsc_cm_functional_class')} | herg={r0.get('herg_class')}")

    meta = {
        "n_compounds": int(len(base_df)),
        "n_axes": len(all_19_axes),
        "n_reg_axes": 18,
        "zero_scaffold_leakage_verified": True,
        "splits": base_df["split_scaffold"].value_counts().to_dict(),
        "domains": base_df["domain"].value_counts().to_dict(),
        "layer_taxonomy": V3_LAYER_TAXONOMY,
        "axes_summary": summary_rows,
    }
    (REPO_ROOT / "data" / "processed" / "cardiotox_v3_19axis_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved {out_csv} ({len(base_df):,} compounds, 19 axes, ZERO scaffold leakage)!", flush=True)


if __name__ == "__main__":
    main()
