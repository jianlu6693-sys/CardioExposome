"""Transformation Product (TP) & Bioactivation Dark-Matter Generator.

Implements Option B Design Spec + Adjustment 1 (strict separation of `tp_origin`):
- Every generated TP is explicitly tagged with `tp_origin`:
    * "environmental" -> external abiotic/microbial TPs (disinfection, photolysis, oxidation, hydrolysis)
                         routed to Stage 4 Track A (oral httk AED).
    * "human_hepatic" -> CYP450/in vivo hepatic bioactivation metabolites
                         routed to Stage 4 Track B (mass-balance steady-state C_ss,free; NO oral first-pass double counting!).
- Supports:
    1. Built-in RDKit SMARTS curated reaction engine (1-step high-probability rules + targeted 2-step oxidation
       for ultra-high-frequency exposure parents; zero Java dependency, runs anywhere).
    2. BioTransformer 3.0 / 4.0 CLI wrapper (for full-scale Linux/cloud generation when Java + jar are present).
    3. External TP library ingestion (e.g., ZeroPM GCI-TPs / SyGMa CSV exports).
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

from src.utils.chem_standardizer import ChemicalStandardizer
from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReactionRule:
    rule_id: str
    smarts: str
    tp_origin: str          # "environmental" or "human_hepatic"
    step_tier: int          # 1 = bulk 1-step high-prob; 2 = targeted 2-step oxidation
    reaction_class: str     # e.g., "quinone_oxidation", "desulfuration_oxon", "chlorination"
    description: str


# High-priority toxicologically curated abiotic & hepatic bioactivation rules
CURATED_REACTION_RULES: List[ReactionRule] = [
    # --- Step 1: High-probability Environmental Abiotic / Disinfection / Degradation Rules ---
    ReactionRule(
        rule_id="env_ppd_to_quinone",
        smarts="[c:1]1([N;H1:7])[cH:2][cH:3][c:4]([N;H1:8])[cH:5][cH:6]1>>[C:1]1(=O)[C:2]=[C:3]([N:7])[C:4](=O)[C:5]=[C:6]1[N:8]",
        tp_origin="environmental",
        step_tier=1,
        reaction_class="quinone_oxidation",
        description="Ozonation/autoxidation of p-phenylenediamines (e.g., 6PPD -> 6PPD-quinone paradigm)",
    ),
    ReactionRule(
        rule_id="env_chlorination_phenol_ortho",
        smarts="[c:1]([OH:7]):[cH1:2]:[c:3]>>[c:1]([OH:7]):[c:2](Cl):[c:3]",
        tp_origin="environmental",
        step_tier=1,
        reaction_class="disinfection_chlorination",
        description="Drinking water chlorination ortho to phenolic OH (disinfection byproduct formation)",
    ),
    ReactionRule(
        rule_id="env_chlorination_phenol_para",
        smarts="[c:1]([OH:7]):[c:2]:[c:3]:[cH1:4]:[c:5]:[c:6]>>[c:1]([OH:7]):[c:2]:[c:3]:[c:4](Cl):[c:5]:[c:6]",
        tp_origin="environmental",
        step_tier=1,
        reaction_class="disinfection_chlorination",
        description="Drinking water chlorination para to phenolic OH",
    ),
    ReactionRule(
        rule_id="env_thiophosphate_to_oxon",
        smarts="[P:1](=[S:2])([O:3])([O:4])[O:5]>>[P:1](=O)([O:3])([O:4])[O:5]",
        tp_origin="environmental",
        step_tier=1,
        reaction_class="desulfuration_oxon",
        description="Oxidative desulfuration of phosphorothioates in water/air (e.g., Chlorpyrifos -> Chlorpyrifos-oxon)",
    ),
    ReactionRule(
        rule_id="env_ester_hydrolysis",
        smarts="[C:1](=[O:2])[O:3][C:4]>>[C:1](=[O:2])[OH:3]",
        tp_origin="environmental",
        step_tier=1,
        reaction_class="hydrolysis",
        description="Abiotic/microbial ester hydrolysis (e.g., phthalate diester -> monoester)",
    ),
    ReactionRule(
        rule_id="env_chlorination_aniline_ortho",
        smarts="[c:1]([N;H2,H1:7]):[cH1:2]:[c:3]>>[c:1]([N:7]):[c:2](Cl):[c:3]",
        tp_origin="environmental",
        step_tier=1,
        reaction_class="disinfection_chlorination",
        description="Water chlorination ortho to aromatic amine/aniline forming chloroaniline DBP",
    ),
    ReactionRule(
        rule_id="env_ozonation_n_oxide",
        smarts="[NX3;H0;!$(NC=O);!$(N=O):1]([C:2])([C:3])[C:4]>>[N+:1]([O-])([C:2])([C:3])[C:4]",
        tp_origin="environmental",
        step_tier=1,
        reaction_class="ozonation_oxidation",
        description="Drinking/wastewater ozonation of tertiary aliphatic amines to N-oxides",
    ),
    ReactionRule(
        rule_id="env_photolysis_aryl_cl_to_oh",
        smarts="[c:1][Cl]>>[c:1][OH]",
        tp_origin="environmental",
        step_tier=1,
        reaction_class="photolysis_hydroxylation",
        description="Aquatic photohydrolysis replacing aryl-Cl with phenolic OH in sunlit surface waters",
    ),
    ReactionRule(
        rule_id="env_sulfoxidation",
        smarts="[#6:1][SX2:2][#6:3]>>[#6:1][S:2](=O)[#6:3]",
        tp_origin="environmental",
        step_tier=1,
        reaction_class="sulfoxidation",
        description="Abiotic/photochemical S-oxidation of thioether pesticides/pollutants to sulfoxides",
    ),
    # --- Step 1: High-probability Human Hepatic CYP450 Bioactivation Rules ---
    ReactionRule(
        rule_id="cyp_thiophosphate_to_oxon",
        smarts="[P:1](=[S:2])([O:3])([O:4])[O:5]>>[P:1](=O)([O:3])([O:4])[O:5]",
        tp_origin="human_hepatic",
        step_tier=1,
        reaction_class="desulfuration_oxon",
        description="Hepatic CYP450 oxidative desulfuration (P=S -> P=O oxon activation)",
    ),
    ReactionRule(
        rule_id="cyp_o_demethylation_aryl",
        smarts="[c:1][O:2][CH3]>>[c:1][OH:2]",
        tp_origin="human_hepatic",
        step_tier=1,
        reaction_class="o_dealkylation",
        description="CYP450 aryl O-demethylation unmasking phenolic OH",
    ),
    ReactionRule(
        rule_id="cyp_n_demethylation",
        smarts="[NX3;!$(NC=O):1][CH3]>>[N:1]",
        tp_origin="human_hepatic",
        step_tier=1,
        reaction_class="n_dealkylation",
        description="CYP450 N-demethylation of methylamines (industrial/PPCP hepatic activation)",
    ),
    ReactionRule(
        rule_id="cyp_aromatic_hydroxylation",
        smarts="[cH1:1]1:[c:2]:[c:3]:[c:4]:[c:5]:[c:6]:1>>[c:1](O)1:[c:2]:[c:3]:[c:4]:[c:5]:[c:6]:1",
        tp_origin="human_hepatic",
        step_tier=1,
        reaction_class="aromatic_hydroxylation",
        description="CYP450 aromatic ring hydroxylation (PAH/aryl -> phenol)",
    ),
    ReactionRule(
        rule_id="cyp_benzylic_hydroxylation",
        smarts="[c:1][CH3:2]>>[c:1][CH2:2]O",
        tp_origin="human_hepatic",
        step_tier=1,
        reaction_class="benzylic_hydroxylation",
        description="CYP450 benzylic methyl hydroxylation (alkylaromatics/dinitrotoluenes -> benzyl alcohols)",
    ),
    ReactionRule(
        rule_id="cyp_aniline_n_hydroxylation",
        smarts="[c:1][NH2:2]>>[c:1][NH:2]O",
        tp_origin="human_hepatic",
        step_tier=1,
        reaction_class="n_hydroxylation",
        description="CYP1A2 N-hydroxylation of aromatic amines forming redox-active hydroxylamines",
    ),
    ReactionRule(
        rule_id="cyp_s_oxidation",
        smarts="[#6:1][SX2:2][#6:3]>>[#6:1][S:2](=O)[#6:3]",
        tp_origin="human_hepatic",
        step_tier=1,
        reaction_class="sulfoxidation",
        description="Hepatic CYP450/FMO S-oxidation of thioethers to sulfoxides",
    ),
    ReactionRule(
        rule_id="cyp_alkene_epoxidation",
        smarts="[CH1,CH2:1]=[CH1,CH2:2]>>[C:1]1O[C:2]1",
        tp_origin="human_hepatic",
        step_tier=1,
        reaction_class="epoxidation",
        description="CYP450 alkene epoxidation forming electrophilic oxirane",
    ),
    ReactionRule(
        rule_id="cyp_ester_hydrolysis",
        smarts="[C:1](=[O:2])[O:3][C:4]>>[C:1](=[O:2])[OH:3]",
        tp_origin="human_hepatic",
        step_tier=1,
        reaction_class="esterase_hydrolysis",
        description="Hepatic/plasma carboxylesterase hydrolysis (e.g., DEHP -> MEHP)",
    ),
    # --- Step 2: Targeted High-Confidence Oxidation Rules (for ultra-high-frequency parents only) ---
    ReactionRule(
        rule_id="step2_hydroquinone_to_p_quinone",
        smarts="[c:1]([OH:7]):[cH:2]:[cH:3]:[c:4]([OH:8]):[cH:5]:[cH:6]>>[C:1](=O)1[C:2]=[C:3][C:4](=O)[C:5]=[C:6]1",
        tp_origin="human_hepatic",
        step_tier=2,
        reaction_class="quinone_oxidation",
        description="Two-electron oxidation of hydroquinone to reactive para-quinone",
    ),
    ReactionRule(
        rule_id="step2_catechol_to_o_quinone",
        smarts="[c:1]([OH:7]):[c:2]([OH:8]):[cH:3]:[cH:4]:[cH:5]:[cH:6]>>[C:1](=O)1[C:2](=O)[C:3]=[C:4][C:5]=[C:6]1",
        tp_origin="human_hepatic",
        step_tier=2,
        reaction_class="quinone_oxidation",
        description="Two-electron oxidation of catechol to reactive ortho-quinone",
    ),
]


def _apply_rule_to_smiles(
    mol: Chem.Mol,
    rxn: AllChem.ChemicalReaction,
    max_products_per_rule: int = 4,
) -> List[str]:
    """Run a single-reactant RDKit SMARTS reaction safely and return unique valid SMILES."""
    products: List[str] = []
    seen = set()
    try:
        ps = rxn.RunReactants((mol,))
    except Exception:
        return products

    for prod_tuple in ps:
        if not prod_tuple:
            continue
        p = prod_tuple[0]
        try:
            Chem.SanitizeMol(p)
            smi = Chem.MolToSmiles(p, canonical=True)
            if smi not in seen:
                seen.add(smi)
                products.append(smi)
                if len(products) >= max_products_per_rule:
                    break
        except Exception:
            continue
    return products


def generate_curated_tps(
    parents_df: pd.DataFrame,
    smiles_col: str = "canonical_smiles",
    name_col: str = "compound_name",
    high_freq_col: Optional[str] = None,
    enable_targeted_step2: bool = True,
    max_products_per_rule: int = 3,
) -> pd.DataFrame:
    """Generate 1-step (and targeted 2-step) environmental & hepatic TPs using curated RDKit rules.

    Parameters
    ----------
    parents_df : DataFrame
        Must contain parent SMILES column (and optionally `high_freq_col` boolean indicating
        ultra-high-frequency exposure parents eligible for targeted 2-step oxidation).
    """
    std = ChemicalStandardizer(keep_stereochemistry=True, exclude_metals_from_qsar=True)
    step1_rules = [(r, AllChem.ReactionFromSmarts(r.smarts)) for r in CURATED_REACTION_RULES if r.step_tier == 1]
    step2_rules = [(r, AllChem.ReactionFromSmarts(r.smarts)) for r in CURATED_REACTION_RULES if r.step_tier == 2]

    records: List[dict] = []
    seen_edges = set()

    for idx, row in parents_df.iterrows():
        raw_smi = str(row[smiles_col]).strip()
        p_rec = std.standardize_one(raw_smi)
        if p_rec.status != "ok" or not p_rec.canonical_smiles or not p_rec.inchikey14:
            continue

        parent_ik14 = p_rec.inchikey14
        parent_smi = p_rec.canonical_smiles
        parent_name = str(row[name_col]) if name_col in parents_df.columns and pd.notna(row[name_col]) else f"Parent_{idx}"
        is_high_freq = bool(row[high_freq_col]) if high_freq_col and high_freq_col in parents_df.columns else False

        mol = Chem.MolFromSmiles(parent_smi)
        if mol is None:
            continue

        step1_interm: List[Tuple[str, str]] = []  # (tp_smi, tp_origin)

        for rule, rxn in step1_rules:
            if rxn is None:
                continue
            prod_smiles = _apply_rule_to_smiles(mol, rxn, max_products_per_rule=max_products_per_rule)
            for p_smi in prod_smiles:
                t_rec = std.standardize_one(p_smi)
                if t_rec.status != "ok" or not t_rec.inchikey14:
                    continue
                if t_rec.inchikey14 == parent_ik14:
                    continue  # skip no-op self-loop

                edge_key = (parent_ik14, t_rec.inchikey14, rule.tp_origin)
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)

                records.append(
                    {
                        "parent_inchikey14": parent_ik14,
                        "parent_smiles": parent_smi,
                        "parent_name": parent_name,
                        "tp_inchikey14": t_rec.inchikey14,
                        "tp_inchikey": t_rec.inchikey,
                        "tp_smiles": t_rec.canonical_smiles,
                        "tp_murcko_scaffold": t_rec.murcko_scaffold,
                        "tp_origin": rule.tp_origin,
                        "step_depth": 1,
                        "reaction_rule": rule.rule_id,
                        "reaction_class": rule.reaction_class,
                        "generator_engine": "rdkit_curated_v1",
                        "tp_is_pfas": t_rec.is_pfas_candidate,
                        "tp_mw": t_rec.mw,
                        "tp_logp": t_rec.logp,
                    }
                )
                if enable_targeted_step2 and is_high_freq:
                    step1_interm.append((t_rec.canonical_smiles, rule.tp_origin))

        # Targeted Step 2 oxidation (e.g., aryl -> phenol -> hydroquinone -> quinone) ONLY for high-freq parents
        if enable_targeted_step2 and is_high_freq:
            # Also check 1-step phenol intermediates directly with step2 rules
            step1_interm.append((parent_smi, "human_hepatic"))
            for inter_smi, _ in step1_interm:
                imol = Chem.MolFromSmiles(inter_smi)
                if imol is None:
                    continue
                for rule, rxn in step2_rules:
                    if rxn is None:
                        continue
                    prod_smiles = _apply_rule_to_smiles(imol, rxn, max_products_per_rule=2)
                    for p_smi in prod_smiles:
                        t_rec = std.standardize_one(p_smi)
                        if t_rec.status != "ok" or not t_rec.inchikey14 or t_rec.inchikey14 == parent_ik14:
                            continue
                        edge_key = (parent_ik14, t_rec.inchikey14, rule.tp_origin)
                        if edge_key in seen_edges:
                            continue
                        seen_edges.add(edge_key)
                        records.append(
                            {
                                "parent_inchikey14": parent_ik14,
                                "parent_smiles": parent_smi,
                                "parent_name": parent_name,
                                "tp_inchikey14": t_rec.inchikey14,
                                "tp_inchikey": t_rec.inchikey,
                                "tp_smiles": t_rec.canonical_smiles,
                                "tp_murcko_scaffold": t_rec.murcko_scaffold,
                                "tp_origin": rule.tp_origin,
                                "step_depth": 2,
                                "reaction_rule": rule.rule_id,
                                "reaction_class": rule.reaction_class,
                                "generator_engine": "rdkit_curated_v1",
                                "tp_is_pfas": t_rec.is_pfas_candidate,
                                "tp_mw": t_rec.mw,
                                "tp_logp": t_rec.logp,
                            }
                        )

    out_df = pd.DataFrame(records)
    logger.info("Generated %d unique Parent->TP edges from %d parents.", len(out_df), len(parents_df))
    return out_df


def run_biotransformer_cli(
    jar_path: Path,
    input_smiles_csv: Path,
    output_csv: Path,
    bt_type: str = "cyp450",
    steps: int = 1,
    java_bin: str = "java",
) -> Path:
    """Wrapper for BioTransformer 3.0 / 4.0 CLI execution on cloud Linux/GPU servers.

    Parameters
    ----------
    bt_type : str
        "cyp450" / "human" (human_hepatic) or "envimicro" (environmental).
    steps : int
        Strictly default to 1 to prevent combinatorial explosion.
    """
    if not jar_path.exists():
        raise FileNotFoundError(f"BioTransformer JAR not found at {jar_path}")

    cmd = [
        java_bin,
        "-jar",
        str(jar_path),
        "-k",
        "pred",
        "-b",
        bt_type,
        "-icsv",
        str(input_smiles_csv),
        "-ocsv",
        str(output_csv),
        "-s",
        str(steps),
    ]
    logger.info("Running BioTransformer CLI: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return output_csv


def ingest_external_tp_table(
    csv_path: Path,
    tp_origin: str,
    engine_name: str = "external_gci_tps",
) -> pd.DataFrame:
    """Ingest external TP CSV (e.g., ZeroPM GCI-TPs, BioTransformer output, or SyGMa export)
    into the canonical Stage 2 Parent->TP graph schema.
    """
    if tp_origin not in {"environmental", "human_hepatic"}:
        raise ValueError("tp_origin must be 'environmental' or 'human_hepatic'")

    raw = pd.read_csv(csv_path)
    col_map = {c.lower().strip(): c for c in raw.columns}
    p_smi_col = next((col_map[k] for k in col_map if "parent" in k and "smiles" in k), None)
    t_smi_col = next(
        (col_map[k] for k in col_map if ("tp" in k or "product" in k or "metabolite" in k) and "smiles" in k),
        None,
    )
    rxn_col = next((col_map[k] for k in col_map if "reaction" in k or "rule" in k or "transform" in k), None)

    if not p_smi_col or not t_smi_col:
        raise ValueError(f"Could not find parent/TP SMILES columns in {csv_path}: {list(raw.columns)}")

    std = ChemicalStandardizer(keep_stereochemistry=True, exclude_metals_from_qsar=True)
    rows = []
    seen = set()
    for _, r in raw.iterrows():
        p_rec = std.standardize_one(str(r[p_smi_col]))
        t_rec = std.standardize_one(str(r[t_smi_col]))
        if p_rec.status != "ok" or t_rec.status != "ok":
            continue
        if p_rec.inchikey14 == t_rec.inchikey14:
            continue
        key = (p_rec.inchikey14, t_rec.inchikey14, tp_origin)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "parent_inchikey14": p_rec.inchikey14,
                "parent_smiles": p_rec.canonical_smiles,
                "parent_name": p_rec.inchikey14,
                "tp_inchikey14": t_rec.inchikey14,
                "tp_inchikey": t_rec.inchikey,
                "tp_smiles": t_rec.canonical_smiles,
                "tp_murcko_scaffold": t_rec.murcko_scaffold,
                "tp_origin": tp_origin,
                "step_depth": 1,
                "reaction_rule": str(r[rxn_col]) if rxn_col else "external",
                "reaction_class": str(r[rxn_col]) if rxn_col else "external",
                "generator_engine": engine_name,
                "tp_is_pfas": t_rec.is_pfas_candidate,
                "tp_mw": t_rec.mw,
                "tp_logp": t_rec.logp,
            }
        )
    return pd.DataFrame(rows)
