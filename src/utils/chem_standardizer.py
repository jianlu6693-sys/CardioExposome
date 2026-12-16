"""RDKit chemical standardization, audit tagging, Murcko scaffold, and InChIKey-14 extraction.

Implements Option B Design Spec constraints:
- Salt/counterion stripping while detecting true multi-organic mixtures.
- Metal/organometallic detection (flagged so metal cardiotoxicants can be preserved in a separate registry).
- Perfluoroalkyl (PFAS candidate) detection for downstream Stage 4 PBK special handling.
- InChIKey-14 (connectivity block) generation for Stage 2 HRMS/MassBank/NORMAN collision & anti-leakage grouping.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, List, Optional

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, inchi
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# Common organic/biologically standard non-metal elements allowed in organic QSAR models
ORGANIC_ALLOWED_ATOMIC_NUMS = {
    1,   # H
    5,   # B
    6,   # C
    7,   # N
    8,   # O
    9,   # F
    14,  # Si
    15,  # P
    16,  # S
    17,  # Cl
    34,  # Se
    35,  # Br
    53,  # I
}

# Common small counterions / solvents (organic or inorganic) that are safe to strip
COMMON_SALT_HEAVY_ATOM_CUTOFF = 6

# SMARTS matching perfluoroalkyl moieties (-CF2-CF2- or -CF3 attached to C) typical of PFAS
_PFAS_SMARTS = Chem.MolFromSmarts("[#6](F)(F)[#6](F)(F)")
_CF3_SMARTS = Chem.MolFromSmarts("[#6](F)(F)(F)[#6](F)")


@dataclass
class StandardizedRecord:
    raw_smiles: str
    status: str  # "ok" or rejection reason
    canonical_smiles: Optional[str] = None
    flat_smiles: Optional[str] = None
    inchikey: Optional[str] = None
    inchikey14: Optional[str] = None
    murcko_scaffold: Optional[str] = None
    has_metal: bool = False
    is_inorganic: bool = False
    is_mixture: bool = False
    is_pfas_candidate: bool = False
    mw: Optional[float] = None
    logp: Optional[float] = None
    tpsa: Optional[float] = None
    hbd: Optional[int] = None
    hba: Optional[int] = None
    rotatable_bonds: Optional[int] = None
    heavy_atoms: Optional[int] = None
    fluorine_count: Optional[int] = None
    halogen_count: Optional[int] = None


class ChemicalStandardizer:
    """Deterministic chemical structure standardizer with full audit trail."""

    def __init__(
        self,
        keep_stereochemistry: bool = True,
        canonicalize_tautomer: bool = False,
        min_heavy_atoms: int = 3,
        max_mw: float = 1200.0,
        exclude_metals_from_qsar: bool = True,
        exclude_mixtures: bool = True,
    ) -> None:
        self.keep_stereochemistry = keep_stereochemistry
        self.canonicalize_tautomer = canonicalize_tautomer
        self.min_heavy_atoms = min_heavy_atoms
        self.max_mw = max_mw
        self.exclude_metals_from_qsar = exclude_metals_from_qsar
        self.exclude_mixtures = exclude_mixtures

        self._lfc = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        self._uncharger = rdMolStandardize.Uncharger()
        self._tautomer_enum = rdMolStandardize.TautomerEnumerator() if canonicalize_tautomer else None

    @staticmethod
    def _has_carbon(mol: Chem.Mol) -> bool:
        return any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms())

    @staticmethod
    def _has_metal_or_disallowed(mol: Chem.Mol) -> bool:
        return any(atom.GetAtomicNum() not in ORGANIC_ALLOWED_ATOMIC_NUMS for atom in mol.GetAtoms())

    @staticmethod
    def _detect_true_organic_mixture(mol: Chem.Mol) -> bool:
        """Return True if molecule contains >=2 distinct substantial organic fragments."""
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        if len(frags) <= 1:
            return False
        organic_large_frags = []
        for frag in frags:
            has_c = any(a.GetAtomicNum() == 6 for a in frag.GetAtoms())
            if has_c and frag.GetNumHeavyAtoms() > COMMON_SALT_HEAVY_ATOM_CUTOFF:
                organic_large_frags.append(Chem.MolToSmiles(frag, canonical=True))
        # Deduplicate identical counter-fragments (e.g., 2:1 salt of identical drug cation)
        return len(set(organic_large_frags)) >= 2

    @staticmethod
    def _is_pfas(mol: Chem.Mol) -> bool:
        if _PFAS_SMARTS is not None and mol.HasSubstructMatch(_PFAS_SMARTS):
            return True
        if _CF3_SMARTS is not None and mol.HasSubstructMatch(_CF3_SMARTS):
            return True
        return False

    @staticmethod
    def _compute_murcko_scaffold(mol: Chem.Mol) -> str:
        """Compute Bemis-Murcko scaffold SMILES; fallback to acyclic canonical SMILES if no rings."""
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if scaf:
                return scaf
        except Exception:
            pass
        # Acyclic compounds (e.g., linear PFAS like PFOA) have empty Murcko scaffolds:
        # group acyclic structures cleanly by their flat canonical SMILES with an explicit tag.
        flat = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        return f"ACYCLIC::{flat}"

    def standardize_one(self, raw_smiles: str) -> StandardizedRecord:
        if not isinstance(raw_smiles, str) or not raw_smiles.strip():
            return StandardizedRecord(raw_smiles=str(raw_smiles), status="empty_smiles")

        smi_clean = raw_smiles.strip()
        mol = Chem.MolFromSmiles(smi_clean)
        if mol is None:
            return StandardizedRecord(raw_smiles=smi_clean, status="invalid_smiles")

        is_mixture = self._detect_true_organic_mixture(mol)
        if is_mixture and self.exclude_mixtures:
            return StandardizedRecord(
                raw_smiles=smi_clean,
                status="multi_organic_mixture",
                is_mixture=True,
            )

        try:
            mol = rdMolStandardize.Cleanup(mol)
            mol = self._lfc.choose(mol)
            mol = self._uncharger.uncharge(mol)
            if self._tautomer_enum is not None:
                mol = self._tautomer_enum.Canonicalize(mol)
            Chem.SanitizeMol(mol)
        except Exception:
            return StandardizedRecord(raw_smiles=smi_clean, status="standardization_failed")

        has_carbon = self._has_carbon(mol)
        has_metal = self._has_metal_or_disallowed(mol)

        canonical_smiles = Chem.MolToSmiles(
            mol, canonical=True, isomericSmiles=self.keep_stereochemistry
        )
        flat_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)

        try:
            ik = inchi.MolToInchiKey(mol)
            ik14 = ik[:14] if ik and len(ik) >= 14 else None
        except Exception:
            ik, ik14 = None, None

        if not ik14:
            return StandardizedRecord(raw_smiles=smi_clean, status="inchikey_failed")

        mw = float(Descriptors.MolWt(mol))
        heavy_atoms = int(mol.GetNumHeavyAtoms())
        fluorine_count = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)
        halogen_count = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in {9, 17, 35, 53})

        rec = StandardizedRecord(
            raw_smiles=smi_clean,
            status="ok",
            canonical_smiles=canonical_smiles,
            flat_smiles=flat_smiles,
            inchikey=ik,
            inchikey14=ik14,
            murcko_scaffold=self._compute_murcko_scaffold(mol),
            has_metal=has_metal,
            is_inorganic=not has_carbon,
            is_mixture=is_mixture,
            is_pfas_candidate=self._is_pfas(mol),
            mw=round(mw, 4),
            logp=round(float(Descriptors.MolLogP(mol)), 4),
            tpsa=round(float(Descriptors.TPSA(mol)), 4),
            hbd=int(Descriptors.NumHDonors(mol)),
            hba=int(Descriptors.NumHAcceptors(mol)),
            rotatable_bonds=int(Descriptors.NumRotatableBonds(mol)),
            heavy_atoms=heavy_atoms,
            fluorine_count=fluorine_count,
            halogen_count=halogen_count,
        )

        if not has_carbon:
            rec.status = "inorganic"
        elif has_metal and self.exclude_metals_from_qsar:
            rec.status = "organometallic_or_metal"
        elif heavy_atoms < self.min_heavy_atoms:
            rec.status = "too_few_heavy_atoms"
        elif mw > self.max_mw:
            rec.status = "mw_exceeds_limit"

        return rec

    def standardize_batch(self, smiles_list: Iterable[str]) -> pd.DataFrame:
        records: List[dict] = [asdict(self.standardize_one(s)) for s in smiles_list]
        return pd.DataFrame(records)
