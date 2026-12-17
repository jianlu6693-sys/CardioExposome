"""Chiral CIP (R/S, E/Z), 3D-shape proxy descriptors, and Chiral Morgan Fingerprints."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

CHIRAL_FEATURE_NAMES = [
    "n_chiral_total",
    "n_chiral_R",
    "n_chiral_S",
    "n_chiral_unspec",
    "chiral_R_frac",
    "n_ez_bonds",
    "n_E_bonds",
    "n_Z_bonds",
    "fraction_csp3",
    "n_spiro",
    "n_bridgehead",
    "labute_asa",
]


def compute_chiral_cip_features(smiles_list: Sequence[str]) -> np.ndarray:
    """Compute 12 explicit CIP stereochemistry & 3D topological shape descriptors."""
    out = np.zeros((len(smiles_list), len(CHIRAL_FEATURE_NAMES)), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        try:
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
            centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
        except Exception:
            centers = []
        n_tot = len(centers)
        n_r = sum(1 for _, c in centers if c == "R")
        n_s = sum(1 for _, c in centers if c == "S")
        n_u = sum(1 for _, c in centers if c not in ("R", "S"))
        r_frac = (n_r / n_tot) if n_tot > 0 else 0.0

        n_e = 0
        n_z = 0
        for b in mol.GetBonds():
            st = b.GetStereo()
            if st in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS):
                n_e += 1
            elif st in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS):
                n_z += 1
        n_ez = n_e + n_z

        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        spiro = float(rdMolDescriptors.CalcNumSpiroAtoms(mol))
        bridge = float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
        asa = float(rdMolDescriptors.CalcLabuteASA(mol)) / 100.0

        out[i] = [n_tot, n_r, n_s, n_u, r_frac, n_ez, n_e, n_z, fsp3, spiro, bridge, asa]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def compute_chiral_morgan_fp(smiles_list: Sequence[str], n_bits: int = 256, radius: int = 2) -> np.ndarray:
    """Compute compact chirality-aware Morgan bitvectors (useChirality=True) for fast CPU stacking."""
    arr = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits, useChirality=True)
        arr[i] = np.asarray(fp, dtype=np.float32)
    return arr
