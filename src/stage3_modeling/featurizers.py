"""Molecular featurization for Stage 3 Baseline & Dual-Stream Neural Networks.

Produces:
1. 2048-bit Morgan circular fingerprints (r=2) via RDKit modern rdFingerprintGenerator.
2. 24 curated global physicochemical & environmental-chemical-space descriptors
   (capturing hydrophobicity, halogenation/PFAS character, polarity, topology, and membrane perturbation).
3. Zero-leakage StandardScaler wrapper fitted STRICTLY on training molecules only.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, QED, rdMolDescriptors
from sklearn.preprocessing import StandardScaler

try:
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:
    rdFingerprintGenerator = None

PHYSCHEM_DESCRIPTOR_NAMES: List[str] = [
    "mw",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "ring_count",
    "aromatic_rings",
    "aliphatic_rings",
    "fraction_csp3",
    "heavy_atoms",
    "heteroatoms",
    "fluorine_count",
    "chlorine_count",
    "bromine_count",
    "iodine_count",
    "halogen_fraction",
    "labute_asa",
    "mol_mr",
    "bertz_ct",
    "kappa1",
    "kappa2",
    "chi0v",
    "qed",
]


def compute_global_physchem(smiles_list: Sequence[str]) -> np.ndarray:
    """Compute a (N, 24) float32 matrix of global RDKit physicochemical descriptors."""
    n = len(smiles_list)
    feats = np.zeros((n, len(PHYSCHEM_DESCRIPTOR_NAMES)), dtype=np.float32)

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi)) if smi is not None else None
        if mol is None:
            continue
        atoms = list(mol.GetAtoms())
        heavy = max(mol.GetNumHeavyAtoms(), 1)
        f_cnt = sum(1 for a in atoms if a.GetAtomicNum() == 9)
        cl_cnt = sum(1 for a in atoms if a.GetAtomicNum() == 17)
        br_cnt = sum(1 for a in atoms if a.GetAtomicNum() == 35)
        i_cnt = sum(1 for a in atoms if a.GetAtomicNum() == 53)
        hal_frac = (f_cnt + cl_cnt + br_cnt + i_cnt) / float(heavy)

        try:
            qed_val = float(QED.qed(mol))
        except Exception:
            qed_val = 0.0

        row = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Lipinski.NumHDonors(mol),
            Lipinski.NumHAcceptors(mol),
            Lipinski.NumRotatableBonds(mol),
            rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
            rdMolDescriptors.CalcNumAliphaticRings(mol),
            rdMolDescriptors.CalcFractionCSP3(mol),
            heavy,
            rdMolDescriptors.CalcNumHeteroatoms(mol),
            f_cnt,
            cl_cnt,
            br_cnt,
            i_cnt,
            hal_frac,
            rdMolDescriptors.CalcLabuteASA(mol),
            Descriptors.MolMR(mol),
            Descriptors.BertzCT(mol),
            Descriptors.Kappa1(mol),
            Descriptors.Kappa2(mol),
            Descriptors.Chi0v(mol),
            qed_val,
        ]
        arr = np.asarray(row, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        # Clip extreme topological indices (e.g. tiny acyclic molecules) for neural stability
        feats[i] = np.clip(arr, -1e4, 1e4)

    return feats


def compute_morgan_fingerprints(
    smiles_list: Sequence[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    """Compute a (N, n_bits) float32 Morgan fingerprint matrix."""
    gen = (
        rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        if rdFingerprintGenerator is not None
        else None
    )
    fps = np.zeros((len(smiles_list), n_bits), dtype=np.float32)

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi)) if smi is not None else None
        if mol is None:
            continue
        if gen is not None:
            fps[i] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        else:
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            fps[i] = np.asarray(bv, dtype=np.float32)

    return fps


class LeakageFreePhyschemScaler:
    """StandardScaler fitted strictly on training split global descriptors."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self._fitted = False

    def fit_transform(self, x_train: np.ndarray) -> np.ndarray:
        out = self.scaler.fit_transform(x_train).astype(np.float32)
        self._fitted = True
        return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Scaler must be fitted on training split before calling transform().")
        out = self.scaler.transform(x).astype(np.float32)
        return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)


def build_tree_feature_matrix(
    train_smiles: Sequence[str],
    eval_smiles_list: Sequence[Sequence[str]],
    n_bits: int = 2048,
) -> Tuple[np.ndarray, List[np.ndarray], LeakageFreePhyschemScaler]:
    """Build Morgan + scaled RDKit descriptor matrices with zero train->eval scaling leakage."""
    fp_train = compute_morgan_fingerprints(train_smiles, n_bits=n_bits)
    desc_train_raw = compute_global_physchem(train_smiles)
    scaler = LeakageFreePhyschemScaler()
    desc_train = scaler.fit_transform(desc_train_raw)
    x_train = np.hstack([fp_train, desc_train])

    eval_matrices: List[np.ndarray] = []
    for smi_seq in eval_smiles_list:
        if len(smi_seq) == 0:
            eval_matrices.append(np.zeros((0, x_train.shape[1]), dtype=np.float32))
            continue
        fp = compute_morgan_fingerprints(smi_seq, n_bits=n_bits)
        desc = scaler.transform(compute_global_physchem(smi_seq))
        eval_matrices.append(np.hstack([fp, desc]))

    return x_train, eval_matrices, scaler
