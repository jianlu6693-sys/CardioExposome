"""Local Pharmacological Control Audit + V3 19-Axis Flagship Dark-Matter Profile."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage3_modeling.featurizers import compute_global_physchem
from src.stage3_modeling.train_dual_stream_gnn import CardiotoxGraphDataset, DualStreamCardiotoxNet, collate_mol_graphs


def main() -> None:
    ckpts = sorted((REPO_ROOT / "outputs" / "stage3_v3_19axis").glob("dual_stream_v3_19axis_split_scaffold_m*.pt"))
    first = torch.load(ckpts[0], map_location="cpu")
    reg_cols, cls_cols = first["reg_cols"], first["cls_cols"]
    mean = np.array(first["scaler_mean"], dtype=np.float32)
    scale = np.array(first["scaler_scale"], dtype=np.float32)

    tests = [
        ("Propranolol (Beta-Blocker Ctrl)", "CC(C)NCC(O)COc1cccc2ccccc12"),
        ("Metoprolol (Beta-Blocker Ctrl)", "COCCc1ccc(OCC(O)CNC(C)C)cc1"),
        ("Losartan (ARB Ctrl)", "CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nnn[nH]2)cc1"),
        ("Valsartan (ARB Ctrl)", "CCCCC(=O)N(Cc1ccc(-c2ccccc2-c2nnn[nH]2)cc1)C(C(=O)O)C(C)C"),
        ("Isoprenaline (Symp Agonist)", "CC(C)NCC(O)c1ccc(O)c(O)c1"),
        ("Epinephrine (Symp Agonist)", "CNCC(O)c1ccc(O)c(O)c1"),
        ("Fenfluramine (5-HT2B Valvulo)", "CCNC(C)Cc1cccc(C(F)(F)F)c1"),
        ("Cabergoline (5-HT2B Valvulo)", "C=CCN1C[C@@H](C(=O)N(CC)C(=O)NCCCN(C)C)C[C@H]2c3cccc4[nH]cc(c34)C[C@H]21"),
        ("DHHB Parent", "CCCCCCOC(=O)c1ccccc1C(=O)c1ccc(N(CC)CC)cc1O"),
        ("Cl-DHHB DBP", "CCCCCCOC(=O)c1ccccc1C(=O)c1ccc(N(CC)CC)c(Cl)c1O"),
        ("Fluazinam Parent", "O=[N+]([O-])c1cc(C(F)(F)F)cc([N+](=O)[O-])c1Nc1c(Cl)cc(C(F)(F)F)cn1"),
        ("OH-Fluazinam Photolysis", "O=[N+]([O-])c1c(O)c(C(F)(F)F)cc([N+](=O)[O-])c1Nc1c(Cl)cc(C(F)(F)F)cn1"),
        ("TBBPA Parent", "CC(C)(c1cc(Br)c(O)c(Br)c1)c1cc(Br)c(O)c(Br)c1"),
        ("2,6-Di-tBu-Phenol Parent", "CC(C)(C)c1cccc(C(C)(C)C)c1O"),
        ("OH-2,6-Di-tBu-Phenol (VEGFR2)", "CC(C)(C)c1cc(O)cc(C(C)(C)C)c1O"),
        ("2-tert-Octylphenol Parent", "CC(C)(C)CC(C)(C)c1ccc(O)cc1"),
        ("Cl-2-tert-Octylphenol DBP", "CC(C)(C)CC(C)(C)c1ccc(O)c(Cl)c1"),
        ("Styrene Oxide (No-N Control)", "c1ccc(C2CO2)cc1"),
        ("Eugenol Epoxide (No-N Control)", "COc1cc(CC2CO2)ccc1O"),
        ("2-Allylphenol Epox (No-N Ctrl)", "Oc1ccccc1CC1CO1"),
        ("4-Methoxyphenol (Quinone AhR)", "O=C1C=CC(=O)C=C1"),
        ("1-Octadecene Epox (OOD Ctrl)", "CCCCCCCCCCCCCCCCC1CO1"),
    ]
    smis = [t[1] for t in tests]
    xp = np.clip((compute_global_physchem(smis) - mean) / np.where(scale == 0, 1.0, scale), -10.0, 10.0)
    ds = CardiotoxGraphDataset(smis, xp, None, None)
    batch = collate_mol_graphs([ds[i] for i in range(len(ds))])

    clss, regs = [], []
    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu")
        m = DualStreamCardiotoxNet(
            reg_cols=ck["reg_cols"],
            cls_cols=ck["cls_cols"],
            layer_taxonomy=ck["layer_taxonomy"],
            physchem_dim=xp.shape[1],
            graph_hidden=ck["graph_hidden"],
            depth=ck["depth"],
        )
        m.load_state_dict(ck["state_dict"])
        m.eval()
        with torch.no_grad():
            r, c, _ = m(batch)
        regs.append(r.numpy())
        clss.append(torch.sigmoid(c).numpy())
    cm = np.mean(clss, axis=0)
    cidx = {c.replace("_class", ""): i for i, c in enumerate(cls_cols)}

    rows = []
    print("=== CARDIOEXPOSOME v3 (19-AXIS) PHARMACOLOGICAL CONTROLS & FLAGSHIPS ===")
    for i, (nm, smi) in enumerate(tests):
        row = {
            "compound": nm,
            "symp": round(float(cm[i, cidx["sympathomimetic_agonist"]]), 3),
            "5HT2B": round(float(cm[i, cidx["htr2b_valvulopathy"]]), 3),
            "hiPSC_CM": round(float(cm[i, cidx["hipsc_cm_functional"]]), 3),
            "thromb": round(float(cm[i, cidx["thrombosis_coagulation"]]), 3),
            "VEGFR": round(float(cm[i, cidx["vegfr_angiogenesis"]]), 3),
            "thyroid": round(float(cm[i, cidx["thyroid_endocrine_cardiac"]]), 3),
            "PPARg": round(float(cm[i, cidx["pparg_agonist"]]), 3),
            "mito": round(float(cm[i, cidx["mito_mmp"]]), 3),
            "vasc": round(float(cm[i, cidx["vascular_endothelial"]]), 3),
        }
        rows.append(row)
        print(
            f"  {nm:32s} | symp={row['symp']:.2f} | 5HT2B={row['5HT2B']:.2f} | hiPSC={row['hiPSC_CM']:.2f} | "
            f"thromb={row['thromb']:.2f} | VEGFR={row['VEGFR']:.2f} | thy={row['thyroid']:.2f} | "
            f"PPARg={row['PPARg']:.2f} | mito={row['mito']:.2f} | vasc={row['vasc']:.2f}"
        )

    out_p = REPO_ROOT / "outputs" / "stage3_v3_19axis" / "v3_pharmacological_controls_audit.csv"
    pd.DataFrame(rows).to_csv(out_p, index=False)
    print(f"\nSaved {out_p} (5-Ensemble v3 checkpoints loaded cleanly with ZERO pickle shim!)")


if __name__ == "__main__":
    main()
