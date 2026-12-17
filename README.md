---
domain:
- ai4science
tags:
- cardiotoxicity
- exposomics
- graph-neural-network
- ivive
- nhanes
- toxicology
license: apache-2.0
sdk: docker
app_port: 7860
---

# CardioExposome (v4.0)

**In Silico Prioritization of Hidden Cardiovascular Toxicity Across Environmental Chemical Transformation Products**

CardioExposome is a stereochemistry-preserving (`27,543` resolved organic compounds), pharmacologically directional, four-layer, 19-axis cardiovascular toxicity prioritization framework featuring:
- **Quad-Modal Stereochemical Sparse-MoE Architecture** (`src/stage3_modeling/cardioexposome_v4_net.py`): native CIP `(R/S)`/`(E/Z)` & 3D bond-length/dihedral D-MPNN + frozen `ChemBERTa-2-77M-MTR` + Hierarchical Top-2 Sparse MoE (8 experts) with Kendall uncertainty weighting + Source-Aware Right-Censored Tobit Regression (`c_i = 5.0 / 4.0 / 4.3`, zero 3.5 Hurdle floor) + Biologically Guided AOP Cascade + Inductively Pure Deep CORAL + 9-Receptor Static ESM-2 Pocket Cross-Attention.
- **Zero-Leakage Unseen-Scaffold & OOD Benchmarks** (`outputs/v4_architecture_overhaul/`): **0.8150** 19-axis unseen-scaffold mean AUROC (outperforming Chiral-XGBoost on **16/19** axes; zebrafish cardiotoxicity **0.7164**), **+0.1754** globally locked 18-axis regression *R*² (1,000-bootstrap 95% CIs), 5-stage ablation, Mondrian Conformal Coverage/MPIW/MAE audits, and 5-seed ESM-2 pocket attention stability audit (`VEGFR2 4ASD D814:A = 2.25×` across all 5 seeds).
- **Zero-3.5-Floor Continuous-Tobit Dark-Matter & Volatility-Audited IVIVE** (`outputs/stage4_v4_19axis_84k/`): **84,511** 1-step transformation edges → **471** clean continuous-Tobit bioactivations (`-96.4%` switch artifacts; `278` at Tanimoto ≥ 0.30; **93.5%** Tier A/B), `0/260` VOC violations, and **6** non-volatile priorities with `BER_vol < 100`.

Four biological scales across 19 axes:
1. **Layer 1 (Electrophysiology & Calcium)**: hERG, Nav1.5, Cav1.2, $\text{Ca}^{2+}$ signaling
2. **Layer 2 (Cardiomyocyte & Cellular Stress)**: hiPSC-CM functional screening, mitochondrial membrane potential ($\Delta\Psi_m$), oxidative stress (ARE/Nrf2), ER stress & apoptosis
3. **Layer 3 (Vascular, Endocrine & Receptor Signaling)**: Vascular BioMAP, inflammation/fibrosis, VEGFR2/angiogenesis, thyroid–cardiac (TR/TPO), AhR, PPARγ agonism, directional sympathomimetic (ADRB/AT1) agonism, 5-HT2B valvulopathy agonism, thrombosis/coagulation
4. **Layer 4 (In Vivo & Clinical)**: Zebrafish developmental cardiotoxicity and human FDA DICTrank severity (anchored to 10-cycle CDC NHANES *N* = 50,201)

## Repository Contents

- `src/` — Data harmonization, 20-SMARTS transformation generator, Dual-Stream D-MPNN + Conformal Prediction, Split-Route IVIVE & Monte Carlo BER engine, NHANES validation
- `scripts/` — Reproducible training, OOD label-siloing audit, 84,511-edge dark-matter screening, Cryo-EM docking (`AutoDock Vina`), and NHANES 10-cycle evaluation scripts
- `webapp/` & root `app.py` — Interactive Light-Theme Companion WebApp featuring:
  - Live 5-Ensemble Dual-Stream D-MPNN inference (19 axes + Two-Stage Hurdle $\text{pAC}_{50}$ + 90% Conformal intervals + Tanimoto applicability domain + RDKit 2D Atom-Occlusion Saliency)
  - Live 20-SMARTS Environmental & CYP450 Bioactivation Simulator
  - Searchable 84,511-Edge Chemical Dark-Matter & HRMS Suspect Screening Atlas
  - Split-Route IVIVE & QSAR-ADME-Aware Monte Carlo BER Sandbox
  - Interactive 3-Layer Hybrid 3D Cryo-EM / X-Ray Docking Server (`3Dmol.js` + CPU AutoDock Vina + Meeko across 9 human receptors incl. `ADRB2 4LDO`, with precomputed priority library, auto 19-axis routing, strict $\text{D–H}\cdots\text{A} \ge 120^\circ$ H-bonds, caching & flexibility guardrails)
  - NHANES 2001–2018 ($N = 50,201$) Mortality & Biomarker Decoupling + External Live Zebrafish Validation
- `outputs/` — Audited model checkpoints, benchmark metrics, 84,511-edge predictions, target-aligned `.pdbqt` docking poses, NHANES results, and Supplementary Tables (`outputs/supplementary/`)
- `tests/` — Automated data-leakage, split integrity, and modeling verification suite

## Quick Start (Local)

```bash
pip install -r requirements.txt
python app.py
# Open http://127.0.0.1:7860
```

## Docker / ModelScope Studio Deployment

This repository includes a `Dockerfile` and ModelScope Studio (`sdk: docker`) metadata in `README.md` configured for `0.0.0.0:7860`:

```bash
docker build -t cardioexposome .
docker run -p 7860:7860 cardioexposome
```

On **ModelScope Studio (魔搭创空间)**:
1. Create a new Studio Space selecting **Docker** SDK (CPU basic or higher, >= 8 GB RAM recommended).
2. Either connect/import your GitHub repository directly, or push this repository to your Studio Git remote.
3. ModelScope builds the `Dockerfile` automatically and serves the interactive WebApp on port `7860`.

## Running Tests

```bash
pytest tests/ -v
```
