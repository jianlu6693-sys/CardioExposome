#!/usr/bin/env bash
set -euo pipefail

source /usr/local/miniconda3/bin/activate py312
cd /root/cardiotoxome
mkdir -p logs outputs

echo "============================================================"
echo "[$(date)] Attaching bridge OOD split & GPU Info:"
nvidia-smi --query-gpu=name,memory.total,utilization.gpu --format=csv,noheader
python -u scripts/add_bridge_ood_split.py
echo "============================================================"

echo "=== [1/6] XGBoost Baseline (split_scaffold, fixed squarederror + censored pAC50 floor) ==="
python -u scripts/run_stage3_baseline.py \
  --data data/processed/cardiotox_multitask_splits.csv \
  --split split_scaffold \
  --backend xgboost

echo "=== [2/6] Dual-Stream D-MPNN 5-Ensemble on RTX 4090 (split_scaffold, censored pAC50 floor) ==="
python -u scripts/run_stage3_dual_stream.py \
  --data data/processed/cardiotox_multitask_splits.csv \
  --split split_scaffold \
  --n-ensembles 5 \
  --epochs 40 \
  --batch-size 128 \
  --lr 0.001 \
  --device cuda

echo "=== [3/6] Hybrid Deep+Tree Blend + Conformal (split_scaffold) ==="
python -u scripts/run_stage3_blend.py \
  --data data/processed/cardiotox_multitask_splits.csv \
  --split split_scaffold

echo "=== [4/6] XGBoost Baseline (split_drug_bridge_to_env_ood) ==="
python -u scripts/run_stage3_baseline.py \
  --data data/processed/cardiotox_multitask_splits.csv \
  --split split_drug_bridge_to_env_ood \
  --backend xgboost

echo "=== [5/6] Dual-Stream D-MPNN 5-Ensemble on RTX 4090 (split_drug_bridge_to_env_ood) ==="
python -u scripts/run_stage3_dual_stream.py \
  --data data/processed/cardiotox_multitask_splits.csv \
  --split split_drug_bridge_to_env_ood \
  --n-ensembles 5 \
  --epochs 40 \
  --batch-size 128 \
  --lr 0.001 \
  --device cuda

echo "=== [6/6] Hybrid Deep+Tree Blend + Conformal (split_drug_bridge_to_env_ood) ==="
python -u scripts/run_stage3_blend.py \
  --data data/processed/cardiotox_multitask_splits.csv \
  --split split_drug_bridge_to_env_ood

echo "============================================================"
echo "[$(date)] ALL 6 UPGRADED CLOUD JOBS COMPLETED SUCCESSFULLY!"
echo "============================================================"
