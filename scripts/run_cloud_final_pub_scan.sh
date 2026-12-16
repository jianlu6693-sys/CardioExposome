#!/usr/bin/env bash
set -euo pipefail
cd /root/cardiotoxome
source /usr/local/miniconda3/bin/activate py312

echo "=== [1/2] Running RTX 4090 Dark-Matter Scan with NORMAN SusDat 2025 + Blood Exposome + EPA SEEM3 ==="
python -u scripts/run_stage2_to_stage4_darkmatter_scan.py --device cuda

echo "=== [2/2] Running Real EPA CRAN R httk 3.0.1 Split-Route IVIVE + Real SEEM3 BER ==="
export PATH="/usr/local/miniconda3/envs/r_httk/bin:$PATH"
python -u scripts/run_stage4_r_httk_real.py

echo "=== FINAL PUBLICATION SCAN COMPLETE ==="
