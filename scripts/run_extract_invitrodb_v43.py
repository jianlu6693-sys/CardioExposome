"""Run streaming EPA invitrodb v4.3 curation (MC5-6 + Analytical QC + Cytotoxicity Burst Z-score)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1_data.parse_invitrodb_v43 import extract_invitrodb_v43_curated


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    with open(REPO_ROOT / "configs" / "stage1_config.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    tox_dir = REPO_ROOT / "data" / "raw" / "toxcast"
    interim_dir = REPO_ROOT / "data" / "interim"
    _, summary = extract_invitrodb_v43_curated(tox_dir, interim_dir, cfg)
    print("\n================ INVITRODB V4.3 CURATION SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
