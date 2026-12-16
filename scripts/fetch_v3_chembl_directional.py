"""Fetch Pharmacologically Directional ChEMBL Datasets for CardioExposome v3:
1. `htr2b_valvulopathy` (CHEMBL1833): Human 5-HT2B receptor AGONISM (valvular heart disease & PAH)
   - Active (1): Confirmed 5-HT2B agonist (standard_type == 'EC50' or action_type == 'AGONIST') with AC50 <= 10 uM
   - Inactive (0): Weak/inactive EC50 > 10 uM OR confirmed antagonist/non-agonist
2. `sympathomimetic_agonist` (ADRB1 CHEMBL213, ADRB2 CHEMBL210, ADRA1A CHEMBL229, AGTR1 CHEMBL227):
   - Defuses the beta-blocker / ARB pharmacological landmine!
   - Active (1): Strictly functional AGONIST (standard_type == 'EC50' and NOT antagonist/blocker/inverse-agonist) with EC50 <= 10 uM
   - Inactive (0): Confirmed weak/inactive EC50 > 10 uM OR confirmed beta-blocker/ARB ANTAGONIST (action_type == 'ANTAGONIST' or standard_type in ('IC50','Ki') antagonist assay), ensuring metoprolol/propranolol/losartan/valsartan are explicitly taught as class 0!
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "raw" / "chembl_v3_directional"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "CardioExposome-v3/1.0 (Academic Toxicology)", "Accept": "application/json"}

ANTAG_RX = re.compile(r"\b(antagonis\w*|block\w*|inhibit\w*|inverse\s+agonis\w*|displacement|binding\s+affinity)\b", re.I)
AGON_RX = re.compile(r"\b(agonis\w*|activat\w*|stimulat\w*|camp\s+accumul|camp\s+produc|ip1|calcium\s+flux|beta-?arrestin|functional\s+activity)\b", re.I)


def fetch_chembl_activities(target_id: str, standard_types: List[str], max_records: int = 8000) -> List[Dict]:
    rows: List[Dict] = []
    for st in standard_types:
        offset = 0
        limit = 1000
        while offset < max_records:
            qs = urllib.parse.urlencode({
                "target_chembl_id": target_id,
                "standard_type": st,
                "pchembl_value__isnull": "false",
                "limit": limit,
                "offset": offset,
            })
            url = f"https://www.ebi.ac.uk/chembl/api/data/activity.json?{qs}"
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers=HEADERS)
                    with urllib.request.urlopen(req, timeout=30) as r:
                        data = json.loads(r.read().decode("utf-8"))
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"  WARN {target_id} {st} offset={offset}: {e}", flush=True)
                        data = {"activities": []}
                    time.sleep(1.5)
            acts = data.get("activities", [])
            if not acts:
                break
            rows.extend(acts)
            offset += len(acts)
            if len(acts) < limit or not data.get("page_meta", {}).get("next"):
                break
        print(f"  Fetched {target_id} [{st}]: cumulative {len(rows)} rows", flush=True)
    return rows


def process_directional_target(target_name: str, target_id: str, axis: str) -> pd.DataFrame:
    # Fetch ALL EC50 (functional agonism) + sample of IC50/Ki (confirmed antagonists as class-0 negative controls!)
    acts_ec50 = fetch_chembl_activities(target_id, ["EC50"], max_records=6000)
    acts_antag = fetch_chembl_activities(target_id, ["IC50", "Ki"], max_records=3000)

    records = []
    for a in acts_ec50 + acts_antag:
        smi = a.get("canonical_smiles")
        if not smi:
            continue
        st = str(a.get("standard_type") or "").upper()
        rel = str(a.get("standard_relation") or "=")
        if rel not in ("=", "<", "<=", ">", ">="):
            continue
        pchem = a.get("pchembl_value")
        try:
            pchem_f = float(pchem)
        except (TypeError, ValueError):
            continue
        if not (3.0 <= pchem_f <= 12.0):
            continue
        ac50_uM = 10.0 ** (6.0 - pchem_f)
        act_type = str((a.get("action_type") or {}).get("action_type", "") if isinstance(a.get("action_type"), dict) else (a.get("action_type") or "")).upper()
        desc = str(a.get("assay_description") or "")
        atype = str(a.get("assay_type") or "").upper()

        # Strict directional classification:
        is_explicit_antag = ("ANTAGONIST" in act_type) or ("INVERSE" in act_type) or ("BLOCKER" in act_type) or ("INHIBITOR" in act_type)
        is_explicit_agon = ("AGONIST" in act_type) and ("ANTAGONIST" not in act_type) and ("INVERSE" not in act_type)
        desc_antag = bool(ANTAG_RX.search(desc)) and not bool(AGON_RX.search(desc))
        desc_agon = bool(AGON_RX.search(desc)) and not bool(re.search(r"\b(antagonis\w*|block\w*|inhibit\w*)\b", desc, re.I))

        if st == "EC50":
            if is_explicit_antag or desc_antag:
                role = "antagonist_control"
            elif is_explicit_agon or desc_agon or atype == "F":
                # True functional EC50 agonist!
                role = "agonist"
            else:
                continue  # ambiguous EC50 without functional/agonist context -> drop!
        else:
            # IC50 / Ki: ONLY retain explicit antagonists/blockers as confirmed non-agonist negative controls (class 0)!
            if is_explicit_antag or bool(re.search(r"\b(antagonis\w*|block\w*|inverse\s+agonis\w*)\b", desc, re.I)):
                role = "antagonist_control"
            else:
                continue  # unannotated binding Ki could be agonist or antagonist -> drop for zero contamination!

        if role == "agonist":
            is_active = 1 if (ac50_uM <= 10.0 and rel in ("=", "<", "<=")) else 0
            pac50_val = pchem_f if is_active == 1 else np.nan
        else:
            # Confirmed antagonist / blocker -> strictly class 0 (NOT a cardiotoxic agonist!)
            is_active = 0
            pac50_val = np.nan

        records.append({
            "raw_smiles": smi,
            "compound_name": str(a.get("molecule_pref_name") or a.get("molecule_chembl_id") or ""),
            "molecule_chembl_id": str(a.get("molecule_chembl_id") or ""),
            "target_name": target_name,
            "target_chembl_id": target_id,
            "axis": axis,
            "standard_type": st,
            "action_type": act_type,
            "directional_role": role,
            "class_label": is_active,
            "pac50": pac50_val,
            "ac50_uM": ac50_uM if is_active == 1 else np.nan,
            "assay_id": str(a.get("assay_chembl_id") or ""),
            "domain_hint": "drug",
            "source_db": "chembl_v3_directional",
        })

    df = pd.DataFrame(records)
    print(f"  => {target_name} ({axis}): {len(df)} clean directional rows | agonists_active={(df['class_label']==1).sum()} | non_agonist_neg={(df['class_label']==0).sum()}", flush=True)
    return df


def main() -> None:
    print("=== Fetching Pharmacologically Directional ChEMBL Targets for CardioExposome v3 ===", flush=True)
    specs = [
        ("HTR2B", "CHEMBL1833", "htr2b_valvulopathy"),
        ("ADRB1", "CHEMBL213", "sympathomimetic_agonist"),
        ("ADRB2", "CHEMBL210", "sympathomimetic_agonist"),
        ("ADRA1A", "CHEMBL229", "sympathomimetic_agonist"),
        ("AGTR1", "CHEMBL227", "sympathomimetic_agonist"),
    ]
    all_dfs = []
    for tname, tid, ax in specs:
        df_t = process_directional_target(tname, tid, ax)
        df_t.to_csv(OUT_DIR / f"chembl_directional_{tname.lower()}.csv", index=False)
        all_dfs.append(df_t)

    full = pd.concat(all_dfs, ignore_index=True)
    full.to_csv(OUT_DIR / "chembl_v3_directional_all.csv", index=False)

    # Pharmacological sanity audit: verify cardioprotective beta-blockers/ARBs are class 0 & isoprenaline/epinephrine are class 1!
    print("\n=== Pharmacological Sanity Audit (Protective Antagonists MUST be 0; Agonists MUST be 1) ===", flush=True)
    check_drugs = ["PROPRANOLOL", "METOPROLOL", "ATENOLOL", "CARVEDILOL", "LOSARTAN", "VALSARTAN", "ISOPRENALINE", "EPINEPHRINE", "NOREPINEPHRINE", "DOBUTAMINE", "FENFLURAMINE", "PERGOLIDE", "CABERGOLINE", "SEROTONIN"]
    for nm in check_drugs:
        sub = full[full["compound_name"].str.upper().str.contains(nm, na=False)]
        if len(sub):
            print(f"  {nm:16s} | n={len(sub):3d} | axes={sub['axis'].unique().tolist()} | roles={sub['directional_role'].unique().tolist()} | class_labels={sorted(sub['class_label'].unique().tolist())}")


if __name__ == "__main__":
    main()
