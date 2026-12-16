"""Resumable Structure Resolver (DTXSID / CASRN / Drug Name -> SMILES) for ToxCast v4.3 & FDA DICTrank.

Priority order for ToxCast `DTXSID` -> SMILES:
1. Local DSSTox / EPA CompTox Batch Search CSV/XLSX placed anywhere in `data/raw/toxcast/` or `data/raw/screening/`
   (instant, 100% official QSAR-ready SMILES!).
2. Local resumable cache `data/interim/dtxsid_smiles_cache.csv`.
3. Concurrent PubChem PUG-REST batch lookup by `DTXSID` / `CASRN` (cached incrementally every 200 compounds).

Priority order for FDA DICTrank Drug Names -> SMILES:
1. Local curated file or cache `data/interim/dictrank_smiles_cache.csv`.
2. Direct fetch of Broad Institute curated DICTrank SMILES table (`srijitseal/DICTrank`) if reachable.
3. Concurrent PubChem PUG-REST + ChEMBL Molecule API lookup by generic/active ingredient name.
"""

from __future__ import annotations

import logging
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.6, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "CardioExposome-StructureResolver/1.0"})
    return s


def _pubchem_name_to_smiles(session: requests.Session, query: str) -> Optional[str]:
    q = str(query).strip()
    if not q or q.lower() == "nan":
        return None
    enc = urllib.parse.quote(q, safe="")
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{enc}/property/CanonicalSMILES,IsomericSMILES/JSON"
    try:
        r = session.get(url, timeout=12)
        if r.status_code != 200:
            return None
        props = r.json().get("PropertyTable", {}).get("Properties", [])
        if not props:
            return None
        p = props[0]
        return p.get("IsomericSMILES") or p.get("CanonicalSMILES") or p.get("ConnectivitySMILES")
    except Exception:
        return None


def _chembl_pref_name_to_smiles(session: requests.Session, name: str) -> Optional[str]:
    q = str(name).strip()
    if not q or q.lower() == "nan":
        return None
    url = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
    try:
        r = session.get(url, params={"pref_name__iexact": q, "limit": 1}, timeout=12)
        if r.status_code != 200:
            return None
        mols = r.json().get("molecules", [])
        if not mols:
            return None
        structs = mols[0].get("molecule_structures") or {}
        return structs.get("canonical_smiles")
    except Exception:
        return None


def load_local_dtxsid_smiles_tables(search_dirs: Iterable[Path]) -> Dict[str, str]:
    """Scan local directories for any DSSTox / CompTox CSV/TSV/XLSX mapping DTXSID -> SMILES."""
    mapping: Dict[str, str] = {}
    for sdir in search_dirs:
        if not sdir.exists():
            continue
        for p in sorted(list(sdir.glob("*.csv")) + list(sdir.glob("*.tsv")) + list(sdir.glob("*.xlsx"))):
            # Skip huge mc4/mc5 tables and known non-SMILES files
            if any(k in p.name.lower() for k in ["mc4", "mc5", "mc7", "sc1", "assay_", "cytotox", "analytical_qc"]):
                continue
            try:
                if p.suffix.lower() == ".xlsx":
                    df = pd.read_excel(p)
                else:
                    sep = "\t" if p.suffix.lower() == ".tsv" else ","
                    df = pd.read_csv(p, sep=sep, low_memory=False)
            except Exception:
                continue
            col_map = {c.lower().strip(): c for c in df.columns}
            dtx_col = next((col_map[k] for k in col_map if k in {"dtxsid", "dsstox_substance_id"}), None)
            qsar_smi_col = next((col_map[k] for k in col_map if "qsar_ready_smiles" in k), None)
            raw_smi_col = next((col_map[k] for k in col_map if k == "smiles"), None)
            if dtx_col and (qsar_smi_col or raw_smi_col):
                use_cols = [c for c in [dtx_col, qsar_smi_col, raw_smi_col] if c is not None]
                bad_tokens = {"", "nan", "n/a", "na", "-", "none"}
                added = 0
                for _, row in df[use_cols].iterrows():
                    d = str(row[dtx_col]).strip()
                    if not d.startswith("DTXSID"):
                        continue
                    s_qsar = str(row[qsar_smi_col]).strip() if qsar_smi_col else ""
                    s_raw = str(row[raw_smi_col]).strip() if raw_smi_col else ""
                    chosen = s_qsar if s_qsar.lower() not in bad_tokens else (s_raw if s_raw.lower() not in bad_tokens else "")
                    if chosen:
                        mapping.setdefault(d, chosen)
                        added += 1
                logger.info("Loaded %d DTXSID->SMILES mappings from %s.", added, p.name)
    return mapping


def resolve_dictrank_smiles(
    dictrank_xlsx: Path,
    cache_csv: Path,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Resolve SMILES for all unambiguous FDA DICTrank rows and return long-format DataFrame."""
    df = pd.read_excel(dictrank_xlsx)
    cache_csv.parent.mkdir(parents=True, exist_ok=True)

    # Load existing cache if present
    name_to_smi: Dict[str, str] = {}
    if cache_csv.exists():
        cdf = pd.read_csv(cache_csv)
        for k, v in zip(cdf["query_name"].astype(str), cdf["smiles"].fillna("").astype(str)):
            name_to_smi[k] = v

    # Extract clean primary drug name queries
    col_map = {c.lower().strip(): c for c in df.columns}
    concern_col = next((col_map[k] for k in col_map if "dict" in k and "concern" in k), None)
    ing_col = next((col_map[k] for k in col_map if "active ingredient" in k), None)
    gen_col = next((col_map[k] for k in col_map if "generic" in k), None)
    trade_col = next((col_map[k] for k in col_map if "trade" in k), None)

    severity_map = {
        "no": 0.0,
        "no-dict-concern": 0.0,
        "less": 1.0,
        "less-dict-concern": 1.0,
        "most": 2.0,
        "most-dict-concern": 2.0,
    }

    valid_rows = []
    queries_needed = set()
    for idx, r in df.iterrows():
        label_raw = str(r[concern_col]).strip().lower()
        if label_raw not in severity_map:
            continue
        # Prefer Active Ingredient, fallback to Generic Name
        primary_name = str(r[ing_col]).strip() if ing_col and pd.notna(r[ing_col]) else ""
        fallback_name = str(r[gen_col]).strip() if gen_col and pd.notna(r[gen_col]) else ""
        trade_name = str(r[trade_col]).strip() if trade_col and pd.notna(r[trade_col]) else f"DICTrank_{idx}"
        qname = primary_name or fallback_name or trade_name
        # Skip multi-ingredient combination products separated by ";" or "/" for single-molecule QSAR
        if ";" in qname or " / " in qname:
            continue
        valid_rows.append((idx, qname, fallback_name, severity_map[label_raw]))
        if qname not in name_to_smi:
            queries_needed.add((qname, fallback_name))

    if queries_needed:
        logger.info("Resolving SMILES for %d FDA DICTrank drugs via PubChem / ChEMBL...", len(queries_needed))
        session = _make_session()

        def _worker(pair: Tuple[str, str]) -> Tuple[str, str]:
            q1, q2 = pair
            smi = _pubchem_name_to_smiles(session, q1)
            if not smi and q2 and q2 != q1:
                smi = _pubchem_name_to_smiles(session, q2)
            if not smi:
                smi = _chembl_pref_name_to_smiles(session, q1)
            return q1, (smi or "")

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_worker, p) for p in sorted(queries_needed)]
            done = 0
            for fut in as_completed(futs):
                q1, smi = fut.result()
                name_to_smi[q1] = smi
                done += 1
                if done % 150 == 0 or done == len(futs):
                    logger.info("  DICTrank SMILES progress: %d / %d", done, len(futs))

        pd.DataFrame(
            [{"query_name": k, "smiles": v} for k, v in sorted(name_to_smi.items())]
        ).to_csv(cache_csv, index=False, encoding="utf-8-sig")

    long_rows = []
    resolved_cnt = 0
    for idx, qname, _, sev in valid_rows:
        smi = name_to_smi.get(qname, "").strip()
        if not smi:
            continue
        resolved_cnt += 1
        long_rows.append(
            {
                "raw_smiles": smi,
                "compound_name": qname,
                "endpoint": "dictrank_class",
                "assay_id": "fda_dictrank_binary",
                "task_type": "classification",
                "value": 1.0 if sev >= 1.0 else 0.0,
                "ac50_uM": float("nan"),
                "domain_hint": "drug",
                "source_db": "fda_dictrank",
                "raw_record_id": f"dictrank_{idx}",
            }
        )
        long_rows.append(
            {
                "raw_smiles": smi,
                "compound_name": qname,
                "endpoint": "dictrank_severity",
                "assay_id": "fda_dictrank_severity",
                "task_type": "classification",
                "value": sev,
                "ac50_uM": float("nan"),
                "domain_hint": "drug",
                "source_db": "fda_dictrank",
                "raw_record_id": f"dictrank_{idx}",
            }
        )

    logger.info("Resolved %d / %d single-ingredient FDA DICTrank drugs to SMILES.", resolved_cnt, len(valid_rows))
    return pd.DataFrame(long_rows)
