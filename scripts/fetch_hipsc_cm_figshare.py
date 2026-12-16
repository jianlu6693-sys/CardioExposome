"""Locate exact Burnett 2021 (tx1c00203_si_002..008) & PubChem/Figshare hiPSC-CM ToxCast spreadsheets."""
import json
import ssl
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "hipsc_cm"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CTX = ssl.create_default_context()
HDR = {"User-Agent": "Mozilla/5.0"}

def get_json(url: str):
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=20, context=CTX) as r:
        return json.loads(r.read().decode("utf-8"))

# 1. Probe Figshare IDs around 16509365 (ACS SI files are minted in bursts!)
for aid in range(16509362, 16509405):
    try:
        det = get_json(f"https://api.figshare.com/v2/articles/{aid}")
        doi = str(det.get("doi") or "")
        ttl = str(det.get("title") or "")
        if "1c00203" in doi or "Cardiotoxicity" in ttl or "ToxCast" in ttl:
            print(f"MATCH ID={aid} | DOI={doi}")
            for f in det.get("files", []):
                print(f"  FILE: {f['name']} ({f['size']/1024:.1f} KB) -> {f['download_url']}")
                if any(f["name"].lower().endswith(e) for e in (".xlsx", ".xls", ".csv", ".zip", ".txt")):
                    dest = OUT_DIR / f["name"]
                    if not dest.exists():
                        req = urllib.request.Request(f["download_url"], headers=HDR)
                        with urllib.request.urlopen(req, timeout=60, context=CTX) as resp, open(dest, "wb") as fp:
                            fp.write(resp.read())
                        print(f"    -> Downloaded {dest.name} ({dest.stat().st_size/1024:.1f} KB)")
    except Exception:
        continue

# 2. Also query Figshare directly for "tx1c00203" and "Blanchette" and "Sirenko"
for q in ["tx1c00203", "Blanchette cardiomyocytes", "Burnett ToxCast cardiomyocytes", "Sirenko cardiomyocytes"]:
    try:
        req = urllib.request.Request(
            "https://api.figshare.com/v2/articles/search",
            data=json.dumps({"search_for": q, "page_size": 10}).encode("utf-8"),
            headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20, context=CTX) as r:
            hits = json.loads(r.read().decode("utf-8"))
        for h in hits:
            det = get_json(f"https://api.figshare.com/v2/articles/{h['id']}")
            for f in det.get("files", []):
                if any(f["name"].lower().endswith(e) for e in (".xlsx", ".xls", ".csv", ".zip")):
                    print(f"SEARCH[{q}] ID={h['id']} | {det.get('doi')} | {f['name']} ({f['size']/1024:.1f} KB) -> {f['download_url']}")
                    if any(k in (det.get("title","") + str(det.get("doi","")) + f["name"]).lower() for k in ("1c00203", "cardiomyocyte", "toxcast", "burnett", "blanchette")):
                        dest = OUT_DIR / f"fs_{h['id']}_{f['name']}"
                        if not dest.exists() and f["size"] < 40_000_000:
                            try:
                                req2 = urllib.request.Request(f["download_url"], headers=HDR)
                                with urllib.request.urlopen(req2, timeout=60, context=CTX) as resp, open(dest, "wb") as fp:
                                    fp.write(resp.read())
                                print(f"    -> Downloaded {dest.name} ({dest.stat().st_size/1024:.1f} KB)")
                            except Exception as e2:
                                print(f"    -> Download err: {e2}")
    except Exception as e:
        print(f"Search {q} err: {e}")
