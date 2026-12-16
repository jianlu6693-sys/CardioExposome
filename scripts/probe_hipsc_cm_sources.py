"""Probe NCBI PMC, GitHub, and Figshare for public Rusyn/Chiu/Sirenko human hiPSC-CM ToxCast datasets."""
import json
import re
import urllib.parse
import urllib.request

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CardioExposome/3.0"}

def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode("utf-8", "ignore")

# 1. NCBI E-utilities PMC search
pmcs = ["PMC8363519", "PMC5734940"]
try:
    q = urllib.parse.quote('("iPSC"[All Fields] OR "hiPSC"[All Fields]) AND cardiomyocytes[All Fields] AND (ToxCast[All Fields] OR Tox21[All Fields])')
    es = json.loads(fetch(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pmc&term={q}&retmax=15&retmode=json"))
    for pid in es["esearchresult"]["idlist"]:
        p = f"PMC{pid}" if not str(pid).startswith("PMC") else str(pid)
        if p not in pmcs:
            pmcs.append(p)
    print("NCBI PMC hits:", pmcs)
except Exception as e:
    print("NCBI esearch err:", e)

# 2. Check PMC supplementary file links
for pmc in pmcs[:12]:
    try:
        html = fetch(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/")
        links = sorted(set(re.findall(r'href="([^"]+\.(?:xlsx|xls|csv|zip))"', html, flags=re.I)))
        title_m = re.search(r"<title>([^<]+)</title>", html, flags=re.I)
        ttl = title_m.group(1)[:80] if title_m else ""
        if links:
            print(f"\n[{pmc}] {ttl}")
            for ln in links[:10]:
                print("  ", ln)
    except Exception as e:
        print(f"[{pmc}] err: {e}")

# 3. GitHub search
try:
    gh = json.loads(fetch("https://api.github.com/search/repositories?q=cardiomyocyte+ToxCast+OR+hiPSC+cardiotoxicity&per_page=10"))
    print(f"\nGitHub repos ({len(gh.get('items', []))}):")
    for it in gh.get("items", []):
        print(" ", it["full_name"], "|", (it.get("description") or "")[:90])
except Exception as e:
    print("GitHub err:", e)
