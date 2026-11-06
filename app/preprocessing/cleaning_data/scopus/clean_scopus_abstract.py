import pandas as pd, re
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parents[3]
s = pd.read_csv(BASE_DIR / "data" / "publikasi" / "scopus_petra_only.csv")
g = pd.read_csv(BASE_DIR / "data" / "publikasi" / "garuda_petra_only.csv")

def norm_doi(d):
    if pd.isna(d): return ""
    return str(d).replace("https://doi.org/","").strip().lower()

s_doi = set(norm_doi(d) for d in s["doi"] if norm_doi(d))
g_doi = set(norm_doi(d) for d in g["doi"] if norm_doi(d))
print(f"DOI sama di Scopus & Garuda: {len(s_doi & g_doi)}")

# judul mirip (untuk yg DOI kosong/beda)
def norm_j(t): return re.sub(r"[^a-z0-9]","",str(t).lower())
s_jud = set(norm_j(t) for t in s["judul"])
g_jud = set(norm_j(t) for t in g["judul"])
print(f"Judul (dinormalisasi) sama persis: {len(s_jud & g_jud)}")