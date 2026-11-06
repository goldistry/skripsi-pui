import pandas as pd
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data" / "publikasi"

def norm_doi(d):
    if pd.isna(d): return ""
    return str(d).replace("https://doi.org/", "").strip().lower()
def to_int(x):
    try: return int(float(x))
    except: return 0
def is_empty_abstract(t):
    """Kosong/sampah. Hitung huruf Latin + karakter Han (Mandarin)."""
    if pd.isna(t): return True
    s = str(t).strip().lower()
    if s in ("", "none", "null", "na", "n/a", "nan"): return True
    return (len(re.sub(r"[^a-z]", "", s)) + len(re.findall(r"[\u4e00-\u9fff]", s))) < 10

# =========================================================
# BAGIAN 1: OpenAlex MURNI (2077 yg cocok dosen)
# =========================================================
oa_matched = pd.read_csv(DATA_DIR / "openalex_matched_dosen.csv")
oa_matched["_cit"] = oa_matched["total_kutipan"].apply(to_int)

print("="*60)
print("OPENALEX MURNI (2077 cocok dosen)")
print("="*60)
print(f"Total: {len(oa_matched)}")
print(f"  citation > 0 : {(oa_matched['_cit']>0).sum()}")
print(f"  citation = 0 : {(oa_matched['_cit']==0).sum()}")
print(f"  abstract KOSONG : {oa_matched['abstract'].apply(is_empty_abstract).sum()}")
print(f"  abstract ADA    : {(~oa_matched['abstract'].apply(is_empty_abstract)).sum()}")

# =========================================================
# BAGIAN 2: SCOPUS+GARUDA (2185) -- citation Scopus vs OpenAlex
# =========================================================
merged = pd.read_csv(DATA_DIR / "data_publikasi_merged.csv")
oa_full = pd.read_csv(DATA_DIR / "data_publikasi_petra_20260828_1453.csv")

# peta DOI -> citation OpenAlex (dari file OA lengkap)
oa_full["_doi"] = oa_full["doi"].apply(norm_doi)
oa_cit = {r["_doi"]: to_int(r.get("total_kutipan")) for _, r in oa_full.iterrows() if r["_doi"]}

merged["_doi"] = merged["doi"].apply(norm_doi)
merged["_cit_scopus"] = merged["total_kutipan"].apply(to_int)          # citation asli (Scopus / Garuda=0)
merged["_cit_oa"] = merged["_doi"].apply(lambda d: oa_cit.get(d))      # None kalau tak ada di OA

print("\n" + "="*60)
print("SCOPUS+GARUDA (2185)")
print("="*60)
print(f"Total: {len(merged)}")
print(f"  abstract KOSONG : {merged['abstract'].apply(is_empty_abstract).sum()}")
print(f"  abstract ADA    : {(~merged['abstract'].apply(is_empty_abstract)).sum()}")

# Citation dari Scopus (data kita)
print(f"\n[Citation Scopus]")
print(f"  > 0 : {(merged['_cit_scopus']>0).sum()}")
print(f"  = 0 : {(merged['_cit_scopus']==0).sum()}  (Garuda hardcode 0 + Scopus yg belum disitasi)")

# Citation dari OpenAlex (lookup by DOI)
punya_oa = merged["_cit_oa"].notna()
print(f"\n[Citation OpenAlex (lookup by DOI)]")
print(f"  ada di OpenAlex     : {punya_oa.sum()}")
print(f"  TIDAK ada di OpenAlex: {(~punya_oa).sum()}")
print(f"  di antara yg ada, citation >0: {(merged['_cit_oa'].fillna(0)>0).sum()}")

# SALING MELENGKAPI
scopus_ada = merged["_cit_scopus"] > 0
oa_ada = merged["_cit_oa"].fillna(0) > 0

print(f"\n[SALING MELENGKAPI]")
print(f"  Scopus>0 DAN OpenAlex>0 (dua-duanya ada): {(scopus_ada & oa_ada).sum()}")
print(f"  Scopus>0 TAPI OpenAlex=0/tak-ada        : {(scopus_ada & ~oa_ada).sum()}  <- hilang kalau pakai OA murni")
print(f"  OpenAlex>0 TAPI Scopus=0                : {(~scopus_ada & oa_ada).sum()}  <- Garuda diselamatkan OA")
print(f"  NOL di dua-duanya                       : {(~scopus_ada & ~oa_ada).sum()}  <- citation memang tak ada")

# Skenario gabungan (ambil max)
merged["_cit_best"] = merged.apply(lambda r: max(r["_cit_scopus"], r["_cit_oa"] if pd.notna(r["_cit_oa"]) else 0), axis=1)
print(f"\n[Kalau CAMPUR (ambil terbesar Scopus vs OpenAlex)]")
print(f"  citation > 0 : {(merged['_cit_best']>0).sum()}")
print(f"  citation = 0 : {(merged['_cit_best']==0).sum()}")