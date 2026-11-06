import pandas as pd
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
df_garuda = pd.read_csv(BASE_DIR / "data" / "publikasi" / "MASTER_GARUDA_SINTA_FINAL_20260920_2052.csv")
BASE_DIR = Path(__file__).resolve().parents[3]
df_jurnal = pd.read_csv(BASE_DIR / "data" / "publikasi" / "jurnal_internal_petra.csv")

def norm(s):
    if not isinstance(s, str): return ""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9@]", " ", s.lower())).strip()

# nama jurnal Petra yg sudah ada di daftar (dinormalisasi)
jurnal_terdaftar = set(df_jurnal["nama_jurnal"].apply(norm))

# publikasi Garuda yg PENERBITNYA menyebut Petra (kriteria ketat)
petra_garuda = df_garuda[df_garuda["penerbit"].astype(str).str.contains("petra", case=False, na=False)]

# jurnal Petra (dari penerbit) yg BELUM ada di daftar
belum_terdaftar = {}
for _, r in petra_garuda.iterrows():
    nj = norm(r.get("jurnal", ""))
    if nj and nj not in jurnal_terdaftar:
        belum_terdaftar[nj] = belum_terdaftar.get(nj, 0) + 1

print(f"Jurnal Petra (penerbit Petra) di Garuda yg BELUM ada di daftar 31:")
for nj, jml in sorted(belum_terdaftar.items(), key=lambda x: -x[1]):
    print(f"  {jml:3d} publikasi | {nj}")
print(f"\nTotal jurnal baru: {len(belum_terdaftar)}")