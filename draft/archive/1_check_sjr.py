import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
SJR_PATH = BASE_DIR / "data" / "referensi" / "sjr_2025.csv"

df_sjr = pd.read_csv(SJR_PATH, sep=";", decimal=",", encoding="utf-8")

print("--- Kolom yang tersedia ---")
print(df_sjr.columns.tolist())

print("\n--- Distribusi nilai kolom Type (seluruh file) ---")
print(df_sjr["Type"].value_counts())

print(f"\nTotal baris di SJR CSV: {len(df_sjr)}")


# Filter subset SJR yang bertipe conference/proceedings
df_sjr_conf = df_sjr[df_sjr["Type"].str.lower() == "conference and proceedings"]

# Pecah kolom Issn SJR jadi list bersih per baris (formatnya "15424863, 00079235")
def parse_issn_sjr(issn_str):
    if pd.isna(issn_str):
        return set()
    # Hapus spasi dan tanda hubung dari SCImago (untuk berjaga-jaga jika ada)
    return {x.strip().replace("-", "") for x in str(issn_str).split(",") if x.strip()}

set_issn_sjr_conf = set()
for issn_str in df_sjr_conf["Issn"]:
    set_issn_sjr_conf.update(parse_issn_sjr(issn_str))

print(f"Total ISSN unik di SJR kategori 'Conference and Proceedings': {len(set_issn_sjr_conf)}")

DATA_PUBLIKASI_PATH = BASE_DIR / "data" / "publikasi" / "data_publikasi_petra_20260828_0950.csv"
df_clean = pd.read_csv(DATA_PUBLIKASI_PATH, encoding="utf-8")

# Cek overlap dengan 62 baris conference dari data OpenAlex Anda
df_conf_openalex = df_clean[df_clean["tipe_sumber"] == "conference"]
n_ada_issn = (df_conf_openalex["issn_all"].fillna("") != "").sum()
print(f"Dari 62 baris conference, yang punya ISSN: {n_ada_issn}")
print(df_conf_openalex[["judul", "jurnal", "issn_all"]].head(10))

def parse_issn_sjr_semua(issn_str):
    if pd.isna(issn_str):
        return set()
    return {x.strip().replace("-", "") for x in str(issn_str).split(",") if x.strip()}

set_issn_sjr_semua = set()
for issn_str in df_sjr["Issn"]:
    set_issn_sjr_semua.update(parse_issn_sjr_semua(issn_str))

def ada_issn_cocok_semua(issn_all_str):
    if pd.isna(issn_all_str) or issn_all_str == "":
        return False
    # Split dengan titik koma, hapus spasi, hapus tanda hubung
    issn_publikasi = {x.strip().replace("-", "") for x in str(issn_all_str).split(";") if x.strip()}
    return len(issn_publikasi & set_issn_sjr_semua) > 0

def ada_issn_cocok(issn_all_str):
    if pd.isna(issn_all_str) or issn_all_str == "":
        return False
    # Split dengan titik koma, hapus spasi, hapus tanda hubung
    issn_publikasi = {x.strip().replace("-", "") for x in str(issn_all_str).split(";") if x.strip()}
    return len(issn_publikasi & set_issn_sjr_conf) > 0
    
df_conf_openalex = df_conf_openalex.copy()
df_conf_openalex["cocok_sjr_conference"] = df_conf_openalex["issn_all"].apply(ada_issn_cocok)

n_cocok = df_conf_openalex["cocok_sjr_conference"].sum()
n_total = len(df_conf_openalex)
print(f"\nDari {n_total} publikasi bertipe conference:")
print(f"  - Cocok ISSN dengan SJR 'Conference and Proceedings' : {n_cocok}")
print(f"  - Tidak cocok (perlu fallback / dianggap tanpa tier)  : {n_total - n_cocok}")