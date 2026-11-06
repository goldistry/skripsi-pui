# import pandas as pd
# import re
# from pathlib import Path
# BASE_DIR = Path(__file__).resolve().parents[2]
# df = pd.read_csv(BASE_DIR / "data" / "publikasi" / "data_publikasi_merged.csv")

# def norm(t):
#     return re.sub(r'[^a-z0-9]', '', str(t).lower())

# df["_judul_norm"] = df["judul"].apply(norm)
# dup = df[df["_judul_norm"].duplicated(keep=False) & (df["_judul_norm"] != "")]
# print(f"Baris dengan judul (dinormalisasi) sama persis: {len(dup)}")
# if len(dup) > 0:
#     print(dup.sort_values("_judul_norm")[["paper_id", "judul", "scopus_tier_akhir", "sinta_tier_historis"]].head(20).to_string())



import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
df = pd.read_csv(BASE_DIR / "data" / "publikasi" / "data_publikasi_merged.csv")

print("="*60)
print("CEK #2: AFILIASI GARUDA (pastikan yatim Garuda benar Petra)")
print("="*60)
# afiliasi_garuda cuma terisi utk baris dari Garuda
afil = df["afiliasi_garuda"].fillna("(kosong/dari Scopus)")
print(afil.value_counts().head(30).to_string())
print(f"\nTotal nilai afiliasi unik: {df['afiliasi_garuda'].nunique()}")

# Cek berapa yang afiliasinya TIDAK mengandung 'petra'/'pcu'
punya_afil = df[df["afiliasi_garuda"].notna() & (df["afiliasi_garuda"].astype(str).str.strip() != "")]
non_petra = punya_afil[~punya_afil["afiliasi_garuda"].astype(str).str.lower().str.contains("petra|pcu", na=False)]
print(f"\nBaris Garuda yang afiliasinya TIDAK ada 'petra'/'pcu': {len(non_petra)} dari {len(punya_afil)}")
if len(non_petra) > 0:
    print("Contoh afiliasi non-Petra (cek apakah ini bocor / salah tangkap):")
    print(non_petra["afiliasi_garuda"].value_counts().head(15).to_string())

print("\n" + "="*60)
print("CEK #3: KUALITAS DATA (field yang mungkin default/kosong)")
print("="*60)

# Pisahkan sumber: Scopus (scopus_tier_akhir bukan 'Yatim Garuda') vs Yatim Garuda
is_yatim = df["scopus_tier_akhir"] == "Yatim Garuda"
print(f"Total: {len(df)} | Yatim Garuda: {is_yatim.sum()} | Dari Scopus/merged: {(~is_yatim).sum()}")

print("\n--- total_kutipan (distribusi) ---")
print(df["total_kutipan"].value_counts(dropna=False).head(10).to_string())
# khusus yatim garuda
print(f"\n  Yatim Garuda dgn total_kutipan '0' atau kosong: "
      f"{df[is_yatim]['total_kutipan'].astype(str).isin(['0','0.0','','nan']).sum()} dari {is_yatim.sum()}")

print("\n--- tipe_publikasi (distribusi) ---")
print(df["tipe_publikasi"].value_counts(dropna=False).to_string())

print("\n--- tgl_publikasi kosong ---")
tgl_kosong = df["tgl_publikasi"].isna() | (df["tgl_publikasi"].astype(str).str.strip().isin(["", "nan"]))
print(f"tgl_publikasi kosong: {tgl_kosong.sum()} dari {len(df)}")
print(f"  di antaranya yatim Garuda: {(tgl_kosong & is_yatim).sum()}")

print("\n--- tahun kosong ---")
thn_kosong = df["tahun"].isna() | (df["tahun"].astype(str).str.strip().isin(["", "nan"]))
print(f"tahun kosong: {thn_kosong.sum()}")

print("\n--- abstract kosong (sebelum patch OpenAlex) ---")
abs_kosong = df["abstract"].isna() | (df["abstract"].astype(str).str.strip().isin(["", "nan"]))
print(f"abstract kosong: {abs_kosong.sum()} dari {len(df)}")
print(f"  di antaranya yatim Garuda: {(abs_kosong & is_yatim).sum()}")