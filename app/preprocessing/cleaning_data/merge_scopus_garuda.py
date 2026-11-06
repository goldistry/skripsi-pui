"""
app/preprocessing/cleaning_data/merge_scopus_garuda.py

Gabung Scopus (630) + Garuda (1610) yang sudah bersih & terverifikasi Petra.
Dedup lintas-sumber: paper sama bisa ada di dua-duanya (Scopus by afiliasi,
Garuda by nama dosen).

Strategi dedup:
  - Cocok by DOI (utama) atau judul-ternormalisasi (untuk DOI kosong).
  - Paper duplikat -> pertahankan baris SCOPUS sebagai basis (metadata lebih
    lengkap: tier, sitasi akurat), TAPI isi kolom kosong Scopus dari Garuda
    (terutama sinta_tier_historis yg cuma ada di Garuda).
  - Tambah kolom 'sumber': scopus / garuda / scopus+garuda.

Input : scopus_petra_only.csv, garuda_petra_only.csv
Output: data_publikasi_merged.csv
"""

import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data" / "publikasi"

SCOPUS_CSV = DATA_DIR / "scopus_petra_only.csv"
GARUDA_CSV = DATA_DIR / "garuda_petra_only.csv"
OUTPUT_CSV = DATA_DIR / "data_publikasi_merged.csv"

# kolom kerja yg dibuang sebelum merge
DROP_COLS = ["_enrich_note", "_abstract_patched"]


def norm_doi(d) -> str:
    if pd.isna(d):
        return ""
    return str(d).replace("https://doi.org/", "").strip().lower()


def norm_judul(t) -> str:
    if pd.isna(t):
        return ""
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


def make_key(row) -> str:
    """Kunci dedup: DOI kalau ada, else judul ternormalisasi."""
    d = norm_doi(row.get("doi"))
    if d:
        return f"doi:{d}"
    j = norm_judul(row.get("judul"))
    return f"judul:{j}" if j else ""


def main():
    s = pd.read_csv(SCOPUS_CSV, encoding="utf-8")
    g = pd.read_csv(GARUDA_CSV, encoding="utf-8")

    s = s.drop(columns=[c for c in DROP_COLS if c in s.columns])
    g = g.drop(columns=[c for c in DROP_COLS if c in g.columns])
    s["sumber"] = "scopus"
    g["sumber"] = "garuda"

    # semua kolom gabungan
    all_cols = list(dict.fromkeys(list(s.columns) + list(g.columns)))
    s = s.reindex(columns=all_cols)
    g = g.reindex(columns=all_cols)

    print("=" * 60)
    print("MERGE SCOPUS + GARUDA")
    print("=" * 60)
    print(f"Scopus: {len(s)} | Garuda: {len(g)}")

    # Peta kunci -> baris Garuda (utk lookup saat lengkapi Scopus)
    g_by_key = {}
    for _, row in g.iterrows():
        k = make_key(row)
        if k and k not in g_by_key:
            g_by_key[k] = row

    merged = []
    garuda_terpakai = set()

    # 1. Scopus sebagai basis; kalau ada padanan Garuda -> lengkapi kolom kosong
    for _, row_s in s.iterrows():
        k = make_key(row_s)
        final = row_s.to_dict()
        if k and k in g_by_key:
            row_g = g_by_key[k]
            # isi kolom kosong Scopus dari Garuda
            for col in all_cols:
                val_s = final.get(col)
                if pd.isna(val_s) or str(val_s).strip() in ("", "nan"):
                    val_g = row_g.get(col)
                    if pd.notna(val_g) and str(val_g).strip() not in ("", "nan"):
                        final[col] = val_g
            final["sumber"] = "scopus+garuda"
            garuda_terpakai.add(k)
        merged.append(final)

    # 2. Garuda yang TIDAK punya padanan Scopus -> masuk apa adanya
    for _, row_g in g.iterrows():
        k = make_key(row_g)
        if k and k in garuda_terpakai:
            continue  # sudah dilebur ke Scopus
        merged.append(row_g.to_dict())

    df = pd.DataFrame(merged)

    print(f"\nDuplikat lintas-sumber (dilebur): {len(garuda_terpakai)}")
    print(f"Total setelah merge: {len(df)}")
    print(f"  (cek: {len(s)} + {len(g)} - {len(garuda_terpakai)} = {len(s)+len(g)-len(garuda_terpakai)})")
    print("\nDistribusi sumber:")
    print(df["sumber"].value_counts().to_string())

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nOutput: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()