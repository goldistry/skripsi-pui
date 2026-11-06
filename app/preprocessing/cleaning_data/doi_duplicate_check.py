"""
preprocessing/cleaning_data/doi_duplicate_check.py

Cek (read-only) baris dengan DOI duplikat pada corpus. Menormalkan DOI
dengan membuang suffix versi (.v1, .v2, dst) sebelum membandingkan --
supaya versi berbeda dari karya yang sama (mis. techrxiv.16649947 vs
techrxiv.16649947.v1) ikut terdeteksi.

CATATAN: script ini TIDAK menghapus apa pun, hanya menandai untuk review
manual. Kasus preprint-vs-published yang DOI-nya beda total (mis.
10.20944/preprints... vs 10.3390/...) TIDAK tertangkap di sini -- itu perlu
deteksi berbasis judul+penulis (lihat preprint_duplicate_check.py).
"""

import re
from pathlib import Path

import pandas as pd

# preprocessing/cleaning_data/doi_duplicate_check.py
#   .parents[0] = cleaning_data
#   .parents[1] = preprocessing
#   .parents[2] = app
#   .parents[3] = project root
BASE_DIR = Path(__file__).resolve().parents[3]

INPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_dengan_deteksi_bahasa.csv"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_CSV = REVIEW_DIR / "review_doi_duplicate.csv"


def normalize_doi(doi):
    """
    Buang suffix versi (.v1, .v2, dst) dari DOI supaya versi berbeda dari
    karya yang sama terdeteksi sebagai duplikat. TIDAK menangani kasus
    preprint-vs-published yang DOI-nya beda total (itu perlu deteksi
    judul+penulis, lihat preprint_duplicate_check.py).
    """
    if not isinstance(doi, str):
        return doi
    return re.sub(r"\.v\d+$", "", doi.strip())


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")

    df["doi_normalized"] = df["doi"].apply(normalize_doi)

    # Baris terlibat duplikat DOI (setelah normalisasi versi). DOI kosong
    # dikecualikan supaya tidak salah dianggap "duplikat satu sama lain".
    duplicate_mask = (
        df["doi_normalized"].duplicated(keep=False)
        & df["doi_normalized"].notna()
        & (df["doi_normalized"] != "")
    )
    df_duplicate = df[duplicate_mask]
    n_duplicate = len(df_duplicate)

    print(f"Baris dengan DOI duplikat (setelah normalisasi versi): {n_duplicate}")

    if n_duplicate == 0:
        print("Tidak ada DOI duplikat. Tidak ada file review yang dibuat.")
        return

    # Cuplikan di terminal (dibatasi supaya tidak memenuhi layar)
    print("\nRincian data duplikat (judul, DOI, tahun):")
    print(df_duplicate[["doi", "doi_normalized", "judul", "tahun"]].head(20).to_string(index=False))

    # Simpan lengkap, diurutkan by doi_normalized supaya pasangan duplikat
    # berdekatan dan mudah direview manual.
    df_duplicate.sort_values(by="doi_normalized").to_csv(
        OUTPUT_CSV, index=False, encoding="utf-8"
    )
    print(f"\nData duplikat lengkap tersimpan di:\n{OUTPUT_CSV}")
    print("Buka file ini untuk review manual sebelum memutuskan penghapusan.")


if __name__ == "__main__":
    main()