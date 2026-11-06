"""
app/preprocessing/cleaning_data/strip_abstract_header.py

Alat sekali-pakai: buang kata "Abstract"/"Abstrak"/"摘要" yang muncul sebagai
HEADER di AWAL kolom abstract, LANGSUNG pada file hasil deteksi bahasa
(tanpa mengulang clean_corpus + lang_detection).

Aman dilakukan di sini karena pembersihan header awal TIDAK mengubah hasil
deteksi bahasa yang sudah ada -- kata "Abstract" di depan tidak memengaruhi
bahasa dominan / status bilingual. Kolom abstract inilah yang nanti dibaca
translate.py, jadi membersihkannya di sini sudah cukup.

Hanya menyentuh AWAL teks -- marker di tengah (pemisah bilingual) tidak
disentuh.
"""

import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from language_utils import strip_leading_abstract_header

DATA_PATH = BASE_DIR / "data" / "publikasi" / "data_publikasi_dengan_deteksi_bahasa.csv"


def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8")

    # Hitung berapa yang berubah (untuk verifikasi)
    before = df["abstract"].astype(str).copy()
    df["abstract"] = df["abstract"].apply(strip_leading_abstract_header)
    df["judul"] = df["judul"].apply(strip_leading_abstract_header)

    n_changed = (before != df["abstract"].astype(str)).sum()
    print(f"Abstract yang headernya dibersihkan: {n_changed} dari {len(df)}")

    # Tampilkan beberapa contoh yang berubah untuk dicek
    changed_mask = before != df["abstract"].astype(str)
    if changed_mask.any():
        print("\nContoh (sebelum -> sesudah, 60 char pertama):")
        for i in df[changed_mask].index[:8]:
            print(f"  SEBELUM: {before[i][:60]!r}")
            print(f"  SESUDAH: {df.loc[i, 'abstract'][:60]!r}\n")

    df.to_csv(DATA_PATH, index=False, encoding="utf-8")
    print(f"Tersimpan (ditimpa): {DATA_PATH}")


if __name__ == "__main__":
    main()