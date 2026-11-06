"""
app/preprocessing/translation/regenerate_bilingual_export.py

Regenerasi ulang file audit Kumpulan_Abstrak_Bilingual_*.csv menggunakan
categorize_language() versi terbaru (word-boundary fix), TANPA fetch ulang
ke OpenAlex -- murni operasi lokal pada data yang sudah tersimpan.

File lama (dari fetch_openalex.py sebelum patch) sudah tidak akurat dan
boleh dihapus setelah file baru ini dibuat.
"""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from language_utils import categorize_language

DATA_PUBLIKASI = BASE_DIR / "data" / "publikasi" / "data_publikasi_terindeks_final.csv"
OUTPUT_DIR = BASE_DIR / "data" / "publikasi"


def main():
    df = pd.read_csv(DATA_PUBLIKASI, encoding="utf-8")

    df["category_bahasa"] = df["abstract"].apply(categorize_language)
    df_bilingual = df[df["category_bahasa"] == "Bilingual"].copy()

    print(f"Total baris Bilingual (versi terbaru): {len(df_bilingual)}")

    out_path = OUTPUT_DIR / f"Kumpulan_Abstrak_Bilingual_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    df_bilingual.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Tersimpan: {out_path}")
    print("\nFile lama (Kumpulan_Abstrak_Bilingual_20260828_1453.csv) sudah usang -- hapus manual kalau tidak diperlukan lagi utk audit.")


if __name__ == "__main__":
    main()