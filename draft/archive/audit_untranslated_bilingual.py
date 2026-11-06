"""
app/preprocessing/translation/audit_untranslated_bilingual.py

Audit pasca-translate: cari baris yang bahasa_judul_final/bahasa_abstrak_final
diklasifikasi "en" (sehingga di-skip dari translate) TAPI teksnya ternyata
masih mengandung banyak kata Indonesia -- indikasi teks itu genuinely
duplikat dua bahasa tanpa marker literal ("Abstrak"/"Abstract") sehingga
lolos dari mekanisme deteksi Bilingual.

PENTING: baris yang category_bahasa == 'Bilingual' DAN split_bilingual()
berhasil (panjang english > 100) dikecualikan dari flag -- baris semacam
itu SUDAH tertangani lewat jalur split di translate.py, terlepas apa nilai
bahasa_abstrak_final-nya (nilai itu tidak relevan utk baris yg sudah lewat
jalur split). Tanpa pengecualian ini, baris yang sebenarnya sudah benar
akan ikut ter-flag sebagai false-positive.

Tidak menggunakan API -- murni heuristik kata kunci lokal, sbg jaring
pengaman murah untuk kasus tepi yang tidak tertangkap regex marker sama
sekali (mis. duplikat dua bahasa tanpa penanda "Abstrak"/"Abstract" apa pun).
"""

import re
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from language_utils import categorize_language, split_bilingual

INPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_translated.csv"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

KATA_INDO_SCREENING = [
    r"\byang\b", r"\bdan\b", r"\bdengan\b", r"\buntuk\b", r"\bpenelitian\b", r"\bmerupakan\b",
    r"\bini\b", r"\bdari\b", r"\bdapat\b", r"\bhasil\b", r"\bmenunjukkan\b",
    r"\bdilakukan\b", r"\bterhadap\b", r"\bpada\b", r"\bdalam\b",
]
_PATTERN_SCREENING = re.compile("|".join(KATA_INDO_SCREENING), re.IGNORECASE)


def hitung_sinyal_indo(text: str) -> int:
    if not isinstance(text, str):
        return 0
    return len(_PATTERN_SCREENING.findall(text))


def sudah_tertangani_split(row) -> bool:
    """
    True kalau category_bahasa == 'Bilingual' DAN split_bilingual() berhasil
    memisahkan bagian Inggris dengan panjang memadai -- baris semacam ini
    SUDAH benar ditangani jalur split di translate.py, harus dikecualikan
    dari flag audit terlepas nilai bahasa_abstrak_final-nya.
    """
    if row["category_bahasa"] != "Bilingual":
        return False
    hasil = split_bilingual(row["abstract"])
    return len(hasil["english"]) > 100


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")

    # Hitung ulang category_bahasa dari abstrak asli -- independen dari
    # kolom category_bahasa yg mungkin sudah ada di CSV (kalau berasal dari
    # versi language_utils.py yang lebih lama).
    df["category_bahasa"] = df["abstract"].apply(categorize_language)
    df["_sudah_tertangani_split"] = df.apply(sudah_tertangani_split, axis=1)

    df["sinyal_indo_judul"] = df["judul"].apply(hitung_sinyal_indo)
    df["sinyal_indo_abstrak"] = df["abstract"].apply(hitung_sinyal_indo)

    flag_abstrak = (
        (df["bahasa_abstrak_final"] == "en")
        & (df["sinyal_indo_abstrak"] >= 5)
        & (~df["_sudah_tertangani_split"])  # <-- kecualikan yg sudah beres via split
    )
    flag_judul = (df["bahasa_judul_final"] == "en") & (df["sinyal_indo_judul"] >= 3)

    df_flag = df[flag_abstrak | flag_judul].copy()
    df_flag["flag_abstrak"] = flag_abstrak[df_flag.index]
    df_flag["flag_judul"] = flag_judul[df_flag.index]

    n_dikecualikan = df["_sudah_tertangani_split"].sum()
    print(f"Baris Bilingual yang sudah tertangani split (dikecualikan dari flag): {n_dikecualikan}")
    print(f"Total baris diflag utk cek manual: {len(df_flag)} dari {len(df)}")

    kolom_review = [
        "paper_id", "judul", "bahasa_judul_final", "sinyal_indo_judul", "flag_judul",
        "abstract", "bahasa_abstrak_final", "sinyal_indo_abstrak", "flag_abstrak",
        "title_en", "abstract_en",
    ]
    out_path = REVIEW_DIR / "audit_untranslated_bilingual.csv"
    df_flag[kolom_review].to_csv(out_path, index=False, encoding="utf-8")
    print(f"Tersimpan: {out_path}")
    print("Buka file ini, baca manual tiap baris -- konfirmasi apakah memang "
          "duplikat dua bahasa yang lolos deteksi, atau false-positive dari heuristik ini.")


if __name__ == "__main__":
    main()