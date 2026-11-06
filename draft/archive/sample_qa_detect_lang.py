"""
app/preprocessing/translation/sample_qa_deteksi_bahasa.py

Ambil sample acak untuk validasi manual hasil klasifikasi bahasa
(check_lang_detection.py, via Gemini). Menyertakan category_bahasa +
preview hasil split_bilingual, supaya baris yang genuinely bilingual
TIDAK dinilai "salah" hanya karena bahasa_abstrak_final memaksa satu
label id/en pada teks yang secara struktural memang dua bahasa --
untuk baris semacam itu, translate.py sudah mem-bypass bahasa_abstrak_final
lewat jalur split_bilingual(), jadi label tunggal itu tidak relevan
dinilai benar/salah.
"""

import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from language_utils import categorize_language, split_bilingual

DATA_PATH = BASE_DIR / "data" / "publikasi" / "data_publikasi_dengan_deteksi_bahasa.csv"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLE = 30
RANDOM_STATE = 42


def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8")

    # Pastikan category_bahasa ada & terbaru (independen dari hasil Gemini)
    df["category_bahasa"] = df["abstract"].apply(categorize_language)

    # Preview hasil split_bilingual, cuma dihitung utk baris Bilingual
    # (biar tidak buang waktu proses baris yg tidak perlu)
    def preview_split(row):
        if row["category_bahasa"] != "Bilingual":
            return pd.Series({"split_berhasil": "", "split_english_preview": ""})
        hasil = split_bilingual(row["abstract"])
        berhasil = len(hasil["english"]) > 100
        return pd.Series({
            "split_berhasil": "ya" if berhasil else "GAGAL - cek manual",
            "split_english_preview": hasil["english"][:150],
        })

    df[["split_berhasil", "split_english_preview"]] = df.apply(preview_split, axis=1)

    kolom_review = [
        "paper_id", "judul", "bahasa_judul_final",
        "abstract", "bahasa_abstrak_final",
        "category_bahasa", "split_berhasil", "split_english_preview",
    ]
    sample = df.sample(n=min(N_SAMPLE, len(df)), random_state=RANDOM_STATE)[kolom_review].copy()

    sample["judul_benar"] = ""
    sample["abstrak_benar"] = ""
    sample["catatan"] = ""

    out_path = REVIEW_DIR / "sample_qa_deteksi_bahasa_gemini.csv"
    sample.to_csv(out_path, index=False, encoding="utf-8")

    print(f"Sample {len(sample)} baris tersimpan: {out_path}")
    print(
        "\nCara isi kolom 'abstrak_benar':\n"
        "  - Kalau category_bahasa='Bilingual' DAN split_berhasil='ya' -> "
        "isi 'n/a' (bahasa_abstrak_final tidak relevan dinilai, translate.py "
        "sudah pakai jalur split, bukan label ini)\n"
        "  - Kalau category_bahasa='Bilingual' DAN split_berhasil='GAGAL' -> "
        "cek manual apakah bahasa_abstrak_final tetap wajar sbg fallback\n"
        "  - Selain itu -> isi 'y'/'n' seperti biasa"
    )


if __name__ == "__main__":
    main()