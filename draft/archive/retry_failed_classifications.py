"""
app/preprocessing/translation/retry_failed_classifications.py

Perbaiki HANYA baris yang gagal diklasifikasi (bahasa_judul_asli atau
bahasa_abstrak_asli == 'gagal_klasifikasi') dari run check_lang_detection.py
sebelumnya -- tidak perlu re-run 2660 baris penuh lagi, cukup baris yang
gagal, jauh lebih hemat kuota & waktu.
"""

import sys
import time
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR / "app" / "preprocessing" / "translation"))
from lang_detection import build_client, classify_batch_with_fallback

DATA_PATH = BASE_DIR / "data" / "publikasi" / "data_publikasi_dengan_deteksi_bahasa.csv"


def main():
    client = build_client()
    df = pd.read_csv(DATA_PATH, encoding="utf-8")

    gagal_judul = df[df["bahasa_judul_asli"] == "gagal_klasifikasi"]
    gagal_abstrak = df[df["bahasa_abstrak_asli"] == "gagal_klasifikasi"]

    print(f"Judul gagal  : {len(gagal_judul)}")
    print(f"Abstrak gagal: {len(gagal_abstrak)}")

    if len(gagal_judul) > 0:
        batch = dict(zip(gagal_judul["paper_id"], gagal_judul["judul"].fillna("")))
        hasil = classify_batch_with_fallback(client, batch)
        for pid, label in hasil.items():
            df.loc[df["paper_id"] == pid, "bahasa_judul_asli"] = label
        time.sleep(2)

    if len(gagal_abstrak) > 0:
        batch = dict(zip(gagal_abstrak["paper_id"], gagal_abstrak["abstract"].fillna("")))
        hasil = classify_batch_with_fallback(client, batch)
        for pid, label in hasil.items():
            df.loc[df["paper_id"] == pid, "bahasa_abstrak_asli"] = label

    df.to_csv(DATA_PATH, index=False, encoding="utf-8")
    print(f"\nTersimpan ulang: {DATA_PATH}")

    sisa_gagal = (
        (df["bahasa_judul_asli"] == "gagal_klasifikasi").sum()
        + (df["bahasa_abstrak_asli"] == "gagal_klasifikasi").sum()
    )
    print(f"Sisa gagal setelah retry: {sisa_gagal}")


if __name__ == "__main__":
    main()