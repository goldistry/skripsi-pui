"""
app/preprocessing/cleaning_data/extract_scopus_petra.py

Ambil Scopus yang _status_final == 'PETRA' (jalankan SETELAH apply review manual
dan reclassify_scopus_final.py). Buang kolom kerja, TAPI pertahankan
dosen_cocok / penulis_cocok / cocok_via / prodi / n_prodi.

Input : data/publikasi/scopus_final_status.csv
Output: data/publikasi/scopus_petra_only.csv
"""

from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
INPUT_CSV = BASE_DIR / "data" / "publikasi" / "scopus" / "scopus_final_status.csv"
OUTPUT_CSV = BASE_DIR / "data" / "publikasi" / "scopus" / "scopus_petra_only.csv"
DROP_COLS = ["_status_scopus", "_alasan_scopus", "_status_final", "_reclass_note"]


def main():
    print(f"INPUT : {INPUT_CSV}")
    print(f"OUTPUT: {OUTPUT_CSV}")
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    if "_status_final" not in df.columns:
        raise SystemExit("Kolom _status_final tidak ada -> jalankan apply review dulu.")

    petra = df[df["_status_final"] == "PETRA"].copy()
    petra = petra.drop(columns=[c for c in DROP_COLS if c in petra.columns])
    if "n_prodi" in petra.columns:
        petra["n_prodi"] = pd.to_numeric(petra["n_prodi"], errors="coerce").fillna(0).astype(int)

    print(df["_status_final"].value_counts().to_string())
    print(f"\nScopus Petra: {len(petra)}")
    if "cocok_via" in petra.columns:
        kosong = petra["dosen_cocok"].isna() | (petra["dosen_cocok"].astype(str).str.strip() == "")
        print(f"  - tanpa dosen/prodi teridentifikasi: {int(kosong.sum())}")
    petra.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Output: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()