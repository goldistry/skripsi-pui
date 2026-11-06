"""
app/preprocessing/cleaning_data/apply_scopus_review.py

Terapkan hasil cek manual 24 REVIEW_NOAUTHOR ke status Scopus:
  - dosen_aktif_ada == 'y' -> PETRA (ada dosen aktif Petra, terverifikasi GS manual)
  - dosen_aktif_ada == 'n' -> BUANG

Menghasilkan status Scopus final: PETRA (dari filter) + PETRA (dari review y) =
publikasi Scopus yang dipertahankan.
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[4]
DATA_DIR = BASE_DIR / "data" / "publikasi" / "scopus"
REVIEW_DIR = BASE_DIR / "data" / "review"

STATUS_CSV = DATA_DIR / "scopus_filtered_status.csv"        # hasil filter_scopus_petra
MANUAL_CSV = REVIEW_DIR / "scopus_review_manual_2.csv"         # 24 yg sudah diisi manual
OUTPUT_CSV = DATA_DIR / "scopus_final_status.csv"


def main():
    df = pd.read_csv(STATUS_CSV, encoding="utf-8")
    manual = pd.read_csv(MANUAL_CSV, encoding="utf-8")

    # Peta paper_id -> keputusan manual
    manual["paper_id"] = manual["paper_id"].astype(str)
    ya = set(manual[manual["dosen_aktif_ada"].astype(str).str.strip().str.lower() == "y"]["paper_id"])
    tidak = set(manual[manual["dosen_aktif_ada"].astype(str).str.strip().str.lower() == "n"]["paper_id"])
    # peta nama_dosen_petra dari manual (utk yg y)
    nama_map = dict(zip(manual["paper_id"], manual.get("nama_dosen_petra", "")))

    df["paper_id"] = df["paper_id"].astype(str)

    # Update status REVIEW_NOAUTHOR berdasarkan hasil manual
    def final_status(row):
        if row["_status_scopus"] == "REVIEW_NOAUTHOR":
            if row["paper_id"] in ya:
                return "PETRA"
            if row["paper_id"] in tidak:
                return "BUANG"
            return "REVIEW_NOAUTHOR"  # belum diputuskan (harusnya tak ada)
        return row["_status_scopus"]

    df["_status_final"] = df.apply(final_status, axis=1)

    # Simpan nama dosen dari review manual ke kolom (utk audit + Kriteria 1)
    if "nama_dosen_petra" not in df.columns:
        df["nama_dosen_petra"] = ""
    for pid, nama in nama_map.items():
        if isinstance(nama, str) and nama.strip():
            df.loc[df["paper_id"] == pid, "nama_dosen_petra"] = nama

    print("=" * 60)
    print("STATUS SCOPUS FINAL")
    print("=" * 60)
    print(df["_status_final"].value_counts().to_string())

    petra = df[df["_status_final"] == "PETRA"]
    print(f"\nScopus Petra final (dipertahankan): {len(petra)}")
    print(f"Dibuang: {(df['_status_final']=='BUANG').sum()}")

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nOutput: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()