"""
app/preprocessing/cleaning_data/apply_merge_dedup.py

Buang duplikat lintas-sumber yang sudah dikonfirmasi manual di
merge_duplicate_candidates.csv (kolom buang_paper_id berisi paper_id yg
dibuang, atau 'SKIP'/'n' kalau bukan duplikat).

Input : data_publikasi_merged.csv + merge_duplicate_candidates.csv
Output: data_publikasi_merged.csv (ditimpa, duplikat terbuang)
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data" / "publikasi"
REVIEW_DIR = BASE_DIR / "data" / "review"
LOG_DIR = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

MERGED_CSV = DATA_DIR / "data_publikasi_merged.csv"
CAND_CSV = REVIEW_DIR / "merge_duplicate_candidates.csv"


def main():
    df = pd.read_csv(MERGED_CSV, encoding="utf-8")
    cand = pd.read_csv(CAND_CSV, encoding="utf-8")

    # Kumpulkan paper_id yang dibuang. Abaikan SKIP / n / kosong.
    buang_ids = []
    for v in cand["buang_paper_id"]:
        s = str(v).strip()
        if s and s.upper() not in ("SKIP", "N", "NAN", "Y"):
            buang_ids.append(s)

    # Kalau kolom diisi 'y' (bukan paper_id), fallback: buang paper_id_2 utk baris 'y'
    if not buang_ids:
        print("[!] Kolom buang_paper_id tidak berisi paper_id. Fallback: buang paper_id_2 utk baris 'y'.")
        ya = cand[cand["buang_paper_id"].astype(str).str.strip().str.lower() == "y"]
        buang_ids = [str(x).strip() for x in ya["paper_id_2"] if str(x).strip() not in ("", "nan")]

    buang_ids = list(set(buang_ids))
    print("=" * 60)
    print("APPLY MERGE DEDUP")
    print("=" * 60)
    print(f"paper_id yang dibuang: {len(buang_ids)}")
    for pid in buang_ids:
        judul = df[df["paper_id"].astype(str) == pid]["judul"]
        j = str(judul.iloc[0])[:50] if len(judul) else "(tak ditemukan)"
        print(f"  {pid} | {j}")

    before = len(df)
    df_clean = df[~df["paper_id"].astype(str).isin(buang_ids)].copy()

    # audit
    pd.DataFrame({"paper_id_dibuang": buang_ids}).to_csv(
        LOG_DIR / "merge_dedup_dibuang.csv", index=False, encoding="utf-8")

    df_clean.to_csv(MERGED_CSV, index=False, encoding="utf-8")
    print(f"\n{before} -> {len(df_clean)} (dibuang {before - len(df_clean)})")
    print(f"Output: {MERGED_CSV}")


if __name__ == "__main__":
    main()