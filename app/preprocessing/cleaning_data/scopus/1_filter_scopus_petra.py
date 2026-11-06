"""
app/preprocessing/cleaning_data/filter_scopus_petra.py

Filter Scopus: pertahankan hanya publikasi yang melibatkan DOSEN AKTIF Petra
(nama author cocok Dosen.csv). Scopus ditarik by AF-ID Petra, jadi pasti
afiliasi Petra -- TAPI authornya belum tentu dosen aktif (bisa yg sudah
keluar). Maka wajib verifikasi nama author terhadap Dosen.csv (dosen aktif).

Sumber nama author (prioritas):
  1. penulis_openalex (daftar lengkap dari enrich OpenAlex) -- utama
  2. penulis (first-author Scopus) -- fallback kalau openalex kosong

Status:
  PETRA           : ada author cocok dosen aktif
  REVIEW_NOAUTHOR : penulis_openalex kosong & first-author tak cocok ->
                    mungkin ada dosen aktif di co-author yg tak terlihat ->
                    cek manual, JANGAN buang otomatis
  BUANG           : author lengkap ADA tapi tak ada satupun dosen aktif cocok

Input : scopus_marked.csv (hasil mark_topik_eligibility)
Output: scopus_filtered_status.csv (+ per kategori di review/)
"""

import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[4]
DATA_DIR = BASE_DIR / "data" / "publikasi" / "scopus"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CSV = DATA_DIR / "scopus_enriched.csv"
DOSEN_CSV = BASE_DIR / "data" / "dosen" / "Dosen.csv"
OUTPUT_CSV = DATA_DIR / "scopus_filtered_status.csv"


def tokenize_name(nama: str) -> set:
    if not isinstance(nama, str):
        return set()
    nama = re.sub(r"[^a-zA-Z\s,]", " ", nama.lower()).replace(",", " ")
    return {k for k in nama.split() if len(k) > 1}


def load_lecturer_tokens():
    df = pd.read_csv(DOSEN_CSV)
    multi, single = [], set()
    for n in df["Nama"].dropna():
        t = tokenize_name(n)
        if len(t) >= 2:
            multi.append(t)
        elif len(t) == 1:
            single.add(next(iter(t)))
    return multi, single


def match_active_lecturer(penulis_str, multi, single) -> str:
    """Return nama author yg cocok dosen aktif, atau '' kalau tak ada."""
    for p in str(penulis_str).split(";"):
        at = tokenize_name(p)
        if not at:
            continue
        if len(at) >= 2:
            for dt in multi:
                if len(dt & at) >= 2:
                    return p.strip()
        if at & single:
            return p.strip()
    return ""


def _is_empty(s) -> bool:
    return pd.isna(s) or str(s).strip() in ("", "nan")


def classify(row, multi, single):
    penulis_oa = str(row.get("penulis_openalex", "")).strip()
    penulis_sc = str(row.get("penulis", "")).strip()

    punya_oa = not _is_empty(penulis_oa)

    if punya_oa:
        cocok = match_active_lecturer(penulis_oa, multi, single)
        if cocok:
            return "PETRA", f"dosen aktif cocok: {cocok}"
        return "BUANG", "author lengkap ada, tak ada dosen aktif cocok"
    else:
        # enrich gagal -> cek first-author Scopus
        cocok = match_active_lecturer(penulis_sc, multi, single)
        if cocok:
            return "PETRA", f"dosen aktif cocok (first-author): {cocok}"
        return "REVIEW_NOAUTHOR", "penulis_openalex kosong & first-author bukan dosen aktif"


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    multi, single = load_lecturer_tokens()
    print("=" * 60)
    print("FILTER SCOPUS -> dosen aktif Petra")
    print("=" * 60)
    print(f"Dosen aktif: {len(multi)} nama lengkap + {len(single)} nama 1-kata")
    print(f"Total Scopus: {len(df)}")

    statuses, reasons = [], []
    for _, row in df.iterrows():
        s, r = classify(row, multi, single)
        statuses.append(s)
        reasons.append(r)
    df["_status_scopus"] = statuses
    df["_alasan_scopus"] = reasons

    print("\n--- HASIL ---")
    print(df["_status_scopus"].value_counts().to_string())

    cols = ["paper_id", "judul", "penulis", "penulis_openalex", "jurnal",
            "tahun", "doi", "layak_topik", "_status_scopus", "_alasan_scopus"]
    cols = [c for c in cols if c in df.columns]
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    for status, fname in [
        ("PETRA", "scopus_status_petra.csv"),
        ("BUANG", "scopus_status_buang.csv"),
        ("REVIEW_NOAUTHOR", "scopus_status_review.csv"),
    ]:
        sub = df[df["_status_scopus"] == status]
        if not sub.empty:
            sub[cols].to_csv(REVIEW_DIR / fname, index=False, encoding="utf-8")

    print(f"\nOutput: {OUTPUT_CSV}")
    print(f"Per kategori: {REVIEW_DIR}/scopus_status_*.csv")

    # cek BUANG -- pastikan bukan gagal-cocok-nama (format beda)
    buang = df[df["_status_scopus"] == "BUANG"]
    print(f"\n=== Contoh BUANG (cek: benar tak ada dosen aktif, bukan gagal cocok nama) ===")
    if not buang.empty:
        print(buang[["judul", "penulis_openalex"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()


# import pandas as pd
# from pathlib import Path
# BASE_DIR = Path(__file__).resolve().parents[3]
# df = pd.read_csv(BASE_DIR / "data" / "review" / "scopus_status_review.csv")
# df["dosen_aktif_ada"] = ""   # isi manual: y/n
# df["catatan"] = ""
# df[["paper_id","judul","penulis","doi","jurnal","dosen_aktif_ada","catatan"]].to_csv(
#     BASE_DIR / "data" / "review" / "scopus_review_manual.csv", index=False)
# print(f"{len(df)} baris utk cek manual: scopus_review_manual.csv")
# print("Buka tiap DOI/judul, lihat penulis lengkap, isi dosen_aktif_ada (y/n)")