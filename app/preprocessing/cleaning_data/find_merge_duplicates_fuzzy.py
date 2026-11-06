"""
app/preprocessing/cleaning_data/find_merge_duplicates_fuzzy.py

Cari duplikat lintas-sumber yang LOLOS dedup exact: judul MIRIP (bukan identik)
DAN penulis tumpang tindih. Cek penulis mencegah false-positive "judul template
mirip tapi beda paper" (mis. 'Diagnosa Penyakit Saraf' vs '...Anjing').

Untuk Scopus, pakai penulis_openalex (lengkap); Scopus 'penulis' cuma
first-author, jadi tak cukup utk cek tumpang tindih.

Output: kandidat utk verifikasi manual. TIDAK menghapus.
"""

import re
import difflib
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data" / "publikasi"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CSV = DATA_DIR / "data_publikasi_merged.csv"
OUTPUT_CSV = REVIEW_DIR / "merge_duplicate_candidates.csv"

TITLE_SIM_THRESHOLD = 0.80    # ambang kemiripan judul
AUTHOR_OVERLAP_MIN = 0.5      # ambang tumpang tindih penulis


def norm_judul(t) -> str:
    if pd.isna(t):
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(t).lower())).strip()


def get_authors(row) -> str:
    """Ambil kolom penulis TERLENGKAP: penulis_openalex kalau ada (Scopus),
    else penulis (Garuda sudah lengkap; Scopus fallback first-author)."""
    oa = str(row.get("penulis_openalex", "")).strip()
    if oa and oa.lower() != "nan":
        return oa
    return str(row.get("penulis", ""))


def tokenize_authors(penulis_str) -> set:
    """Set token nama penulis (kata >2 huruf dari semua penulis)."""
    if pd.isna(penulis_str):
        return set()
    s = re.sub(r"[^a-zA-Z\s;,]", " ", str(penulis_str).lower())
    return {w for w in re.split(r"[\s;,]+", s) if len(w) > 2}


def author_overlap(a_row, b_row) -> float:
    """Proporsi tumpang tindih token penulis (thd penulis yg lebih sedikit)."""
    ta = tokenize_authors(get_authors(a_row))
    tb = tokenize_authors(get_authors(b_row))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8").reset_index(drop=True)
    df["_jn"] = df["judul"].apply(norm_judul)
    df["_block"] = df["_jn"].str[:25]   # blocking utk pangkas perbandingan

    candidates = []
    for block, grp in df.groupby("_block"):
        if len(grp) < 2 or block == "":
            continue
        rows = grp.to_dict("records")
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if a["_jn"] == b["_jn"]:
                    continue  # identik -> sudah kena dedup exact
                sim = difflib.SequenceMatcher(None, a["_jn"], b["_jn"]).ratio()
                if sim < TITLE_SIM_THRESHOLD:
                    continue
                ov = author_overlap(a, b)
                if ov < AUTHOR_OVERLAP_MIN:
                    continue   # judul mirip TAPI penulis beda -> kemungkinan beda paper
                candidates.append({
                    "paper_id_1": a["paper_id"], "sumber_1": a["sumber"],
                    "paper_id_2": b["paper_id"], "sumber_2": b["sumber"],
                    "title_sim": round(sim, 3),
                    "author_overlap": round(ov, 2),
                    "judul_1": str(a["judul"])[:60],
                    "judul_2": str(b["judul"])[:60],
                    "penulis_1": get_authors(a)[:50],
                    "penulis_2": get_authors(b)[:50],
                    "doi_1": a.get("doi"), "doi_2": b.get("doi"),
                    "buang_paper_id": "",   # ISI MANUAL: paper_id yg dibuang, atau SKIP
                })

    if not candidates:
        print("Tidak ada kandidat duplikat (judul mirip + penulis sama). Merge bersih.")
        return

    dfc = pd.DataFrame(candidates).sort_values(["title_sim", "author_overlap"], ascending=False)
    dfc.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Kandidat duplikat (judul>={TITLE_SIM_THRESHOLD} + penulis>={AUTHOR_OVERLAP_MIN}): {len(dfc)}")
    print(dfc[["title_sim", "author_overlap", "sumber_1", "sumber_2", "judul_1", "judul_2"]].to_string(index=False))
    print(f"\nTersimpan: {OUTPUT_CSV}")
    print("Cek manual: isi 'buang_paper_id' (paper_id yg dibuang) atau 'SKIP' kalau beda paper")


if __name__ == "__main__":
    main()