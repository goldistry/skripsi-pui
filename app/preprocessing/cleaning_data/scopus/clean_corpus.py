"""
app/preprocessing/cleaning_data/clean_corpus.py

Pembersihan corpus terpadu SEBELUM deteksi bahasa & translate. Semua
keputusan pembersihan dikodekan sebagai daftar eksplisit / file CSV --
reprodusibel & auditable, bukan edit CSV manual.

Langkah:
  0. Bersihkan residu HTML/CSS/whitespace dari abstract & judul.
  1. Hapus tipe publikasi non-artikel-riset (disepakati).
  2. Hapus preprint duplikat (verifikasi manual, daftar paper_id).
  3. Hapus abstract sampah/non-abstract (verifikasi manual, daftar paper_id).
  4. Hapus duplikat konten -- dibaca dari duplicate_removal_auto.csv +
     duplicate_removal_manual.csv (dihasilkan generate_duplicate_removal_list.py,
     sudah diverifikasi). TIDAK di-hardcode di sini.
  5. Dedup DOI identik persis (otomatis).

Input  : data_publikasi_terindeks_final.csv  (read-only, TIDAK diubah)
Output : data_publikasi_cleaned.csv
Audit  : semua yang dibuang dicatat ke data/logs/.
"""

import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from language_utils import clean_abstract_text, remove_duplicated_half

INPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_terindeks_final.csv"
OUTPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_cleaned.csv"
REVIEW_DIR = BASE_DIR / "data" / "review"
LOG_DIR = BASE_DIR / "data" / "logs"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# File daftar duplikat konten (dihasilkan generate_duplicate_removal_list.py)
DUP_AUTO_CSV = REVIEW_DIR / "duplicate_removal_auto.csv"
DUP_MANUAL_CSV = REVIEW_DIR / "duplicate_removal_manual.csv"

# --- Langkah 1: tipe publikasi non-artikel-riset ---
TYPES_TO_REMOVE = [
    # "conference-abstract",
    # "peer-review",
    # "dataset",
    # "dissertation",
    # "erratum",
    # "paratext",
]

# --- Langkah 2: preprint duplikat (verifikasi manual) ---
PREPRINTS_TO_REMOVE = {
    # "W4310905342": "duplikat article W4319758749 (versi published, DOI beda total)",
    # "W3130942144": "duplikat article W3132498017 (versi published, DOI beda total)",
    # "W4200372869": "duplikat preprint W4255899644 (DOI base sama, versi tanpa .v1, sitasi 0)",
}

# --- Langkah 3: abstract sampah / bukan abstract asli (verifikasi manual) ---
GARBAGE_ABSTRACT_TO_REMOVE = {
    # "W4393107618": "abstract = teks navigasi web ('Views Icon Views Article contents...')",
    # "W4393107634": "abstract = teks navigasi web ('Views Icon Views Article contents...')",
    # "W4393107638": "abstract = teks navigasi web ('Views Icon Views Article contents...')",
    # "W4411840212": "abstract = daftar sitasi/penulis, bukan abstract",
}

# --- Langkah 5: prioritas source utk dedup DOI identik ---
SOURCE_PRIORITY = {
    # "journal": 4, "conference": 3, "book series": 2, "ebook platform": 2, "repository": 1,
}


def source_priority_score(source_type) -> int:
    if pd.isna(source_type):
        return -1
    return SOURCE_PRIORITY.get(source_type, 0)


# ─────────────────────────────────────────────
# BACA DAFTAR DUPLIKAT KONTEN DARI CSV
# ─────────────────────────────────────────────

def load_content_duplicate_ids() -> dict:
    """
    Kumpulkan paper_id yang dibuang dari file auto + manual.
    Return {paper_id_dibuang: alasan}.
    Baris manual dgn paper_id_dibuang kosong atau 'SKIP' diabaikan.
    """
    to_remove = {}

    # File AUTO (kolom: paper_id_dibuang, paper_id_dipertahankan, alasan)
    if DUP_AUTO_CSV.exists():
        df_auto = pd.read_csv(DUP_AUTO_CSV, encoding="utf-8")
        for _, r in df_auto.iterrows():
            pid = str(r.get("paper_id_dibuang", "")).strip()
            if pid and pid.upper() != "SKIP":
                to_remove[pid] = f"duplikat konten auto (pertahankan {r.get('paper_id_dipertahankan', '?')})"
    else:
        print(f"{DUP_AUTO_CSV.name} tidak ditemukan -- jalankan generate_duplicate_removal_list.py dulu.")

    # File MANUAL (kolom: paper_id_dibuang diisi manusia, atau kosong/SKIP)
    if DUP_MANUAL_CSV.exists():
        df_manual = pd.read_csv(DUP_MANUAL_CSV, encoding="utf-8")
        for _, r in df_manual.iterrows():
            pid = str(r.get("paper_id_dibuang", "")).strip()
            if pid and pid.upper() != "SKIP":
                catatan = str(r.get("catatan", "")).strip()
                to_remove[pid] = f"duplikat konten manual ({catatan})" if catatan else "duplikat konten manual"
    else:
        print(f"{DUP_MANUAL_CSV.name} tidak ditemukan (lewati jalur manual).")

    return to_remove


# ─────────────────────────────────────────────
# LANGKAH-LANGKAH
# ─────────────────────────────────────────────

def _remove_by_dict(df, mapping, step_name, log_filename):
    """Helper: hapus baris by paper_id dari dict {pid: alasan}, catat audit."""
    print("\n" + "=" * 60)
    print(step_name)
    print("=" * 60)

    found = df[df["paper_id"].isin(mapping.keys())]["paper_id"].tolist()
    missing = set(mapping.keys()) - set(df["paper_id"])
    print(f"Ditemukan & dihapus: {len(found)} dari {len(mapping)} target")
    if missing:
        print(f"Target tidak ditemukan (cek manual): {missing}")

    df_kept = df[~df["paper_id"].isin(mapping.keys())].copy()
    pd.DataFrame(
        [{"paper_id_dihapus": pid, "alasan": alasan} for pid, alasan in mapping.items()]
    ).to_csv(LOG_DIR / log_filename, index=False, encoding="utf-8")
    print(f"Sisa: {len(df_kept)}")
    return df_kept


def step0_clean_html_css(df):
    print("=" * 60)
    print("LANGKAH 0: Bersihkan HTML/CSS + teks dobel")
    print("=" * 60)
    df = df.copy()
    df["abstract"] = df["abstract"].apply(clean_abstract_text)
    df["judul"] = df["judul"].apply(clean_abstract_text)

    # Perbaiki teks yang isinya diulang 2x (id-id, en-en artefak copy-paste)
    before_dup = df["abstract"].apply(lambda t: len(str(t))).sum()
    df["abstract"] = df["abstract"].apply(remove_duplicated_half)
    after_dup = df["abstract"].apply(lambda t: len(str(t))).sum()
    print(f"Teks dobel dipotong: {before_dup - after_dup} karakter dibuang")
    df["abstract"] = df["abstract"].apply(strip_leading_abstract_header)
    return df


def step1_remove_types(df):
    print("\n" + "=" * 60)
    print("LANGKAH 1: Hapus tipe publikasi non-artikel-riset")
    print("=" * 60)
    mask = df["tipe_publikasi"].isin(TYPES_TO_REMOVE)
    removed = df[mask]
    print(removed["tipe_publikasi"].value_counts().to_string())
    print(f"Total dihapus: {len(removed)} | Sisa: {len(df) - len(removed)}")
    if not removed.empty:
        removed[["paper_id", "judul", "tipe_publikasi"]].to_csv(
            LOG_DIR / "removed_by_type.csv", index=False, encoding="utf-8")
    return df[~mask].copy()


def step5_dedup_exact_doi(df):
    print("\n" + "=" * 60)
    print("LANGKAH 5: Dedup DOI identik persis")
    print("=" * 60)

    doi_empty = df["doi"].isna() | (df["doi"].astype(str).str.strip() == "")
    df_with_doi = df[~doi_empty].copy()
    df_without_doi = df[doi_empty].copy()

    dup_mask = df_with_doi["doi"].duplicated(keep=False)
    df_dup = df_with_doi[dup_mask]
    df_unique = df_with_doi[~dup_mask]

    print(f"DOI kosong (dikecualikan): {len(df_without_doi)}")
    print(f"DOI unik: {len(df_unique)}")
    print(f"Terlibat duplikat: {len(df_dup)} baris ({df_dup['doi'].nunique()} DOI)")

    winners, dropped_log = [], []
    for doi, group in df_dup.groupby("doi"):
        group = group.copy()
        group["_priority"] = group["tipe_sumber"].apply(source_priority_score)
        group_sorted = group.sort_values(["_priority", "total_kutipan"], ascending=[False, False])
        winner = group_sorted.iloc[0].copy()
        winner["total_kutipan"] = group["total_kutipan"].max()
        winners.append(winner.drop("_priority"))
        for _, row in group_sorted.iloc[1:].iterrows():
            dropped_log.append({
                "paper_id_dibuang": row["paper_id"], "paper_id_dipertahankan": winner["paper_id"],
                "doi": doi, "judul": row["judul"],
                "alasan": f"dedup DOI ({row['tipe_sumber']} vs {winner['tipe_sumber']})",
            })

    df_merged = pd.DataFrame(winners) if winners else df_dup.head(0)
    df_result = pd.concat([df_unique, df_merged, df_without_doi], ignore_index=True)
    print(f"Dibuang dari dedup: {len(df_dup) - len(df_merged)} | Sisa: {len(df_result)}")

    if dropped_log:
        pd.DataFrame(dropped_log).to_csv(
            REVIEW_DIR / "dedup_doi_dropped.csv", index=False, encoding="utf-8")
    return df_result


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    n_start = len(df)
    print(f"Corpus awal: {n_start} baris")

    df = step0_clean_html_css(df)
    df = step1_remove_types(df)
    df = _remove_by_dict(df, PREPRINTS_TO_REMOVE,
                         "LANGKAH 2: Hapus preprint duplikat", "removed_duplicate_preprints.csv")
    df = _remove_by_dict(df, GARBAGE_ABSTRACT_TO_REMOVE,
                         "LANGKAH 3: Hapus abstract sampah", "removed_garbage_abstract.csv")

    content_dup = load_content_duplicate_ids()
    df = _remove_by_dict(df, content_dup,
                         "LANGKAH 4: Hapus duplikat konten (dari CSV auto+manual)",
                         "removed_content_duplicate.csv")

    df = step5_dedup_exact_doi(df)

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print("\n" + "=" * 60)
    print(f"SELESAI. {n_start} -> {len(df)} baris (total dibuang: {n_start - len(df)})")
    print(f"Output: {OUTPUT_CSV}")
    print("=" * 60)


if __name__ == "__main__":
    main()