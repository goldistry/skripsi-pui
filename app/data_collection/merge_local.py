import pandas as pd
import re
import sys
import hashlib
from difflib import SequenceMatcher
from pathlib import Path

# ── 1. Directories & Inputs ───────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "data" / "publikasi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILE_SCOPUS = OUTPUT_DIR / "scopus_master_pcu_20260921_2052.csv"
FILE_GARUDA = OUTPUT_DIR / "MASTER_GARUDA_SINTA_FINAL_20260920_2052.csv"

# ── 2. Utility Functions ──────────────────────────────────────────────────────
def clean_text(text) -> str:
    """Membersihkan judul dari simbol & spasi utk fuzzy match."""
    if pd.isna(text):
        return ""
    return re.sub(r'[^a-zA-Z0-9]', '', str(text).lower())

def calculate_similarity(text1, text2) -> float:
    if not text1 or not text2:
        return 0.0
    return SequenceMatcher(None, text1, text2).ratio()

def merge_unique_values(val1, val2, prefix1="", prefix2="", separator=" | ") -> str:
    v1 = str(val1).strip() if pd.notna(val1) and str(val1).strip() else ""
    v2 = str(val2).strip() if pd.notna(val2) and str(val2).strip() else ""
    if v1 and v2:
        if v1 == v2:
            return f"{prefix1}{v1}".strip()
        v1_format = f"{prefix1}{v1}" if prefix1 else v1
        v2_format = f"{prefix2}{v2}" if prefix2 else v2
        return f"{v1_format}{separator}{v2_format}"
    elif v1:
        return f"{prefix1}{v1}".strip()
    elif v2:
        return f"{prefix2}{v2}".strip()
    return ""

def make_garuda_id(judul, tahun) -> str:
    """
    Buat paper_id STABIL untuk baris Garuda yang tidak punya paper_id.
    Berbasis hash judul+tahun -> permanen (tidak berubah kalau baris diurutkan
    ulang), unik, dan konsisten untuk merge/dedup di tahap berikutnya.
    Berbeda dari 'GARUDA_TEMP_{index}' yang berubah kalau urutan baris berubah.
    """
    judul_norm = clean_text(judul)
    tahun_str = str(tahun).strip() if pd.notna(tahun) else ""
    basis = f"{judul_norm}_{tahun_str}"
    return "GRD_" + hashlib.md5(basis.encode("utf-8")).hexdigest()[:12]

# ── 3. Main Merging Logic ─────────────────────────────────────────────────────
def merge_local_datasets(df_scopus: pd.DataFrame, df_garuda: pd.DataFrame):
    merged_master = []
    processed_garuda_idx = set()

    total_scopus = len(df_scopus)
    total_garuda = len(df_garuda)

    print(f"\n[*] STAGE 1: Merging Scopus ({total_scopus} dokumen) dan Garuda ({total_garuda} dokumen)...")

    for i, (idx_sc, row_sc) in enumerate(df_scopus.iterrows(), start=1):
        sys.stdout.write(f"\r    -> Memproses basis Scopus: {i} / {total_scopus} ({(i/total_scopus)*100:.1f}%)")
        sys.stdout.flush()

        final_row = row_sc.to_dict()
        sc_doi = str(row_sc['doi']).strip().lower() if pd.notna(row_sc['doi']) else ""
        sc_title = clean_text(row_sc['judul'])

        for idx_gr, row_gr in df_garuda.iterrows():
            if idx_gr in processed_garuda_idx:
                continue

            gr_doi = str(row_gr['doi']).strip().lower() if pd.notna(row_gr['doi']) else ""
            gr_title = clean_text(row_gr['judul'])

            if (sc_doi and gr_doi and sc_doi == gr_doi) or (sc_title and gr_title and calculate_similarity(sc_title, gr_title) >= 0.90):
                processed_garuda_idx.add(idx_gr)
                final_row['sinta_tier_historis'] = row_gr['sinta_tier_historis']
                final_row['afiliasi_garuda'] = row_gr['afiliasi_garuda']
                final_row['penulis_id'] = merge_unique_values(row_sc['penulis_id'], row_gr['penulis_id'], prefix1="Scopus:", prefix2="Garuda:")
                final_row['issn_all'] = merge_unique_values(row_sc['issn_all'], row_gr['issn_all'], separator="; ")
                break

        merged_master.append(final_row)

    print(f"\n\n[*] STAGE 1 Selesai. {len(processed_garuda_idx)} dokumen Garuda dilebur ke Scopus.")
    print(f"[*] STAGE 2: Mengisolasi data Yatim Garuda...")

    for i, (idx_gr, row_gr) in enumerate(df_garuda.iterrows(), start=1):
        if i % 50 == 0 or i == total_garuda:
            sys.stdout.write(f"\r    -> Memeriksa sisa Garuda: {i} / {total_garuda} ({(i/total_garuda)*100:.1f}%)")
            sys.stdout.flush()

        if idx_gr not in processed_garuda_idx:
            final_row = row_gr.to_dict()
            # paper_id STABIL utk yatim Garuda (bukan kosong / TEMP index)
            final_row['paper_id'] = make_garuda_id(row_gr['judul'], row_gr['tahun'])
            final_row['penulis_id'] = f"Garuda:{row_gr['penulis_id']}" if pd.notna(row_gr['penulis_id']) and str(row_gr['penulis_id']).strip() else ""
            final_row['scopus_tier_akhir'] = "Yatim Garuda"
            merged_master.append(final_row)

    print(f"\n\n[*] STAGE 2 Selesai. Total Data Yatim: {total_garuda - len(processed_garuda_idx)}")

    return pd.DataFrame(merged_master)

# ── 4. Main Execution ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("MEMULAI PENGGABUNGAN LOKAL (SCOPUS + GARUDA)")
    print("=" * 60)

    if not FILE_SCOPUS.exists() or not FILE_GARUDA.exists():
        print(f"[!] ERROR: Pastikan file Scopus & Garuda ada di:\n{OUTPUT_DIR}")
        exit()

    df_scopus_master = pd.read_csv(FILE_SCOPUS)
    df_garuda_master = pd.read_csv(FILE_GARUDA)
    df_final_merged = merge_local_datasets(df_scopus_master, df_garuda_master)

    column_order = [
        "paper_id", "judul", "penulis", "penulis_id", "afiliasi_garuda",
        "tahun", "tgl_publikasi", "total_kutipan", "abstract", "doi",
        "link_external", "jurnal", "penerbit", "scopus_tier_akhir",
        "scopus_rata_rata_q", "scopus_detail_bidang", "sinta_tier_historis",
        "tipe_publikasi", "tipe_sumber", "issn_l", "issn_all",
        "volume", "issue", "category_bahasa", "scraped_at"
    ]
    df_final_merged = df_final_merged.reindex(columns=column_order)

    # --- Pastikan SEMUA baris punya paper_id stabil (jaring pengaman) ---
    # Baris Scopus harusnya sudah punya paper_id; kalau ada yang kosong,
    # isi dengan hash stabil juga supaya tidak ada kunci kosong sama sekali.
    mask_id_kosong = df_final_merged["paper_id"].isna() | (df_final_merged["paper_id"].astype(str).str.strip() == "")
    if mask_id_kosong.any():
        print(f"[*] Mengisi {mask_id_kosong.sum()} paper_id kosong dgn hash stabil...")
        df_final_merged.loc[mask_id_kosong, "paper_id"] = df_final_merged[mask_id_kosong].apply(
            lambda r: make_garuda_id(r["judul"], r["tahun"]), axis=1
        )

    # --- Dedup akhir: berbasis paper_id (kunci stabil), bukan judul+tahun ---
    # Merge stage 1 sudah menyatukan yang match fuzzy; dedup ini menangkap
    # sisa duplikat exact by paper_id (mis. dua yatim Garuda judul identik).
    sebelum = len(df_final_merged)
    df_final_merged = df_final_merged.drop_duplicates(subset=["paper_id"], keep="first")
    print(f"[*] Dedup by paper_id: {sebelum} -> {len(df_final_merged)}")

    file_output = OUTPUT_DIR / "data_publikasi_merged.csv"
    df_final_merged.to_csv(file_output, index=False, encoding="utf-8")

    print("\n" + "=" * 60)
    print("KONSOLIDASI SELESAI!")
    print(f"Total Dokumen Unik: {len(df_final_merged)}")
    print(f"Output: {file_output}")
    print("=" * 60)