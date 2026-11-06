"""
app/data_collection/check_issn_completeness.py

Script pengecekan manual kelengkapan ISSN pada data publikasi hasil OpenAlex.
Bukan bagian dari pipeline utama (fetch_openalex.py)  - sblm SINTA

Menghasilkan:
  1. Ringkasan angka di terminal.
  2. CSV daftar publikasi "ada nama jurnal, tanpa ISSN" -> kandidat fuzzy-name-matching.
  3. CSV daftar publikasi "tanpa nama jurnal sama sekali" -> kemungkinan preprint/
     repository, cek manual sebelum diputuskan cara treatment-nya di Kriteria 1.
"""

import pandas as pd
from pathlib import Path

# Path setup -- pola sama seperti fetch_openalex.py (file ini di app/data_collection/)
BASE_DIR   = Path(__file__).resolve().parents[2]
DATA_DIR   = BASE_DIR / "data" / "publikasi"
REVIEW_DIR = BASE_DIR / "data" / "review"   # folder baru, khusus output review manual
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

# perlu ganti nama file ini kalau CSV sudah diperbarui saat run fetch_openalex.py terbaru
CSV_FILE = DATA_DIR / "data_publikasi_petra_20260828_0910.csv"


def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {csv_path}")

    df = pd.read_csv(csv_path)

    for kolom in ("issn_all", "jurnal"):
        if kolom not in df.columns:
            raise KeyError(
                f"Kolom '{kolom}' tidak ada di CSV. Pastikan ini hasil dari "
                f"transform_to_dataframe() versi yang sudah menambahkan issn_l/issn_all."
            )
    return df


def cek_kelengkapan_issn(df: pd.DataFrame) -> dict:
    issn_kosong = df["issn_all"].fillna("") == ""
    jurnal_kosong = df["jurnal"].fillna("") == ""

    df_ada_nama_jurnal = df[issn_kosong & ~jurnal_kosong]
    df_tanpa_jurnal_sama_sekali = df[issn_kosong & jurnal_kosong]

    n_total = len(df)
    n_tanpa_issn = int(issn_kosong.sum())
    pct = (n_tanpa_issn / n_total * 100) if n_total else 0.0

    print("=" * 60)
    print("CEK KELENGKAPAN ISSN")
    print("=" * 60)
    print(f"Total baris                         : {n_total}")
    print(f"Tanpa ISSN                          : {n_tanpa_issn} ({pct:.1f}%)")
    print(f"  - masih ada nama jurnal           : {len(df_ada_nama_jurnal)}")
    print(f"  - tanpa nama jurnal sama sekali    : {len(df_tanpa_jurnal_sama_sekali)}")
    print("=" * 60)

    return {
        "df_ada_nama_jurnal": df_ada_nama_jurnal,
        "df_tanpa_jurnal_sama_sekali": df_tanpa_jurnal_sama_sekali,
    }


def review_ada_nama_jurnal(df_ada_nama_jurnal: pd.DataFrame) -> None:
    """
    Baris yang masih punya nama jurnal, cuma ISSN kosong -> kandidat
    fuzzy-name-matching ke SINTA. Cek dulu: banyak jurnal unik, atau cuma
    segelintir jurnal dengan banyak publikasi? Itu menentukan seberapa berat
    kerja verifikasi manual nanti.
    """
    if df_ada_nama_jurnal.empty:
        print("\n(Tidak ada baris di kategori 'ada nama jurnal, tanpa ISSN'.)")
        return

    counts = df_ada_nama_jurnal["jurnal"].value_counts()
    print("\n--- Distribusi nama jurnal (ada nama, tanpa ISSN) ---")
    print(counts.to_string())
    print(f"\nJumlah jurnal UNIK di kategori ini: {counts.shape[0]}")

    out_path = REVIEW_DIR / "review_ada_nama_jurnal_tanpa_issn.csv"
    df_ada_nama_jurnal[["paper_id", "judul", "jurnal", "penerbit", "doi"]].to_csv(
        out_path, index=False, encoding="utf-8"
    )
    print(f"Detail tersimpan untuk review manual: {out_path}")


def review_tanpa_jurnal_sama_sekali(df_tanpa_jurnal: pd.DataFrame) -> None:
    """
    Baris tanpa ISSN maupun nama jurnal -- tidak bisa diperbaiki fuzzy
    matching apa pun. Perlu dicek manual (kolom link_external/doi) apakah
    memang preprint/repository, supaya bisa ditandai eksplisit "tidak dapat
    dinilai komponen indeks jurnal" -- bukan diberi skor 0, karena maknanya
    beda dari "terindeks tapi tidak terakreditasi".
    """
    if df_tanpa_jurnal.empty:
        print("\n(Tidak ada baris di kategori 'tanpa jurnal sama sekali'.)")
        return

    print(f"\n--- {len(df_tanpa_jurnal)} baris tanpa ISSN & tanpa nama jurnal ---")
    print("15 contoh judul untuk dicek manual (preprint/repository/dataset?):")
    print(df_tanpa_jurnal[["judul", "link_external", "doi"]].head(15).to_string(index=False))

    out_path = REVIEW_DIR / "review_tanpa_jurnal_sama_sekali.csv"
    df_tanpa_jurnal[["paper_id", "judul", "link_external", "doi", "penerbit"]].to_csv(
        out_path, index=False, encoding="utf-8"
    )
    print(f"\nDaftar lengkap tersimpan untuk review manual: {out_path}")

import re

# Mapping prefix DOI umum -> penerbit/tipe (bukan daftar lengkap, cukup untuk
# identifikasi cepat pola dominan; prefix tak dikenal akan ditandai untuk cek manual (https://api.crossref.org/prefixes/10.1109))
PREFIX_MAP = {
    "10.1109": "IEEE",
    "10.1145": "ACM",
    "10.2991": "Atlantis Press SARL",
    "10.1117": "SPIE-Intl Soc Optical Eng",
    "10.1007": "Springer Science and Business Media LLC",
    "10.1016": "Elsevier BV",
    "10.3390": "MDPI AG",
}


def analisis_doi_prefix(df_tanpa_jurnal: pd.DataFrame) -> None:
    """
    Identifikasi pola penerbit dari prefix DOI untuk baris yang tidak
    punya nama jurnal sama sekali. Prosiding konferensi (IEEE/ACM/Atlantis
    Press dll.) secara struktural memang tidak punya ISSN/quartile Scopus,
    ini BUKAN data kotor yang perlu "diperbaiki".
    """
    if df_tanpa_jurnal.empty or "doi" not in df_tanpa_jurnal.columns:
        return

    def ambil_prefix(doi):
        if not isinstance(doi, str):
            return None
        m = re.search(r"10\.\d{4,9}", doi)
        return m.group(0) if m else None

    prefixes = df_tanpa_jurnal["doi"].apply(ambil_prefix)
    counts = prefixes.value_counts()

    print("\n--- Distribusi prefix DOI (baris tanpa nama jurnal) ---")
    for prefix, jumlah in counts.items():
        label = PREFIX_MAP.get(prefix, "TIDAK DIKENALI -- cek manual")
        print(f"{prefix:15s} : {jumlah:4d}  -> {label}")

    n_prosiding_diketahui = prefixes.isin(
        [p for p, v in PREFIX_MAP.items() if "prosiding" in v.lower()]
    ).sum()
    print(f"\nPerkiraan minimum prosiding konferensi: {n_prosiding_diketahui} "
          f"dari {len(df_tanpa_jurnal)} baris (berdasarkan prefix yang cocok pola konferensi).")

def main():
    df = load_data(CSV_FILE)
    hasil = cek_kelengkapan_issn(df)
    review_ada_nama_jurnal(hasil["df_ada_nama_jurnal"])
    review_tanpa_jurnal_sama_sekali(hasil["df_tanpa_jurnal_sama_sekali"])
    analisis_doi_prefix(hasil["df_tanpa_jurnal_sama_sekali"])

if __name__ == "__main__":
    main()