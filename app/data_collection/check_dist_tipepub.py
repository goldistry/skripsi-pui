"""
app/data_collection/cek_distribusi_tipe_publikasi.py

Analisis distribusi tipe_publikasi di seluruh corpus + deteksi anomali
klasifikasi (mis. conference-paper yang ke-link ke source jurnal, dataset/
dissertation yang lolos ke tahap indexing, dsb).

Ini alat bantu keputusan cakupan Kriteria 1 -- bukan bagian pipeline utama.
"""

import pandas as pd
from pathlib import Path

# Pola path sama seperti fetch_openalex.py (file ini di app/data_collection/)
BASE_DIR = Path(__file__).resolve().parents[2]
CSV_PATH = BASE_DIR / "data" / "publikasi" / "data_publikasi_terindeks_final.csv"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)


def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {csv_path}")
    df = pd.read_csv(csv_path)

    kolom_wajib = ["tipe_publikasi", "tipe_sumber", "jurnal", "issn_all", "status_indeks_akhir"]
    hilang = [k for k in kolom_wajib if k not in df.columns]
    if hilang:
        raise KeyError(f"Kolom berikut tidak ada di CSV: {hilang}")
    return df


def distribusi_tipe_publikasi(df: pd.DataFrame) -> None:
    print("=" * 70)
    print("1. DISTRIBUSI tipe_publikasi -- SELURUH CORPUS")
    print("=" * 70)
    n_total = len(df)
    counts = df["tipe_publikasi"].value_counts(dropna=False)
    for tipe, jumlah in counts.items():
        pct = jumlah / n_total * 100
        label = tipe if pd.notna(tipe) else "(kosong/None)"
        print(f"  {label:25s} : {jumlah:5d}  ({pct:4.1f}%)")
    print(f"\n  Total baris: {n_total}")


def cek_kategori_beresiko(df: pd.DataFrame) -> None:
    """
    Tipe yang bukan artikel riset penuh (meta-konten atau non-publikasi
    ilmiah) -- perlu diputuskan apakah dikeluarkan dari corpus Kriteria 1.
    """
    print("\n" + "=" * 70)
    print("2. KATEGORI BERISIKO (bukan artikel riset penuh)")
    print("=" * 70)

    kategori_meta = ["peer-review", "editorial", "letter", "erratum", "retraction"]
    kategori_non_publikasi = ["dataset", "dissertation", "report", "grant", "supplementary-materials"]

    for label, daftar_tipe in [
        ("Meta-konten (bukan artikel riset)", kategori_meta),
        ("Kemungkinan bukan 'publikasi' sesuai cakupan proposal", kategori_non_publikasi),
    ]:
        subset = df[df["tipe_publikasi"].isin(daftar_tipe)]
        print(f"\n-- {label} --")
        if subset.empty:
            print("  Tidak ditemukan. Aman.")
        else:
            print(subset["tipe_publikasi"].value_counts().to_string())
            print(f"  Total: {len(subset)} baris ({len(subset)/len(df)*100:.1f}% dari corpus)")

            out_path = REVIEW_DIR / f"review_{label[:20].replace(' ', '_').lower()}.csv"
            kolom_export = ["paper_id", "judul", "tipe_publikasi", "jurnal", "status_indeks_akhir"]
            subset[kolom_export].to_csv(out_path, index=False, encoding="utf-8")
            print(f"  Detail tersimpan: {out_path}")


def cek_anomali_conference_paper(df: pd.DataFrame) -> None:
    """
    conference-paper SEHARUSNYA punya tipe_sumber == 'conference'.
    Kalau ternyata ke-link ke source 'journal', itu anomali klasifikasi
    OpenAlex yang perlu dicek manual -- bisa jadi jurnal yang menerbitkan
    prosiding sebagai suplemen, atau salah link source.
    """
    print("\n" + "=" * 70)
    print("3. ANOMALI: conference-paper vs tipe_sumber")
    print("=" * 70)

    df_conf_paper = df[df["tipe_publikasi"] == "conference-paper"]
    print(f"Total baris tipe_publikasi == 'conference-paper': {len(df_conf_paper)}")
    print("\nDistribusi tipe_sumber untuk baris-baris ini:")
    print(df_conf_paper["tipe_sumber"].value_counts(dropna=False).to_string())

    n_anomali = (df_conf_paper["tipe_sumber"] == "journal").sum()
    if n_anomali > 0:
        print(f"\n  {n_anomali} conference-paper ter-link ke source bertipe 'journal' -- ANOMALI.")
        df_anomali = df_conf_paper[df_conf_paper["tipe_sumber"] == "journal"]
        out_path = REVIEW_DIR / "review_anomali_conferencepaper_di_journal.csv"
        df_anomali[["paper_id", "judul", "jurnal", "issn_all", "status_indeks_akhir"]].to_csv(
            out_path, index=False, encoding="utf-8"
        )
        print(f"  Detail tersimpan untuk cek manual: {out_path}")
    else:
        print("\nTidak ada anomali jenis ini.")


def cek_dampak_ke_status_indeks(df: pd.DataFrame) -> None:
    """
    Cross-check: tipe non-artikel yang MUNGKIN sudah kepalang dapat
    status_indeks_akhir dari pipeline matching, padahal semestinya
    dikeluarkan dari perhitungan sejak awal (tergantung keputusan cakupan).
    """
    print("\n" + "=" * 70)
    print("4. STATUS INDEKS UNTUK TIPE NON-'article' (cek dampak ke pipeline scoring)")
    print("=" * 70)

    df_non_article = df[df["tipe_publikasi"] != "article"]
    if df_non_article.empty:
        print("Semua baris bertipe 'article'. Tidak ada yang perlu dicek.")
        return

    tabel_silang = pd.crosstab(df_non_article["tipe_publikasi"], df_non_article["status_indeks_akhir"])
    print(tabel_silang.to_string())
    print(
        f"\nTotal non-'article': {len(df_non_article)} baris "
        f"({len(df_non_article)/len(df)*100:.1f}% dari corpus)."
    )
    print(
        "Perhatikan kolom status_indeks_akhir di tabel ini -- kalau ada tipe yang "
        "seharusnya dikeluarkan dari corpus (dataset/dissertation/dll) tapi sudah "
        "kadung dapat status seperti 'Terindeks Scopus'/'tidak_terakreditasi', "
        "berarti filter tipe publikasi perlu diterapkan SEBELUM tahap matching "
        "indeks jurnal, bukan sesudahnya."
    )


def main():
    df = load_data(CSV_PATH)
    distribusi_tipe_publikasi(df)
    cek_kategori_beresiko(df)
    cek_anomali_conference_paper(df)
    cek_dampak_ke_status_indeks(df)


if __name__ == "__main__":
    main()