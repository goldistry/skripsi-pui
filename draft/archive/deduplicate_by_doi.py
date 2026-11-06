"""
app/preprocessing/deduplicate_by_doi.py

Deduplikasi akhir berbasis DOI (proposal 7.4.7). Dijalankan SETELAH
check_lang_detection.py, SEBELUM translate.py -- supaya translate.py
tidak memproses paper yang sama dua kali (buang kuota Gemini percuma)
dan supaya volume publikasi per dosen (Kriteria 1) tidak terhitung ganda.

CATATAN PENTING soal deteksi duplikat:
pandas .duplicated() memperlakukan semua nilai NaN/kosong sebagai "sama
satu sama lain" -- sehingga baris dengan DOI kosong akan salah terdeteksi
sebagai "duplikat" satu sama lain padahal belum tentu paper yang sama.
Baris ber-DOI kosong SENGAJA dikecualikan dari pengecekan ini.

Aturan merge untuk duplikat asli (DOI sama, terverifikasi):
  - Metadata (jurnal, tier, ISSN, tipe_sumber) diambil dari baris dengan
    prioritas source tertinggi: journal > conference > book series >
    repository > lainnya -- karena versi jurnal/conference resmi adalah
    identitas ilmiah yang sah, sedangkan repository/preprint umumnya
    cuma salinan arsip.
  - total_kutipan diambil NILAI MAKSIMUM di antara duplikat (bukan
    dijumlah) -- pendekatan konservatif krn tidak ada jaminan sitasi di
    kedua entri OpenAlex genuinely independen (berisiko double count
    kalau dijumlah).
  - Baris yang "kalah" dibuang dari corpus, dicatat di CSV audit trail.
"""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
INPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_terindeks_final.csv"
OUTPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_deduplicated.csv"
LOG_DIR = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

PRIORITAS_SOURCE = {
    "journal": 4,
    "conference": 3,
    "book series": 2,
    "ebook platform": 2,
    "repository": 1,
}


def skor_prioritas(tipe_sumber) -> int:
    if pd.isna(tipe_sumber):
        return -1
    return PRIORITAS_SOURCE.get(tipe_sumber, 0)


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    n_awal = len(df)

    # Kecualikan DOI kosong dari pengecekan -- itu bukan duplikat sungguhan,
    # cuma sama-sama kosong (lihat catatan pandas.duplicated() di docstring).
    doi_kosong = df["doi"].isna() | (df["doi"].astype(str).str.strip() == "")
    df_ada_doi = df[~doi_kosong].copy()
    df_tanpa_doi = df[doi_kosong].copy()

    duplikat_mask = df_ada_doi["doi"].duplicated(keep=False)
    df_duplikat = df_ada_doi[duplikat_mask]
    df_unik = df_ada_doi[~duplikat_mask]

    print(f"Total baris                : {n_awal}")
    print(f"Tanpa DOI (dikecualikan)    : {len(df_tanpa_doi)}")
    print(f"DOI unik (aman)             : {len(df_unik)}")
    print(f"Terlibat dalam duplikat asli: {len(df_duplikat)} baris ({df_duplikat['doi'].nunique()} DOI unik)")

    baris_terpilih = []
    baris_dibuang = []

    for doi, grup in df_duplikat.groupby("doi"):
        grup = grup.copy()
        grup["_skor_prioritas"] = grup["tipe_sumber"].apply(skor_prioritas)
        grup_sorted = grup.sort_values("_skor_prioritas", ascending=False)

        pemenang = grup_sorted.iloc[0].copy()
        kalah = grup_sorted.iloc[1:]

        # Ambil total_kutipan MAKSIMUM di antara semua duplikat dalam grup ini
        pemenang["total_kutipan"] = grup["total_kutipan"].max()

        baris_terpilih.append(pemenang.drop("_skor_prioritas"))
        for _, row in kalah.iterrows():
            baris_dibuang.append({
                "paper_id_dibuang": row["paper_id"],
                "paper_id_dipertahankan": pemenang["paper_id"],
                "doi": doi,
                "judul": row["judul"],
                "alasan": f"kalah prioritas source ({row['tipe_sumber']} vs {pemenang['tipe_sumber']})",
            })

    df_hasil_merge = pd.DataFrame(baris_terpilih)

    df_final = pd.concat([df_unik, df_hasil_merge, df_tanpa_doi], ignore_index=True)

    print(f"\nTotal setelah dedup: {len(df_final)} (dibuang: {n_awal - len(df_final)})")

    df_final.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Tersimpan: {OUTPUT_CSV}")

    if baris_dibuang:
        df_dibuang = pd.DataFrame(baris_dibuang)
        out_log = LOG_DIR / "dedup_dropped_records.csv"
        df_dibuang.to_csv(out_log, index=False, encoding="utf-8")
        print(f"Detail baris yang dibuang (audit trail): {out_log}")
        print(df_dibuang[["paper_id_dibuang", "paper_id_dipertahankan", "alasan"]].to_string(index=False))


if __name__ == "__main__":
    main()