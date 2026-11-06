"""
app/preprocessing/cek_preprint_duplikat.py

Cek apakah baris tipe 'preprint' punya "kembaran" versi published (tipe
'article') di corpus -- karena preprint & versi terbitnya sering punya DOI
BERBEDA, sehingga LOLOS dari dedup DOI (deduplicate_by_doi.py) meski
kontennya sama.

Alat bantu keputusan manual (populasi kecil), BUKAN pipeline rutin:
  - preprint yang punya kembaran article -> kandidat dihapus (versi
    published lebih baik, sudah peer-reviewed)
  - preprint yang unik -> boleh dipertahankan utk topic modeling (skor
    tier jurnal = 0 nanti di Kriteria 1)
"""

import difflib
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
# Sesuaikan ke file corpus terbaru Anda yang sudah punya kolom tipe_publikasi:
INPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_dengan_deteksi_bahasa.csv"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

AMBANG_MIRIP = 0.85  # rasio kemiripan judul yg dianggap "kembaran"


def rasio_mirip(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio()


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")

    df_preprint = df[df["tipe_publikasi"] == "preprint"].copy()
    df_article = df[df["tipe_publikasi"] == "article"].copy()

    print(f"Total preprint: {len(df_preprint)}")
    print(f"Total article (pembanding): {len(df_article)}\n")

    hasil = []
    for _, row in df_preprint.iterrows():
        judul_pre = row["judul"]
        skor_mirip = df_article["judul"].apply(lambda j: rasio_mirip(j, judul_pre))
        skor_maks = skor_mirip.max() if len(df_article) > 0 else 0.0

        if skor_maks >= AMBANG_MIRIP:
            idx_kembaran = skor_mirip.idxmax()
            kembaran = df_article.loc[idx_kembaran]
            status = "ADA KEMBARAN (kandidat hapus)"
            judul_kembaran = kembaran["judul"]
            pid_kembaran = kembaran["paper_id"]
        else:
            status = "unik (boleh dipertahankan)"
            judul_kembaran = ""
            pid_kembaran = ""

        print(f"[{status}] {str(judul_pre)[:55]}")
        if judul_kembaran:
            print(f"     kembaran (sim={skor_maks:.2f}): {str(judul_kembaran)[:55]}")

        hasil.append({
            "paper_id_preprint": row["paper_id"],
            "judul_preprint": judul_pre,
            "status": status,
            "skor_kemiripan": round(skor_maks, 3),
            "paper_id_article_kembaran": pid_kembaran,
            "judul_article_kembaran": judul_kembaran,
        })

    out_path = REVIEW_DIR / "cek_preprint_duplikat.csv"
    pd.DataFrame(hasil).to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nTersimpan: {out_path}")
    print("Buka file ini, cek manual tiap baris ber-status 'ADA KEMBARAN' -- "
          "konfirmasi apakah benar paper yang sama sebelum memutuskan hapus.")


if __name__ == "__main__":
    main()