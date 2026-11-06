"""
app/preprocessing/merge/uji_sinta_lookup.py

Uji lookup SINTA versi baru pada 7 jurnal yang tadinya 'tak ditemukan' padahal Garuda
mencatatnya terakreditasi. Tidak mengubah data/cache. Taruh di folder yang sama dengan
enrich_tier_corpus.py.
"""

import pandas as pd

from enrich_tier_corpus import BASE_DIR, issns_of, sinta_lookup, sinta_tier_tahun

PAPER_IDS = ["W4200448519", "W4220883843", "W4378471714", "W4417365011",
             "W3137412339", "W4293825600", "W3162147056"]
TIER_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_gabungan_tier.csv"


def main():
    df = pd.read_csv(TIER_CSV, dtype=str, keep_default_na=False)
    sub = df[df["paper_id"].isin(PAPER_IDS)].drop_duplicates("jurnal")
    berhasil = 0
    for _, row in sub.iterrows():
        issns = issns_of(row)
        print(f"\n>> {row['jurnal']} | ISSN data: {issns or '-'} | tahun {row['tahun']} "
              f"| Garuda: {row['sinta_tier_historis']}")
        hasil = sinta_lookup(str(row["jurnal"]), issns)
        if hasil is None:
            print("   GAGAL koneksi / diblokir")
        elif not hasil:
            print("   tetap tidak ditemukan")
        else:
            berhasil += 1
            print(f"   KETEMU: {hasil['nama']} | ISSN SINTA {hasil['issn']} | via {hasil['via']}")
            print(f"   tier tahun {row['tahun']}: {sinta_tier_tahun(hasil, row['tahun'][:4])}")
    print(f"\nKetemu {berhasil}/{len(sub)} jurnal unik")


if __name__ == "__main__":
    main()