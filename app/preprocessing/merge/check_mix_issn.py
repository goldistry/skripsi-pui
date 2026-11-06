"""
app/preprocessing/merge/cek_issn_campur.py

Seberapa besar masalah 'ISSN tercampur' (satu paper punya >2 ISSN karena ISSN dari
beberapa sumber digabung) dan apakah itu memengaruhi tier Scopus/SINTA.
Tidak mengubah data. Taruh di folder yang sama dengan enrich_tier_corpus.py.
Output: data/review/issn_campur.csv
"""

import pandas as pd

from enrich_tier_corpus import BASE_DIR, issns_of

TIER_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_gabungan_tier.csv"
OUT_CSV = BASE_DIR / "data" / "review" / "issn_campur.csv"
KOLOM_ISSN_SUMBER = ["issn_scopus", "issn_openalex", "issn_garuda"]   # dipakai kalau ada


def main():
    df = pd.read_csv(TIER_CSV, dtype=str, keep_default_na=False)
    df["n_issn"] = df.apply(lambda r: len(issns_of(r)), axis=1)
    campur = df[df["n_issn"] > 2].copy()

    print("=" * 70)
    print("DISTRIBUSI JUMLAH ISSN PER PAPER")
    print("=" * 70)
    print(df["n_issn"].value_counts().sort_index().to_string())
    print(f"\nPaper dengan >2 ISSN: {len(campur)}")
    print("\nPer kombinasi sumber:")
    print(campur["sumber"].value_counts().to_string())

    q = campur["scopus_tier_akhir"].isin(["Q1", "Q2", "Q3", "Q4"])
    s = campur["sinta_tier_historis"].str.upper().str.match(r"^S[1-6]$")
    print("\nDampak ke tier (di antara paper >2 ISSN):")
    print(f"  punya kuartil Scopus    : {int(q.sum())}  (Q1/Q2: {int(campur['scopus_tier_akhir'].isin(['Q1','Q2']).sum())})")
    print(f"  SINTA S1-S6 (warisan)   : {int((s & (campur['sinta_sumber'] != 'sinta_lookup')).sum())}")
    print(f"  SINTA S1-S6 (lookup)    : {int((s & (campur['sinta_sumber'] == 'sinta_lookup')).sum())}")

    print("\nPaper >2 ISSN yang dapat kuartil Scopus (cek: ISSN yang dipakai milik jurnal itu?):")
    for _, r in campur[q].head(25).iterrows():
        print(f"  {r['scopus_tier_akhir']} | {r['jurnal'][:45]:45s} | pakai {r['scopus_issn_dipakai']} "
              f"| semua: {r.get('issn_all', '')}")

    ada = [c for c in KOLOM_ISSN_SUMBER if c in df.columns]
    print(f"\nKolom ISSN per sumber di file: {ada or 'TIDAK ADA (hanya gabungan)'}")

    cols = [c for c in ["paper_id", "judul", "jurnal", "tahun", "sumber", "issn_l", "issn_all", *ada,
                        "scopus_tier_akhir", "scopus_issn_dipakai", "sinta_tier_historis", "sinta_sumber",
                        "sinta_catatan", "n_issn"] if c in campur.columns]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    campur[cols].to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nDaftar lengkap: {OUT_CSV}")


if __name__ == "__main__":
    main()