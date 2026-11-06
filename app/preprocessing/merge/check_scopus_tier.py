"""
app/preprocessing/merge/cek_tier_corpus.py

Cek cepat hasil enrich_tier_corpus.py (TIDAK mengubah data):
  1. 31 baris SINTA '(kosong)': karena jurnal kosong atau gagal koneksi?
  2. Scopus Unranked: rincian alasannya (scopus_catatan).
  3. Irisan SINTA x Scopus: berapa paper terhitung di A4 dan A6 sekaligus.
  4. Asal nilai SINTA (warisan sumber lama vs hasil lookup baru).
Output: data/review/tier_kosong.csv
"""

from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
INPUT_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_gabungan_tier.csv"
OUT_CSV = BASE_DIR / "data" / "review" / "tier_kosong.csv"


def main():
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    print(f"INPUT: {INPUT_CSV}  ({len(df)} baris)\n")

    # 1. SINTA kosong
    kosong = df[df["sinta_tier_historis"].str.strip() == ""].copy()
    kosong["penyebab"] = kosong.apply(
        lambda r: "jurnal kosong" if r["jurnal"].strip() == ""
        else ("gagal koneksi" if r.get("sinta_catatan", "").startswith("gagal") else "lainnya"), axis=1)
    print("1) SINTA '(kosong)' per penyebab:")
    print(kosong["penyebab"].value_counts().to_string())
    if "sumber" in kosong.columns:
        print("\n   per sumber:")
        print(kosong["sumber"].value_counts().to_string())

    # 2. Scopus Unranked
    print("\n2) Scopus Unranked per alasan:")
    unr = df[df["scopus_tier_akhir"] == "Unranked"]
    print(unr["scopus_catatan"].replace("", "(tanpa catatan)").value_counts().to_string())

    # 3. Irisan A4 x A6
    a4 = df["sinta_tier_historis"].str.upper().str.match(r"^S[1-6]$")
    a6 = df["scopus_tier_akhir"].isin(["Q1", "Q2"])
    print("\n3) Irisan indikator:")
    print(f"   A4 saja (SINTA S1-S6)  : {int((a4 & ~a6).sum())}")
    print(f"   A6 saja (Scopus Q1/Q2) : {int((a6 & ~a4).sum())}")
    print(f"   A4 dan A6 sekaligus    : {int((a4 & a6).sum())}")
    print(f"   bukan keduanya         : {int((~a4 & ~a6).sum())}")

    # 4. Asal nilai SINTA
    if "sinta_sumber" in df.columns:
        print("\n4) Asal nilai SINTA (hanya yang S1-S6):")
        print(df.loc[a4, "sinta_sumber"].replace("", "(warisan sumber lama)").value_counts().to_string())

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = [c for c in ["paper_id", "judul", "jurnal", "issn", "tahun", "sumber",
                        "sinta_catatan", "penyebab"] if c in kosong.columns]
    kosong[cols].to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nDaftar SINTA kosong: {OUT_CSV}")


if __name__ == "__main__":
    main()