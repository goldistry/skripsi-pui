"""
app/preprocessing/merge/cek_agora_detail.py

Detail untuk 2 kasus tabrakan nama jurnal (tidak mengubah data):
  1. 26 paper 'Agora' dari Garuda (tanpa DOI): Agora Trisakti (arsitektur) atau Agora Petra (manajemen)?
  2. GRD_a8193e327c3a (JTI Universitas Pelita Bangsa): apakah salah ditandai jurnal internal Petra?
"""

from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
TIER_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_gabungan_tier.csv"


def main():
    df = pd.read_csv(TIER_CSV, dtype=str, keep_default_na=False)

    ag = df[df["jurnal"].str.contains(r"\bagora\b", case=False, regex=True)].copy()
    ag["jenis"] = ag["doi"].str.contains("10.25105").map({True: "DOI Trisakti", False: "Garuda tanpa DOI"})
    print("=" * 70)
    print("1) AGORA")
    print("=" * 70)
    print("Prodi per jenis:")
    print(ag.groupby("jenis")["prodi"].value_counts().to_string())
    print("\nTier SINTA per jenis:")
    print(ag.groupby("jenis")["sinta_tier_historis"].value_counts().to_string())
    print("\nJudul (maks 12) + link, yang Garuda tanpa DOI:")
    link_col = next((c for c in ["link_external", "link", "url"] if c in ag.columns), None)
    for _, r in ag[ag["jenis"] == "Garuda tanpa DOI"].head(12).iterrows():
        print(f"  {r['tahun']} | {str(r['judul'])[:70]}")
        if link_col:
            print(f"       {r[link_col]}")

    print("\n" + "=" * 70)
    print("2) GRD_a8193e327c3a")
    print("=" * 70)
    cols = [c for c in ["paper_id", "judul", "jurnal", "issn_all", "penerbit", "jurnal_internal_petra",
                        "jurnal_internal_via", "sinta_tier_historis", "sinta_sumber", "prodi", "dosen_cocok"]
            if c in df.columns]
    print(df[df["paper_id"] == "GRD_a8193e327c3a"][cols].T.to_string())


if __name__ == "__main__":
    main()