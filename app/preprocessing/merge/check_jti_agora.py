"""
app/preprocessing/merge/cek_jti_agora.py

Cek 2 hal (tidak mengubah data):
  1. 5 paper 'Jurnal Teknik Industri' ber-ISSN campur: JTI Petra atau JTI kampus lain?
  2. Jurnal 'Agora': milik Petra atau bukan?
Petunjuk: DOI jurnal Petra diduga berprefiks 10.9744/ -> dicocokkan dgn jurnal Petra yang pasti
(Dimensi, Kata Kita, Scriptura, dst.) di bagian 0.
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
KOLOM = ["paper_id", "judul", "jurnal", "tahun", "doi", "issn_all", "penerbit", "sumber"]


def prefix_doi(doi: str) -> str:
    d = str(doi).lower().replace("https://doi.org/", "").strip()
    return d.split("/")[0] if "/" in d else "(kosong)"


def tampil(sub):
    cols = [c for c in KOLOM if c in sub.columns]
    for _, r in sub[cols].iterrows():
        print(f"  {r.get('paper_id', '')} | {str(r['judul'])[:60]}")
        print(f"      DOI: {r.get('doi', '') or '-'}  (prefiks {prefix_doi(r.get('doi', ''))})")
        print(f"      ISSN: {r.get('issn_all', '')} | penerbit: {r.get('penerbit', '') or '-'} | sumber: {r.get('sumber', '')}")


def main():
    df = pd.read_csv(TIER_CSV, dtype=str, keep_default_na=False)
    print(f"INPUT: {TIER_CSV}\n")

    # 0. Validasi dugaan prefiks DOI Petra pada jurnal internal yang sudah pasti
    pasti = ["Dimensi", "K ta Kita", "Scriptura", "Petra International Journal of Business Studies",
             "Civil Engineering Dimension", "Jurnal Manajemen Pemasaran"]
    ref = df[df["jurnal"].isin(pasti) & (df["doi"].str.strip() != "")]
    print("=" * 70)
    print("0) PREFIKS DOI pada jurnal Petra yang sudah pasti")
    print("=" * 70)
    print(ref.assign(prefiks=ref["doi"].apply(prefix_doi)).groupby(["jurnal", "prefiks"]).size().to_string())

    # 1. JTI ber-ISSN campur
    print("\n" + "=" * 70)
    print("1) 'Jurnal Teknik Industri' dengan ISSN campur")
    print("=" * 70)
    jti = df[(df["jurnal"].str.strip().str.lower() == "jurnal teknik industri")
             & df["issn_all"].str.contains("1978-1431|2527-4112", regex=True)]
    print(f"Jumlah: {len(jti)}")
    tampil(jti)

    # 2. Agora
    print("\n" + "=" * 70)
    print("2) Jurnal 'Agora'")
    print("=" * 70)
    ag = df[df["jurnal"].str.contains(r"\bagora\b", case=False, regex=True)]
    print(f"Jumlah: {len(ag)} | variasi nama: {sorted(ag['jurnal'].unique())}")
    print("Prefiks DOI:", ag["doi"].apply(prefix_doi).value_counts().to_dict())
    if "penerbit" in ag.columns:
        print("Penerbit  :", ag["penerbit"].replace("", "(kosong)").value_counts().to_dict())
    print("ISSN      :", ag["issn_all"].replace("", "(kosong)").value_counts().to_dict())
    print("\n3 contoh:")
    tampil(ag.head(3))


if __name__ == "__main__":
    main()