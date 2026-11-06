"""
app/preprocessing/cleaning_data/cari_alias_di_data.py   (HANYA MEMBACA, tidak mengubah apa pun)

Sebelum mengambil data baru: apakah paper atas nama lengkap dosen (mis. 'Yulia Kendengis') SEBENARNYA SUDAH ADA
di data mentah yang dulu ditarik, tapi terbuang saat filter nama (aturan nama 1 kata)?

Dicari (berdasarkan kata khas nama, mis. 'kendengis') di:
  - Garuda : semua MASTER_GARUDA_SINTA_FINAL_*.csv, master_garuda_temp.csv, garuda_tambahan_temp.csv (kolom penulis)
  - Scopus : scopus_final_status.csv (kolom penulis & penulis_openalex) -> semua baris, termasuk yang BUANG
  - OpenAlex: data_publikasi_petra_*.csv (hanya paper yang DISIMPAN; paper yang terbuang saat fetch tidak tersimpan
              nama penulisnya, jadi OpenAlex tetap perlu ditarik ulang -> tambah_openalex_alias.py)
Lalu dicek apakah paper itu sudah ada di korpus (corpus_gabungan.csv) dan dosen siapa yang tercatat.

Output: data/review/cari_alias_di_data.csv
"""

import re
from pathlib import Path

import pandas as pd

# kata khas nama lengkap (huruf kecil) -> nama dosen di Dosen.csv
KATA_ALIAS = {"kendengis": "Yulia", "sugondo": "Amelia"}


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
PUB = BASE_DIR / "data" / "publikasi"
OUT = BASE_DIR / "data" / "review" / "cari_alias_di_data.csv"


def norm_judul(s) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def baca(f: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(f, dtype=str, keep_default_na=False, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(f, dtype=str, keep_default_na=False, encoding="latin-1")


def cari(df: pd.DataFrame, kolom: list, sumber: str, file: str) -> list:
    kol = [c for c in kolom if c in df.columns]
    if not kol:
        return []
    teks = df[kol].agg(" | ".join, axis=1).str.lower()
    rows = []
    for kata, dosen in KATA_ALIAS.items():
        for i in df.index[teks.str.contains(kata, regex=False)]:
            r = df.loc[i]
            rows.append({"kata": kata, "dosen": dosen, "sumber": sumber, "file": file,
                         "paper_id": r.get("paper_id", ""), "doi": r.get("doi", ""),
                         "tahun": str(r.get("tahun", ""))[:4], "judul": r.get("judul", ""),
                         "status": r.get("_status_final", r.get("_status", "")),
                         "afiliasi_garuda": r.get("afiliasi_garuda", ""),
                         "penulis": str(r.get("penulis_openalex", "") or r.get("penulis", ""))[:200]})
    return rows


def main():
    rows = []
    for pola in ("MASTER_GARUDA_SINTA_FINAL_*.csv", "master_garuda_temp.csv", "garuda_tambahan_temp.csv"):
        for f in sorted(PUB.rglob(pola)):
            rows += cari(baca(f), ["penulis"], "garuda", f.name)
    f_sc = next(iter(sorted(PUB.rglob("scopus_final_status.csv"))), None)
    if f_sc:
        rows += cari(baca(f_sc), ["penulis", "penulis_openalex"], "scopus", f_sc.name)
    for f in sorted(PUB.rglob("data_publikasi_petra_20*.csv")):
        if "enriched" not in f.name:
            rows += cari(baca(f), ["penulis"], "openalex", f.name)

    hasil = pd.DataFrame(rows)
    if hasil.empty:
        print(f"Tidak ditemukan {list(KATA_ALIAS)} di data mentah mana pun.\n"
              "-> Garuda perlu di-scrape tambahan (retrieve_garuda_tambahan.py) dan OpenAlex ditarik ulang "
              "(tambah_openalex_alias.py).")
        return

    # sudah ada di korpus?
    f_k = PUB / "final" / "corpus_gabungan.csv"
    if f_k.exists():
        k = baca(f_k)
        kunci = dict(zip(k["judul"].map(norm_judul), k["dosen_cocok"]))
        doi_k = {d.lower().replace("https://doi.org/", "").strip(): dc
                 for d, dc in zip(k.get("doi", pd.Series(dtype=str)), k["dosen_cocok"]) if d}
        def di_korpus(r):
            d = str(r["doi"]).lower().replace("https://doi.org/", "").strip()
            return doi_k.get(d) if d and d in doi_k else kunci.get(norm_judul(r["judul"]))
        hasil["dosen_di_korpus"] = hasil.apply(di_korpus, axis=1)
        hasil["ada_di_korpus"] = hasil["dosen_di_korpus"].notna()
        hasil["dosen_alias_sudah_tercatat"] = [bool(dc) and d in str(dc) for d, dc in
                                               zip(hasil["dosen"], hasil["dosen_di_korpus"])]
    hasil = hasil.drop_duplicates(["kata", "sumber", "file", "paper_id", "judul"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    hasil.to_csv(OUT, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    for (kata, sumber), g in hasil.groupby(["kata", "sumber"]):
        unik = g.drop_duplicates("judul")
        txt = f"[{kata}] {sumber}: {len(unik)} paper unik"
        if "ada_di_korpus" in unik:
            txt += (f" | sudah di korpus {int(unik['ada_di_korpus'].sum())} "
                    f"(dosen alias sudah tercatat: {int(unik['dosen_alias_sudah_tercatat'].sum())}) | "
                    f"BELUM di korpus {int((~unik['ada_di_korpus']).sum())}")
        print(txt)
        if "status" in unik and unik["status"].str.strip().any():
            print("    status filter: " + ", ".join(f"{s or '-'} {n}" for s, n in unik["status"].value_counts().items()))
    print(f"\nDetail: {OUT}")
    print("Catatan: OpenAlex hanya menyimpan paper yang dulu LOLOS filter. Paper yang hanya ditulis dosen alias-baru\n"
          "(tanpa dosen lain) tidak tersimpan -> tetap perlu tambah_openalex_alias.py.")


if __name__ == "__main__":
    main()