"""
app/preprocessing/cleaning_data/cek_paper_dosen.py   (HANYA MEMBACA, tidak mengubah apa pun)

Menampilkan SEMUA paper milik dosen tertentu (bukan hanya yang tertangkap cek_atribusi_penulis.py), supaya
kasus homonim bisa dicek tuntas per dosen. Contoh: kalau 3 paper Garuda 'Meilinda' ternyata milik Meilinda
dari kampus lain, paper Garuda Meilinda lainnya kemungkinan juga salah, walau tidak tertangkap sinyal.

Paper yang dikecualikan (tipe / jurnal mahasiswa) tidak ditampilkan.

Output: data/review/cek_paper_dosen.csv  (kolom 'keputusan' diisi manual: sah / salah_atribusi / ragu)
"""

import re
from pathlib import Path

import pandas as pd

# Dosen yang dicurigai dari hasil cek_atribusi_penulis.py (nama persis seperti di kolom dosen_cocok)
DOSEN = [
    "Meilinda",
    "Rudy Setiawan",
    "Willyanto",
    "Dewi Pertiwi",
    "Ratih Indriyani",
    "Evelyn",
    "Felecia",
    "Roy Setiawan",
]


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
OUT_CSV = BASE_DIR / "data" / "review" / "cek_paper_dosen.csv"


def pisah(s) -> list:
    return [re.sub(r"\s+", " ", x).strip() for x in re.split(r"[;|]", str(s)) if x.strip()]


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    for kol in ("tipe_dikecualikan", "jurnal_mahasiswa"):
        if kol in df.columns:
            df = df[~df[kol].str.strip().str.lower().eq("true")]
    kol_doi = next((c for c in df.columns if c.lower() == "doi"), None)
    kol_afil = [c for c in df.columns if re.search(r"affil|afil|institu", c, re.I)]
    df["_dosen"] = df["dosen_cocok"].map(pisah)

    rows = []
    for nama in DOSEN:
        g = df[df["_dosen"].map(lambda xs: nama.lower() in [x.lower() for x in xs])]
        if g.empty:
            print(f"[!] '{nama}' tidak ditemukan di dosen_cocok (cek ejaan).")
            continue
        print("=" * 110)
        print(f"{nama}: {len(g)} paper | prodi: {g['prodi'].iloc[0][:50]} | sumber: "
              + ", ".join(f"{k} {v}" for k, v in g["sumber"].value_counts().items()))
        for _, r in g.sort_values(["sumber", "tahun"]).iterrows():
            print(f"  {r['paper_id']:18s} {r['sumber'][:20]:20s} {r['tahun'][:4]} | {r.get('jurnal', '')[:35]:35s} | "
                  f"{r['title_en'][:80] or r['judul'][:80]}")
            rows.append({"dosen_dicek": nama, "keputusan": "", "paper_id": r["paper_id"],
                         "dosen_cocok": r["dosen_cocok"], "prodi": r["prodi"], "sumber": r["sumber"],
                         "tahun": r["tahun"], "jurnal": r.get("jurnal", ""),
                         "doi": r[kol_doi] if kol_doi else "",
                         "afiliasi": " | ".join(r[c] for c in kol_afil if r[c].strip()),
                         "judul": r["judul"], "title_en": r["title_en"]})
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nTotal {len(rows)} baris -> {OUT_CSV}\nIsi kolom 'keputusan': sah / salah_atribusi / ragu")


if __name__ == "__main__":
    main()