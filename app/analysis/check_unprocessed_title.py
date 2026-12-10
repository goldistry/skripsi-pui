"""
app/analysis/cek_judul_tidak_diproses.py   (HANYA MEMBACA)
Cek 110 judul yang bahasa_judul_asli-nya kosong ("tidak_diproses") di korpus analisis:
  1. Benarkah semuanya paper tanpa abstrak / tidak layak topik?
  2. Apakah title_en-nya sudah berbahasa Inggris (sudah ditranslasi), atau masih judul asli berbahasa Indonesia?
Jalankan dari folder analysis:  python cek_judul_tidak_diproses.py
"""
import re
from pathlib import Path

import pandas as pd


def base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit("Tidak menemukan data/dosen/Dosen.csv")


BASE = base_dir(Path(__file__).resolve())
CORPUS = BASE / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
OUT = BASE / "data" / "review" / "bab3" / "cek_judul_tidak_diproses.csv"

# kata fungsi bahasa Indonesia yang hampir tidak pernah muncul di judul berbahasa Inggris
KATA_ID = r"\b(?:yang|dan|di|pada|dengan|untuk|terhadap|dalam|dari|sebagai|melalui|berbasis|pengaruh|analisis|" \
          r"perancangan|penerapan|studi|kasus|pengembangan|penggunaan)\b"


def benar(s) -> bool:
    return str(s).strip().lower() == "true"


df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
for kol in ["tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan"]:
    df = df[~df[kol].map(benar)]
print(f"Korpus analisis: {len(df)} (harus 2247)")

# kamus data: kolom ini terisi 2869/2869, jadi "tidak diproses" tersimpan sebagai teks, bukan sel kosong
print("Isi kolom bahasa_judul_asli:")
print(df["bahasa_judul_asli"].str.strip().str.lower().replace("", "(kosong)").value_counts().to_string())
m = ~df["bahasa_judul_asli"].str.strip().str.lower().isin(["en", "id", "zh"])
t = df[m].copy()
print(f"\nJudul selain en/id/zh (= tidak diproses deteksi bahasa): {len(t)} (harus 110)")

print("\n1) Apakah semuanya paper tanpa abstrak / tidak layak topik?")
t["punya_abstrak"] = t["abstract"].str.strip() != ""
print(pd.crosstab(t["punya_abstrak"], t["layak_topik"].map(benar).rename("layak_topik"), margins=True))
print("\n   translate_status:")
print(t["translate_status"].value_counts().to_string())

print("\n2) Apakah title_en sudah bahasa Inggris?")
t["title_en_sama_judul"] = t["title_en"].str.strip().str.lower() == t["judul"].str.strip().str.lower()
t["title_en_berbau_indonesia"] = t["title_en"].str.lower().str.contains(KATA_ID, regex=True)
t["judul_berbau_indonesia"] = t["judul"].str.lower().str.contains(KATA_ID, regex=True)
print(f"   title_en sama persis dengan judul asli          : {int(t['title_en_sama_judul'].sum())}")
print(f"   judul asli tampak berbahasa Indonesia            : {int(t['judul_berbau_indonesia'].sum())}")
print(f"   title_en MASIH tampak berbahasa Indonesia (masalah): {int(t['title_en_berbau_indonesia'].sum())}")

masalah = t[t["title_en_berbau_indonesia"]]
if len(masalah):
    print("\n   Contoh title_en yang masih berbahasa Indonesia:")
    for _, r in masalah.head(15).iterrows():
        print(f"   - [{r['paper_id']}] pkm={r.get('pkm', '')} | {r['title_en'][:100]}")

t[["paper_id", "judul", "title_en", "punya_abstrak", "layak_topik", "layak_topik_final", "pkm", "translate_status",
   "title_en_sama_judul", "judul_berbau_indonesia", "title_en_berbau_indonesia"]].to_csv(OUT, index=False,
                                                                                     encoding="utf-8-sig")
print(f"\nDaftar lengkap: {OUT}")
print("""
Cara membaca:
- Bagian 1: kalau semua baris 'punya_abstrak = False' (atau layak_topik = False), kalimat
  "tidak melalui deteksi bahasa karena papernya tidak memiliki abstrak" benar -> hapus [CEK].
  Kalau ada yang punya abstrak, kalimatnya perlu diganti.
- Bagian 2: kalau 'title_en MASIH tampak berbahasa Indonesia' = 0 (dan contoh di CSV terlihat Inggris),
  judul-judul ini sudah ditranslasi walau bahasanya tidak dicatat -> aman.
  Kalau > 0, paper itu di-embed dengan judul berbahasa Indonesia -> perlu ditranslasi lalu embedding diulang.
  Deteksi pakai daftar kata, jadi bisa meleset; buka CSV-nya dan lihat sekilas.""")