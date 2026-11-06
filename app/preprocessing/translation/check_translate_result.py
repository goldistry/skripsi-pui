"""
app/preprocessing/translation/cek_hasil_translate.py   (hanya membaca, tidak mengubah apa pun)

1. Tampilkan baris translate_status = failed / failed_judul (untuk dicek sebelum jalankan ulang).
2. Cek judul 'success_judul' yang dicap "sudah EN": apakah masih mengandung kata Indonesia umum?
   (Gemini bisa saja mengembalikan judul Indonesia apa adanya -> tercatat "sudah EN" padahal bukan.)
"""

import re
from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_translated.csv"

KATA_ID = re.compile(r"\b(dan|yang|di|pada|dengan|untuk|dalam|terhadap|analisis|pengaruh|studi|kasus|"
                     r"perancangan|penerapan|sistem|pembelajaran|melalui|sebagai|dari|ke|oleh|tentang|"
                     r"implementasi|evaluasi|peran|tinjauan|upaya|strategi|masyarakat|kota|jawa|timur)\b", re.I)


def main():
    df = pd.read_csv(CSV, dtype=str, keep_default_na=False)

    gagal = df[df["translate_status"].isin(["failed", "failed_judul"])]
    print(f"=== GAGAL: {len(gagal)} ===")
    for _, r in gagal.iterrows():
        print(f"\n{r['paper_id']} | status {r['translate_status']} | {r['translate_notes']}")
        print(f"  label judul/abstrak: {r.get('bahasa_judul_asli', '')} / {r.get('bahasa_abstrak_asli', '')}")
        print(f"  judul  : {r['judul'][:150]}")
        print(f"  abstrak: {len(r['abstract'])} karakter | awal: {r['abstract'][:250]}")

    sj = df[df["translate_status"] == "success_judul"]
    en = sj[sj["translate_notes"].str.contains("sudah EN")]
    curiga = en[en["judul"].str.count(KATA_ID) >= 2]
    print(f"\n=== Judul saja: {len(sj)} | dicap 'sudah EN': {len(en)} | curiga masih Indonesia: {len(curiga)} ===")
    for _, r in curiga.iterrows():
        print(f"  {r['paper_id']} | {r['judul'][:110]}")
    print("\n=== 6 judul yang diterjemahkan ===")
    for _, r in sj[~sj.index.isin(en.index)].iterrows():
        print(f"  {r['judul'][:70]}\n    -> {r['title_en'][:70]}")


if __name__ == "__main__":
    main()