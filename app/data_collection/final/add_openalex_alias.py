"""
tambah_openalex_alias.py   (taruh di folder YANG SAMA dengan fetch_openalex.py)

Menambahkan paper OpenAlex untuk dosen yang ALIAS-nya baru ditambahkan ke dosen_alias.csv
(mis. Yulia -> 'Yulia Kendengis', Amelia -> 'Amelia Sugondo'), TANPA mengganti seluruh data OpenAlex lama.

Kenapa tidak cukup menjalankan ulang fetch_openalex.py?
  Fetch ulang mengambil SEMUA paper terbaru (termasuk yang terbit setelah tanggal pengambilan data awal) dan
  metadata yang sudah berubah (sitasi, abstrak). Akibatnya korpus ikut bergeser di luar urusan alias, dan
  keputusan manual (atribusi, jurnal, dll.) harus dicek ulang. Skrip ini hanya:
    1. mengambil ulang data OpenAlex Petra (sama persis caranya dgn fetch_openalex.py, pakai fungsi yang sama),
    2. paper yang SUDAH ada di file lama  -> HANYA kolom dosen (dosen_cocok, penulis_cocok, cocok_via, prodi,
       n_prodi) diperbarui kalau ada dosen alias-baru yang ikut menulis; metadata lain tetap versi lama,
    3. paper BARU -> ditambahkan HANYA kalau melibatkan dosen alias-baru DAN terbit paling lambat BATAS_TANGGAL
       (bawaan: tanggal pengambilan data OpenAlex lama), supaya periode korpus tetap sama.
  Hasil: file baru data_publikasi_petra_<timestamp lama>_plusalias.csv. File lama TIDAK diubah.
  merge_three_sources.py otomatis memakai file ini (nama urut paling akhir).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_openalex as fo   # noqa: E402  (fungsi fetch & transform yang sama persis)

# Nama PERSIS seperti di Dosen.csv untuk dosen yang aliasnya BARU ditambahkan
ALIAS_BARU_DOSEN = ["Yulia", "Amelia"]          # tambahkan "Amelia" kalau Amelia Sugondo sudah dipastikan orang yang sama
BATAS_TANGGAL = None    # None = tanggal 'scraped_at' terbaru di file lama; atau isi mis. "2026-06-30"

KOLOM_DOSEN = ["dosen_cocok", "penulis_cocok", "cocok_via", "prodi", "n_prodi"]


def pisah(s) -> set:
    return {x.strip() for x in str(s or "").split(";") if x.strip() and x.strip().lower() != "nan"}


def file_lama() -> Path:
    hits = sorted(p for p in fo.OUTPUT_DIR.rglob("data_publikasi_petra_20*.csv")
                  if "enriched" not in p.name and "plusalias" not in p.name)
    if not hits:
        raise SystemExit(f"Tidak ada data_publikasi_petra_20*.csv di {fo.OUTPUT_DIR}")
    return hits[-1]


def main():
    f_lama = file_lama()
    lama = pd.read_csv(f_lama, dtype=str, keep_default_na=False)
    batas = BATAS_TANGGAL or (lama["scraped_at"].str[:10].max() if "scraped_at" in lama.columns else "")
    print(f"File OpenAlex lama: {f_lama.name} ({len(lama)} paper) | batas tanggal terbit paper baru: {batas or '-'}")

    al = pd.read_csv(fo.ALIAS_CSV, dtype=str) if fo.ALIAS_CSV.exists() else pd.DataFrame(columns=["Nama"])
    belum = [d for d in ALIAS_BARU_DOSEN if d not in set(al["Nama"].astype(str).str.strip())]
    if belum:
        raise SystemExit(f"Alias untuk {belum} belum ada di {fo.ALIAS_CSV.name} -> tambahkan dulu.")

    matcher = fo.DosenMatcher(fo.DOSEN_CSV, fo.ALIAS_CSV)
    inst = fo.get_openalex_id_from_ror("045e97x26") or "I114202661"
    raw = fo.fetch_all_publications(inst, year_from=2020)
    baru, _, _ = fo.transform_to_dataframe(raw, matcher)
    baru = baru.astype(str).replace({"None": "", "nan": ""})

    target = set(ALIAS_BARU_DOSEN)
    kena = baru[baru["dosen_cocok"].map(lambda s: bool(pisah(s) & target))]
    print(f"Paper OpenAlex yang melibatkan {sorted(target)} (aturan + alias baru): {len(kena)}")

    out = lama.copy()
    pos = {p: i for i, p in enumerate(out["paper_id"])}
    n_update, tambah, lewat_batas = 0, [], []
    for _, r in kena.iterrows():
        if r["paper_id"] in pos:
            i = pos[r["paper_id"]]
            if pisah(r["dosen_cocok"]) - pisah(out.at[i, "dosen_cocok"]):
                for k in KOLOM_DOSEN:
                    if k in out.columns:
                        out.at[i, k] = r[k]
                n_update += 1
        elif batas and str(r.get("tgl_publikasi", ""))[:10] > batas:
            lewat_batas.append(r)
        else:
            tambah.append(r)

    if tambah:
        out = pd.concat([out, pd.DataFrame(tambah)[[c for c in out.columns if c in baru.columns]]],
                        ignore_index=True)
    print(f"  paper lama yang dosennya ditambah  : {n_update}")
    print(f"  paper baru ditambahkan             : {len(tambah)}")
    print(f"  paper baru DILEWATI (terbit > batas): {len(lewat_batas)}")
    for r in tambah[:30]:
        print(f"    + {r['tahun']} | {r['dosen_cocok'][:30]:30s} | {str(r['judul'])[:80]}")

    if not n_update and not tambah:
        print("\nTidak ada perubahan -> file baru tidak dibuat.")
        return
    f_baru = f_lama.with_name(f_lama.stem + "_plus_alias.csv")
    out.to_csv(f_baru, index=False, encoding="utf-8")
    print(f"\nDisimpan: {f_baru}\n(merge_three_sources.py akan otomatis memakai file ini)")


if __name__ == "__main__":
    main()