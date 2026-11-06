"""
app/preprocessing/cleaning_data/tambah_scopus_alias.py

Baris Scopus yang dulu BUANG karena nama dosennya tidak dikenali (dosen nama 1 kata yang ternyata menulis dengan
nama lengkap, mis. 'Yulia Kendengis'), diubah jadi PETRA KALAU paper yang sama (DOI sama) sudah dikonfirmasi
lewat OpenAlex dengan alias baru (file data_publikasi_petra_*_plusalias.csv dari tambah_openalex_alias.py).

Kenapa tidak lewat dosen_matcher langsung: Scopus menulis nama penulis 'Kendengis Y.' (nama belakang + inisial),
sedangkan pencocokan butuh 2 kata nama yang sama. OpenAlex menulis nama lengkap, jadi OpenAlex dipakai sebagai bukti.

Yang diubah di scopus_final_status.csv (backup dibuat dulu): _status_final -> PETRA, dosen_cocok / penulis_cocok /
cocok_via / prodi / n_prodi disalin dari baris OpenAlex, _reclass_note diberi keterangan.
Setelah itu jalankan extract_scopus_petra.py.
"""

import re
import shutil
from pathlib import Path

import pandas as pd

DRY_RUN = False
ALIAS_BARU_DOSEN = ["Yulia", "Amelia"]
KOLOM_DOSEN = ["dosen_cocok", "penulis_cocok", "cocok_via", "prodi", "n_prodi"]


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
PUB = BASE_DIR / "data" / "publikasi"


def norm_doi(x) -> str:
    x = str(x or "").strip().lower()
    x = re.sub(r"^https?://(dx\.)?doi\.org/", "", x)
    return "" if x in ("", "nan", "none") else x


def pisah(s) -> set:
    return {x.strip() for x in str(s or "").split(";") if x.strip()}


def main():
    f_sc = next(iter(sorted(PUB.rglob("scopus_final_status.csv"))), None)
    f_oa = next(iter(sorted(PUB.rglob("data_publikasi_petra_*_plusalias.csv"))[-1:]), None)
    if not f_sc or not f_oa:
        raise SystemExit(f"File tidak ditemukan. scopus_final_status.csv: {f_sc} | *_plusalias.csv: {f_oa}")
    sc = pd.read_csv(f_sc, dtype=str, keep_default_na=False, encoding="utf-8")
    oa = pd.read_csv(f_oa, dtype=str, keep_default_na=False, encoding="utf-8")
    print(f"Scopus  : {f_sc}\nOpenAlex: {f_oa.name}")

    target = set(ALIAS_BARU_DOSEN)
    oa = oa[oa["dosen_cocok"].map(lambda s: bool(pisah(s) & target))]
    oa_doi = {norm_doi(d): r for d, (_, r) in zip(oa["doi"], oa.iterrows()) if norm_doi(d)}

    for c in KOLOM_DOSEN + ["_reclass_note"]:
        if c not in sc.columns:
            sc[c] = ""
    ubah = []
    for i, r in sc.iterrows():
        if r["_status_final"] == "PETRA":
            continue
        d = norm_doi(r.get("doi", ""))
        if d and d in oa_doi:
            o = oa_doi[d]
            for c in KOLOM_DOSEN:
                sc.at[i, c] = o[c]
            sc.at[i, "_status_final"] = "PETRA"
            sc.at[i, "_reclass_note"] = f"alias baru, dikonfirmasi via OpenAlex {o['paper_id']} (DOI sama)"
            ubah.append((r.get("paper_id", ""), o["dosen_cocok"], str(r.get("judul", ""))[:80]))

    print(f"\nBaris Scopus BUANG -> PETRA: {len(ubah)}")
    for pid, dos, jud in ubah:
        print(f"  {pid:14s} | {dos[:30]:30s} | {jud}")
    if not ubah:
        print("Tidak ada yang diubah.")
        return
    if DRY_RUN:
        print("\nDRY_RUN=True -> belum ditulis. Set DRY_RUN = False lalu jalankan lagi, kemudian extract_scopus_petra.py.")
        return
    bak = f_sc.with_name(f_sc.stem + ".BAK_alias.csv")
    shutil.copy2(f_sc, bak)
    sc.to_csv(f_sc, index=False, encoding="utf-8")
    print(f"\nDisimpan: {f_sc}\nBackup  : {bak}\nBerikutnya: jalankan extract_scopus_petra.py")


if __name__ == "__main__":
    main()