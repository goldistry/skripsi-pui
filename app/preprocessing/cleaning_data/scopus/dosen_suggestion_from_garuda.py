"""
app/preprocessing/cleaning_data/scopus/saran_dosen_dari_garuda.py

Bantu isi template data/review/scopus_manual_dosen.csv secara otomatis:
untuk baris yang dosen_cocok-nya MASIH KOSONG, cari paper yang sama (paper_id Scopus)
di file merge Scopus+Garuda lama. Kalau di sana ada kolom nama_dosen_petra
(dosen yang profil Garuda-nya memuat paper itu), nama itu dipakai sebagai SARAN.

- Baris yang sudah kamu isi TIDAK diubah.
- Saran ditandai di kolom 'catatan', supaya kamu bisa cek sebelum menjalankan
  fill_manual_dosen_scopus.py.
- Template lama dibackup dulu.
"""

from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
TEMPLATE_CSV = BASE_DIR / "data" / "review" / "scopus_manual_dosen.csv"
MERGED_CSV = BASE_DIR / "data" / "publikasi" / "draft" / "data_publikasi_merged.csv"


def blank(v) -> bool:
    return str(v).strip() in ("", "nan", "None")


def main():
    t = pd.read_csv(TEMPLATE_CSV, dtype=str, keep_default_na=False)
    m = pd.read_csv(MERGED_CSV, dtype=str, keep_default_na=False)
    if "nama_dosen_petra" not in m.columns:
        raise SystemExit("Kolom nama_dosen_petra tidak ada di file merge.")

    saran = {pid.strip(): nd.strip() for pid, nd in zip(m["paper_id"], m["nama_dosen_petra"])
             if not blank(pid) and not blank(nd)}

    if "catatan" not in t.columns:
        t["catatan"] = ""
    diisi = []
    for i, r in t.iterrows():
        pid = str(r["paper_id"]).strip()
        if blank(r.get("dosen_cocok", "")) and pid in saran:
            t.at[i, "dosen_cocok"] = saran[pid]
            t.at[i, "catatan"] = (str(r.get("catatan", "")) + " | saran otomatis dari Garuda (nama_dosen_petra) - cek").strip(" |")
            diisi.append((pid, saran[pid], str(r.get("judul", ""))[:60]))

    kosong = int(t["dosen_cocok"].apply(blank).sum())
    print(f"\nSaran terisi: {len(diisi)} | masih kosong: {kosong}")
    for pid, nd, jd in diisi:
        print(f"  {pid}: {nd}  <- {jd}")

    if diisi:
        bak = TEMPLATE_CSV.with_name(TEMPLATE_CSV.stem + ".BAK.csv")
        pd.read_csv(TEMPLATE_CSV, dtype=str, keep_default_na=False).to_csv(bak, index=False, encoding="utf-8-sig")
        t.to_csv(TEMPLATE_CSV, index=False, encoding="utf-8-sig")
        print(f"\nTemplate diperbarui (backup: {bak.name}). Cek baris bertanda 'saran otomatis',")
        print("lalu jalankan fill_manual_dosen_scopus.py.")


if __name__ == "__main__":
    main()