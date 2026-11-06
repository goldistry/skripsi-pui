"""
app/preprocessing/cleaning_data/tandai_atribusi.py

Menerapkan hasil cek manual atribusi penulis (data/review/keputusan_atribusi.csv) ke corpus_siap_topik.csv.
Prinsip: TANDAI, jangan hapus baris.

Arti kolom 'keputusan' di keputusan_atribusi.csv (satu baris = satu pasangan paper + dosen yang dicek):
  sah             : tidak diubah
  salah_atribusi  : nama dosen itu DIHAPUS dari dosen_cocok paper tersebut (homonim / salah cocok).
                    prodi dihitung ulang dari Dosen.csv (cara yang sama dgn merge_three_sources.py).
                    Kalau setelah itu tidak ada dosen Petra tersisa -> atribusi_dikecualikan = True.
  duplikat        : paper itu entri ganda dari paper lain di korpus -> atribusi_dikecualikan = True.
  ragu            : diperlakukan sesuai RAGU_DIANGGAP (bawaan: sah, pilihan konservatif) + diberi peringatan.

Kolom yang ditulis:
  dosen_cocok_asli, prodi_asli     : salinan nilai sebelum skrip ini pernah dijalankan (dibuat sekali)
  dosen_cocok, prodi, n_prodi      : nilai setelah koreksi
  atribusi_dikecualikan            : True kalau paper tidak dipakai lagi (tanpa dosen Petra / duplikat)
  atribusi_catatan                 : apa yang diubah

Aman dijalankan ulang: selalu dihitung dari kolom *_asli, jadi tidak menumpuk.
Urutan pipeline: SETELAH mark_journal.py (karena clean_text.py menulis ulang corpus_siap_topik.csv).
"""

import re
import shutil
from pathlib import Path

import pandas as pd

DRY_RUN = False                 # True = hanya laporan; False = tulis ke corpus_siap_topik.csv
RAGU_DIANGGAP = "sah"          # "sah" (konservatif) atau "salah_atribusi"


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
KEPUTUSAN = BASE_DIR / "data" / "review" / "keputusan_atribusi_2.csv"
DOSEN_CSV = BASE_DIR / "data" / "dosen" / "Dosen.csv"


def split_list(v) -> list:
    # sama dgn merge_three_sources.py
    return [x.strip() for x in str(v or "").split(";") if x.strip() and x.strip().lower() != "nan"]


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    kep = pd.read_csv(KEPUTUSAN, dtype=str, keep_default_na=False)
    kep["keputusan"] = kep["keputusan"].str.strip().str.lower()
    ref = pd.read_csv(DOSEN_CSV, dtype=str, keep_default_na=False)
    unit_of = {str(a).strip(): str(b).strip() for a, b in zip(ref["Nama"], ref["Unit"])}

    valid = {"sah", "salah_atribusi", "duplikat", "ragu"}
    aneh = kep[~kep["keputusan"].isin(valid)]
    if len(aneh):
        raise SystemExit(f"[!] {len(aneh)} baris keputusan kosong/tidak dikenal (harus {sorted(valid)}):\n"
                         f"{aneh[['dosen_dicek', 'paper_id', 'keputusan']].head(10).to_string(index=False)}")
    n_ragu = int((kep["keputusan"] == "ragu").sum())
    if n_ragu:
        print(f"[i] {n_ragu} baris 'ragu' diperlakukan sebagai '{RAGU_DIANGGAP}'. Sebaiknya dicek dulu.")
        kep.loc[kep["keputusan"] == "ragu", "keputusan"] = RAGU_DIANGGAP

    # salinan asli (sekali saja) -> skrip aman dijalankan ulang
    for kol in ("dosen_cocok", "prodi"):
        if f"{kol}_asli" not in df.columns:
            df[f"{kol}_asli"] = df[kol]
    df["dosen_cocok"] = df["dosen_cocok_asli"]
    df["prodi"] = df["prodi_asli"]
    if "n_prodi" in df.columns:
        df["n_prodi"] = df["prodi"].map(lambda s: str(len(split_list(s))))
    df["atribusi_dikecualikan"] = False
    df["atribusi_catatan"] = ""

    pos = {p: i for i, p in enumerate(df["paper_id"])}
    tidak_ada = sorted(set(kep["paper_id"]) - set(pos))
    if tidak_ada:
        print(f"[!] {len(tidak_ada)} paper_id di keputusan tidak ada di korpus (diabaikan): {tidak_ada[:5]}")

    hapus = kep[kep["keputusan"] == "salah_atribusi"]
    dup = kep[kep["keputusan"] == "duplikat"]
    berubah, tak_cocok = set(), []
    for pid, g in hapus.groupby("paper_id"):
        if pid not in pos:
            continue
        i = pos[pid]
        dosen = split_list(df.at[i, "dosen_cocok"])
        buang = {x.strip().lower() for x in g["dosen_dicek"]}
        sisa = [x for x in dosen if x.lower() not in buang]
        if len(sisa) == len(dosen):
            tak_cocok.append((pid, list(g["dosen_dicek"])))
            continue
        prodi = sorted({unit_of[x] for x in sisa if x in unit_of})
        df.at[i, "dosen_cocok"] = "; ".join(sisa)
        df.at[i, "prodi"] = "; ".join(prodi)
        if "n_prodi" in df.columns:
            df.at[i, "n_prodi"] = str(len(prodi))
        df.at[i, "atribusi_catatan"] = "dosen dihapus: " + ", ".join(g["dosen_dicek"])
        if not sisa:
            df.at[i, "atribusi_dikecualikan"] = True
            df.at[i, "atribusi_catatan"] += " -> tanpa dosen Petra"
        berubah.add(pid)
    for pid in dup["paper_id"]:
        if pid in pos:
            i = pos[pid]
            df.at[i, "atribusi_dikecualikan"] = True
            df.at[i, "atribusi_catatan"] = (df.at[i, "atribusi_catatan"] + "; " if df.at[i, "atribusi_catatan"] else "") \
                + "duplikat"
    if tak_cocok:
        print(f"[!] {len(tak_cocok)} pasangan: nama dosen tidak ada di dosen_cocok paper itu (cek ejaan): {tak_cocok[:5]}")

    # ── laporan ──
    ex = df["atribusi_dikecualikan"]
    print(f"Korpus: {len(df)} paper")
    print(f"Paper yang dosennya dikoreksi : {len(berubah)}")
    print(f"  -> tanpa dosen Petra tersisa : {int((ex & df['atribusi_catatan'].str.contains('tanpa dosen')).sum())}")
    print(f"  -> masih ada dosen Petra lain: {len(berubah) - int((ex & df['atribusi_catatan'].str.contains('tanpa dosen')).sum())}")
    print(f"Paper duplikat                : {int(df['atribusi_catatan'].str.contains('duplikat').sum())}")
    print(f"Total atribusi_dikecualikan   : {int(ex.sum())}")
    for kol in ("tipe_dikecualikan", "jurnal_mahasiswa"):
        if kol in df.columns:
            tumpang = int((ex & df[kol].str.lower().eq("true")).sum())
            if tumpang:
                print(f"  (di antaranya {tumpang} sudah dikecualikan lewat {kol})")
    print("\nPer dosen (pasangan salah_atribusi):")
    print(hapus["dosen_dicek"].value_counts().to_string())
    print("\nContoh perubahan:")
    for _, r in df[df["atribusi_catatan"] != ""].head(8).iterrows():
        print(f"  {r['paper_id']:18s} {r['atribusi_catatan'][:60]:60s} | {r['title_en'][:60]}")

    if DRY_RUN:
        print("\nDRY_RUN=True -> belum ada yang ditulis. Set DRY_RUN = False untuk menyimpan.")
        return
    bak = CORPUS.with_suffix(".BAK_atribusi.csv")
    shutil.copy2(CORPUS, bak)
    df["atribusi_dikecualikan"] = df["atribusi_dikecualikan"].map({True: "True", False: "False"})
    df.to_csv(CORPUS, index=False, encoding="utf-8-sig")
    print(f"\nDisimpan: {CORPUS}\nBackup  : {bak}")


if __name__ == "__main__":
    main()