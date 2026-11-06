"""
app/preprocessing/cleaning_data/mark_pkm.py   (sefolder dengan mark_attribute.py)

Menerapkan hasil cek artikel Pengabdian kepada Masyarakat (PkM) ke corpus_siap_topik.csv.
Prinsip: TANDAI, jangan hapus baris.

Definisi: artikel PkM = artikel yang MELAPORKAN PELAKSANAAN kegiatan pengabdian (pelatihan, pendampingan, edukasi,
sosialisasi, penerapan teknologi bagi mitra). Artikel yang menyajikan pertanyaan & temuan penelitian tetap riset,
walaupun terbit di jurnal pengabdian atau datanya berasal dari kegiatan pengabdian.

Input:
  data/review/pkm_final.csv  = SALINAN cek_pkm.csv yang kolom keputusan_manual-nya sudah kamu isi.
                                   (Dipisah dari cek_pkm.csv karena check_pkm.py menimpa cek_pkm.csv setiap dijalankan.)
Aturan (per paper):
  keputusan_manual = pkm            -> PkM
  keputusan_manual = riset          -> bukan PkM
  keputusan_manual = ragu           -> sesuai RAGU_DIANGGAP (bawaan: riset, pilihan konservatif)
  keputusan_manual kosong           -> ikut status otomatis: kuat = PkM, mungkin = bukan PkM
  paper tidak ada di pkm_final  -> bukan PkM (status otomatis 'tidak' atau paper yang dikecualikan)

Kolom yang ditulis ke corpus_siap_topik.csv:
  pkm_status_otomatis : kuat / mungkin / tidak  (dari check_pkm.py)
  pkm_keputusan       : isi keputusan_manual apa adanya
  pkm                 : True / False  (hasil akhir)
  pkm_catatan         : alasan singkat
Dipakai oleh topic_modeling.py (PKM_TIDAK_MEMBENTUK_TOPIK) dan profil_klaster.py (K1 dengan/tanpa PkM).

Aman dijalankan ulang (kolom pkm_* ditimpa, kolom lain tidak disentuh).
Urutan pipeline: SETELAH mark_attribute.py (clean_text.py menulis ulang corpus_siap_topik.csv, semua penanda hilang).
"""

import shutil
from pathlib import Path

import pandas as pd

DRY_RUN = False                 # True = hanya laporan; False = tulis ke corpus_siap_topik.csv
RAGU_DIANGGAP = "riset"        # "riset" (konservatif: tetap membentuk topik) atau "pkm"


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
KEPUTUSAN = BASE_DIR / "data" / "review" / "pkm_final.csv"
CEK = BASE_DIR / "data" / "review" / "cek_pkm.csv"


def main():
    if not KEPUTUSAN.exists():
        saran = (f"\n  Salin dulu cek_pkm.csv yang sudah kamu isi:\n  Copy-Item \"{CEK}\" \"{KEPUTUSAN}\""
                 if CEK.exists() else "")
        raise SystemExit(f"{KEPUTUSAN} tidak ada.{saran}")
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    kep = pd.read_csv(KEPUTUSAN, dtype=str, keep_default_na=False, sep=None, engine="python", encoding="utf-8-sig")
    kep.columns = [c.strip() for c in kep.columns]
    for kol in ("paper_id", "pkm_status", "keputusan_manual"):
        if kol not in kep.columns:
            raise SystemExit(f"Kolom '{kol}' tidak ada di {KEPUTUSAN.name} (kolom: {list(kep.columns)})")
    kep["keputusan_manual"] = kep["keputusan_manual"].str.strip().str.lower()
    kep["pkm_status"] = kep["pkm_status"].str.strip().str.lower()

    valid = {"", "pkm", "riset", "ragu"}
    salah = kep[~kep["keputusan_manual"].isin(valid)]
    if len(salah):
        print(salah[["paper_id", "keputusan_manual", "title_en"]].to_string(index=False))
        raise SystemExit(f"{len(salah)} baris keputusan_manual tidak valid (harus kosong / pkm / riset / ragu).")
    dobel = kep["paper_id"][kep["paper_id"].duplicated()]
    if len(dobel):
        raise SystemExit(f"paper_id ganda di {KEPUTUSAN.name}: {dobel.tolist()[:10]}")
    hilang = sorted(set(kep["paper_id"]) - set(df["paper_id"]))
    if hilang:
        print(f"[!] {len(hilang)} paper_id di {KEPUTUSAN.name} tidak ada di korpus (diabaikan): {hilang[:10]}")

    def akhir(status, k):
        if k == "pkm":
            return True, "manual: pkm"
        if k == "riset":
            return False, "manual: riset"
        if k == "ragu":
            return RAGU_DIANGGAP == "pkm", f"manual: ragu -> {RAGU_DIANGGAP}"
        if status == "kuat":
            return True, "otomatis: kuat"
        return False, f"otomatis: {status or 'tidak'}"

    peta = {r.paper_id: (r.pkm_status, r.keputusan_manual) for r in kep.itertuples()}
    status = df["paper_id"].map(lambda p: peta.get(p, ("tidak", ""))[0])
    keput = df["paper_id"].map(lambda p: peta.get(p, ("tidak", ""))[1])
    hasil = [akhir(s, k) for s, k in zip(status, keput)]
    df["pkm_status_otomatis"] = status
    df["pkm_keputusan"] = keput
    df["pkm"] = [h[0] for h in hasil]
    df["pkm_catatan"] = [h[1] for h in hasil]

    # ── laporan ──
    pkm = df["pkm"]
    print(f"Korpus: {len(df)} paper | ditandai PkM: {int(pkm.sum())}")
    print("\nAsal keputusan (paper yang ada di pkm_final.csv):")
    print(df.loc[df["paper_id"].isin(peta), "pkm_catatan"].value_counts().to_string())
    ber = (df["pkm_status_otomatis"] == "kuat") & ~pkm
    naik = (df["pkm_status_otomatis"] == "mungkin") & pkm
    print(f"\nKoreksi manual: kuat -> bukan PkM: {int(ber.sum())} | mungkin -> PkM: {int(naik.sum())}")
    for kol in ("tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan"):
        if kol in df.columns:
            tumpang = int((pkm & df[kol].str.lower().eq("true")).sum())
            if tumpang:
                print(f"[i] {tumpang} paper PkM juga sudah dikecualikan lewat {kol}")
    if "layak_topik_final" in df.columns:
        print(f"PkM dengan abstrak layak (akan ditempel lewat abstrak): "
              f"{int((pkm & df['layak_topik_final'].str.lower().eq('true')).sum())} | "
              f"tanpa abstrak layak (ditempel lewat judul): {int((pkm & ~df['layak_topik_final'].str.lower().eq('true')).sum())}")
    if "prodi" in df.columns:
        pr = df.loc[pkm, "prodi"].str.replace("|", ";", regex=False).str.split(";").explode().str.strip()
        print("\nProdi dengan PkM terbanyak:")
        print(pr[pr != ""].value_counts().head(10).to_string())

    if DRY_RUN:
        print("\nDRY_RUN=True -> belum ada yang ditulis. Set DRY_RUN = False untuk menyimpan.")
        return
    bak = CORPUS.with_suffix(".BAK_pkm.csv")
    shutil.copy2(CORPUS, bak)
    df["pkm"] = df["pkm"].map({True: "True", False: "False"})
    df.to_csv(CORPUS, index=False, encoding="utf-8-sig")
    print(f"\nDisimpan: {CORPUS}\nBackup  : {bak}")


if __name__ == "__main__":
    main()