"""
app/preprocessing/cleaning_data/tandai_jurnal.py

Tandai paper berdasarkan daftar jurnal data/publikasi/jurnal_internal_petra.csv versi baru
(kolom: nama_jurnal, p_issn, e_issn, ..., jurnal_mahasiswa (y/n), Petra (y/n)).

HANYA MENAMBAH/MEMPERBARUI KOLOM PENANDA di corpus_siap_topik.csv -> teks tidak berubah, jadi
lang_detection / translate / clean_text / embedding TIDAK perlu diulang.

Kolom yang ditulis:
  jurnal_internal_petra (True/False) : terbit di jurnal milik Petra (HANYA baris daftar dgn Petra = y)
  jurnal_internal_via                : issn / nama / penerbit
  jurnal_mahasiswa (True/False)      : terbit di jurnal tugas akhir mahasiswa (daftar: jurnal_mahasiswa = y)
  jurnal_daftar_nama                 : nama jurnal di daftar yang cocok
  jurnal_internal_petra_lama         : nilai lama (dari tahap tier) -> utk melihat apa yang berubah

Urutan pipeline: clean_text.py -> mark_pubType.py -> tandai_jurnal.py -> embed_specter2.py -> topic_modeling.py
(clean_text menulis ulang corpus_siap_topik.csv -> kalau clean_text dijalankan lagi, 2 skrip penanda diulang juga)

Pencocokan paper -> jurnal di daftar (urut):
  1. ISSN paper (issn_l / issn_all) ada di p_issn/e_issn daftar
  2. nama jurnal paper SAMA PERSIS dgn nama di daftar (setelah dinormalisasi; dgn/tanpa isi kurung)
  3. (khusus internal) penerbit paper = Petra Christian University / Universitas Kristen Petra
"""

import re
import shutil
from pathlib import Path

import pandas as pd

DRY_RUN = False
KAMPUS_LAIN = r"\b(?:itenas|untar|tarumanagara|unisba|trisakti|stikes|ugm|gadjah mada|itb|unair|undip|unpad|ubaya|ukdw)\b"


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
DAFTAR = BASE_DIR / "data" / "publikasi" / "garuda" / "jurnal_internal_petra.csv"
OUT_CEK = BASE_DIR / "data" / "review" / "tandai_jurnal_cek.csv"


def is_true(v) -> bool:
    return str(v).strip().lower() in ("true", "y", "ya", "yes", "1")


def norm_nama(s: str, buang_kurung: bool = True) -> str:
    s = str(s).lower()
    if buang_kurung:
        s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def issn_list(*nilai) -> list:
    out = []
    for v in nilai:
        for t in re.findall(r"\d{4}-?\d{3}[\dxX]", str(v or "")):
            t = t.replace("-", "").upper()
            if t not in out:
                out.append(t)
    return out


def muat_daftar():
    jp = pd.read_csv(DAFTAR, dtype=str, keep_default_na=False)
    jp.columns = [c.strip() for c in jp.columns]
    kol_petra = next((c for c in jp.columns if c.lower() == "petra"), None)
    kol_mhs = next((c for c in jp.columns if c.lower() == "jurnal_mahasiswa"), None)
    if not kol_petra or not kol_mhs:
        raise SystemExit("Daftar jurnal harus punya kolom 'Petra' dan 'jurnal_mahasiswa' (isi y/n).")
    jp["nama_jurnal"] = jp["nama_jurnal"].str.strip()
    valid = jp["nama_jurnal"].ne("") & jp[kol_petra].str.strip().str.lower().isin(["y", "n"])
    dibuang = jp[~valid & jp["nama_jurnal"].ne("")]
    if len(dibuang):
        print(f"[i] {len(dibuang)} baris daftar dilewati (kolom Petra bukan y/n), mis.: "
              + "; ".join(dibuang["nama_jurnal"].str[:50].head(3)))
    jp = jp[valid].copy()
    jp["is_petra"] = jp[kol_petra].map(is_true)
    jp["is_mhs"] = jp[kol_mhs].map(is_true)
    kosong_mhs = jp[jp["is_petra"] & ~jp[kol_mhs].str.strip().str.lower().isin(["y", "n"])]
    if len(kosong_mhs):
        print(f"[!] {len(kosong_mhs)} jurnal Petra tanpa isian jurnal_mahasiswa -> dianggap BUKAN mahasiswa: "
              + "; ".join(kosong_mhs["nama_jurnal"].str[:40]))
    curiga = jp[jp["is_petra"] & jp["nama_jurnal"].str.lower().str.contains(KAMPUS_LAIN, regex=True)]
    if len(curiga):
        print("[!] Ditandai Petra = y, tapi namanya menyebut kampus lain (cek lagi):")
        for _, r in curiga.iterrows():
            print(f"      {r['nama_jurnal']}  |  {r.get('link', '')[:70]}")

    by_issn, by_nama = {}, {}
    for _, r in jp.iterrows():
        info = {"nama": r["nama_jurnal"], "petra": r["is_petra"], "mhs": r["is_mhs"]}
        for i in issn_list(r.get("p_issn", ""), r.get("e_issn", "")):
            if i in by_issn and by_issn[i]["nama"] != info["nama"]:
                # ISSN yang sama dipakai 2 baris (mis. 'Nirmana' & 'Jurnal DKV Nirmana') -> gabung status
                by_issn[i] = {"nama": by_issn[i]["nama"], "petra": by_issn[i]["petra"] or info["petra"],
                              "mhs": by_issn[i]["mhs"] or info["mhs"]}
            else:
                by_issn[i] = info
        for v in {norm_nama(r["nama_jurnal"], True), norm_nama(r["nama_jurnal"], False)}:
            if len(v) >= 4:
                by_nama[v] = info
    print(f"Daftar: {len(jp)} jurnal | Petra {int(jp['is_petra'].sum())} | bukan Petra {int((~jp['is_petra']).sum())} "
          f"| jurnal mahasiswa {int((jp['is_petra'] & jp['is_mhs']).sum())} | ISSN terbaca {len(by_issn)}")
    return by_issn, by_nama


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    by_issn, by_nama = muat_daftar()

    if "jurnal_internal_petra_lama" not in df.columns:
        df["jurnal_internal_petra_lama"] = df.get("jurnal_internal_petra", pd.Series("", index=df.index))

    internal, via, mhs, nama_daftar, bukan_petra = [], [], [], [], []
    for _, r in df.iterrows():
        hit, cara = None, ""
        for i in issn_list(r.get("issn_l", ""), r.get("issn_all", "")):
            if i in by_issn:
                hit, cara = by_issn[i], "issn"
                break
        if not hit:
            for v in (norm_nama(r.get("jurnal", ""), True), norm_nama(r.get("jurnal", ""), False)):
                if v in by_nama:
                    hit, cara = by_nama[v], "nama"
                    break
        penerbit_petra = bool(re.search(r"petra christian university|universitas kristen petra",
                                        str(r.get("penerbit", "")), re.I))
        if hit and hit["petra"]:
            internal.append(True), via.append(cara), mhs.append(hit["mhs"]), nama_daftar.append(hit["nama"])
            bukan_petra.append(False)
        elif hit and not hit["petra"]:
            internal.append(False), via.append(""), mhs.append(False), nama_daftar.append(hit["nama"])
            bukan_petra.append(True)
        elif penerbit_petra:
            internal.append(True), via.append("penerbit"), mhs.append(False), nama_daftar.append("")
            bukan_petra.append(False)
        else:
            internal.append(False), via.append(""), mhs.append(False), nama_daftar.append("")
            bukan_petra.append(False)
    df["jurnal_internal_petra"] = internal
    df["jurnal_internal_via"] = via
    df["jurnal_mahasiswa"] = mhs
    df["jurnal_daftar_nama"] = nama_daftar
    df["_di_jurnal_bukan_petra"] = bukan_petra

    lama = df["jurnal_internal_petra_lama"].map(is_true)
    baru = df["jurnal_internal_petra"].astype(bool)
    m = df["jurnal_mahasiswa"].astype(bool)
    a4 = df["sinta_tier_historis"].str.upper().str.contains(r"S[1-6]\b", regex=True)
    print("\n" + "=" * 80)
    print(f"Paper di jurnal internal Petra : {int(baru.sum())} (sebelumnya {int(lama.sum())}) | "
          f"via: " + ", ".join(f"{k} {v}" for k, v in df.loc[baru, 'jurnal_internal_via'].value_counts().items()))
    print(f"  berubah internal -> BUKAN    : {int((lama & ~baru).sum())}")
    print(f"  berubah BUKAN -> internal    : {int((~lama & baru).sum())}")
    print(f"Paper di jurnal MAHASISWA      : {int(m.sum())}")
    print(f"Paper di jurnal yg ditandai BUKAN Petra di daftar: {int(df['_di_jurnal_bukan_petra'].sum())}")

    print("\nJurnal mahasiswa (jumlah paper | yang SINTA S1-S6):")
    for j, g in df[m].groupby("jurnal_daftar_nama"):
        print(f"  {len(g):4d} | SINTA {int(a4[g.index].sum()):3d} | {j}")
    if "prodi" in df.columns:
        ex = df.assign(_p=df["prodi"].str.split(";")).explode("_p")
        ex["_p"] = ex["_p"].str.strip().str.replace(r"^Program (Studi )?", "", regex=True)
        t = ex.groupby("_p").agg(n=("paper_id", "size"), mahasiswa=("jurnal_mahasiswa", "sum"))
        t["pct_mahasiswa"] = (100 * t["mahasiswa"] / t["n"]).round(0)
        print("\nProdi dgn porsi paper jurnal mahasiswa tertinggi:")
        print(t[t["mahasiswa"] > 0].sort_values("pct_mahasiswa", ascending=False).head(12).to_string())
    layak = df["layak_topik_final"].map(is_true)
    print(f"\nPembentuk topik sekarang: {int(layak.sum())} | di antaranya jurnal mahasiswa: {int((layak & m).sum())}")
    print(f"A4 (SINTA) total {int(a4.sum())} | dari jurnal mahasiswa {int((a4 & m).sum())} | "
          f"dari jurnal internal non-mahasiswa {int((a4 & baru & ~m).sum())}")

    berubah = df[(lama != baru) | m | df["_di_jurnal_bukan_petra"]]
    OUT_CEK.parent.mkdir(parents=True, exist_ok=True)
    berubah[[c for c in ["paper_id", "judul", "jurnal", "jurnal_daftar_nama", "jurnal_internal_petra_lama",
                         "jurnal_internal_petra", "jurnal_internal_via", "jurnal_mahasiswa", "_di_jurnal_bukan_petra",
                         "sinta_tier_historis", "prodi"] if c in df.columns]].to_csv(OUT_CEK, index=False,
                                                                                   encoding="utf-8-sig")
    print(f"\nRincian perubahan: {OUT_CEK}")
    if DRY_RUN:
        print("(DRY_RUN=True: corpus belum diubah)")
        return
    shutil.copy2(CORPUS, CORPUS.with_suffix(".BAK_jurnal.csv"))
    df.drop(columns=["_di_jurnal_bukan_petra"]).to_csv(CORPUS, index=False, encoding="utf-8")
    print(f"DITULIS ke {CORPUS} (backup .BAK_jurnal.csv)")


if __name__ == "__main__":
    main()