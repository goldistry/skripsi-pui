"""
app/preprocessing/cleaning_data/tandai_tipe_publikasi.py

Normalisasi tipe publikasi + TANDAI (tidak menghapus) tipe yang bukan karya penelitian.
Dijalankan SETELAH clean_text.py (clean_text menulis ulang corpus_siap_topik.csv -> tanda hilang ->
topic_modeling.py akan menolak jalan sampai skrip ini dijalankan lagi).

Input/Output: data/publikasi/final/corpus_siap_topik.csv (ditimpa kalau DRY_RUN=False; backup .BAK_tipe.csv)
Kolom baru:
  tipe_norm                        : article / review / conference-paper / book-chapter / ... ('Journal' Garuda -> article)
  tipe_dikecualikan (True/False)   : bukan karya penelitian -> tidak membentuk topik, tidak ditempel ke topik,
                                     tidak dihitung di skor
  tipe_alasan                      : alasan pengecualian
  layak_topik_final_sebelum_tipe   : nilai layak_topik_final sebelum skrip ini (jalan ulang tetap konsisten)
  layak_topik_final                : diperbarui = sebelum_tipe AND NOT tipe_dikecualikan
"""

import difflib
import re
import shutil
from pathlib import Path

import pandas as pd

DRY_RUN = False

PETA_TIPE = {"journal": "article"}          # Garuda melabeli semua artikel jurnal sebagai 'Journal'
KECUALIKAN = {
    "erratum": "ralat/corrigendum, bukan penelitian baru",
    "peer-review": "laporan review atas paper orang lain ('Review of: ...')",
    # "paratext": "bagian non-artikel (editorial/preface/daftar isi) -> cek judulnya",
    "dataset": "dataset, bukan publikasi",
    "other": "tipe tidak jelas",
}
BATAS_KEMBAR_PREPRINT = 0.90   # preprint yang judulnya >= 90% mirip paper lain -> dianggap versi terbitnya ada
TIPE_TAMPIL = ["paratext", "other", "dataset", "data-paper", "conference-abstract", "review", "preprint"]


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
KOL_TIER = ["sinta_tier_historis", "scopus_tier_akhir"]


def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


def norm_tipe(t: str) -> str:
    t = re.sub(r"[\s_]+", "-", str(t).strip().lower()) or "(kosong)"
    return PETA_TIPE.get(t, t)


def norm_judul(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", str(t).lower())).strip()


def punya_tier(r) -> str:
    v = [f"{c}={r[c]}" for c in KOL_TIER if c in r and str(r[c]).strip()
         and str(r[c]).strip().lower() not in ("unranked", "tidak ditemukan", "nan", "none")]
    return ", ".join(v)


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    if "layak_topik_final_sebelum_tipe" not in df.columns:
        df["layak_topik_final_sebelum_tipe"] = df["layak_topik_final"]
    dasar = df["layak_topik_final_sebelum_tipe"].map(is_true)

    df["tipe_norm"] = df["tipe_publikasi"].map(norm_tipe)
    df["tipe_alasan"] = df["tipe_norm"].map(KECUALIKAN).fillna("")

    # preprint: ada versi terbitnya di korpus?
    judul_n = df["judul"].map(norm_judul)
    for i in df.index[df["tipe_norm"] == "preprint"]:
        terbaik, pid = 0.0, ""
        for k in df.index:
            if k == i or df.at[k, "tipe_norm"] == "preprint" or not judul_n[k]:
                continue
            r = difflib.SequenceMatcher(None, judul_n[i], judul_n[k]).ratio()
            if r > terbaik:
                terbaik, pid = r, df.at[k, "paper_id"]
        print(f"  preprint {df.at[i, 'paper_id']}: judul paling mirip {pid} ({terbaik:.2f})")
        if terbaik >= BATAS_KEMBAR_PREPRINT:
            df.at[i, "tipe_alasan"] = f"preprint; versi terbit ada di korpus ({pid}, kemiripan {terbaik:.2f})"

    kecuali = df["tipe_alasan"] != ""
    df["tipe_dikecualikan"] = kecuali.map({True: "True", False: "False"})
    baru = dasar & ~kecuali
    df["layak_topik_final"] = baru.map({True: "True", False: "False"})

    print(f"\n=== Tipe (dinormalisasi) ===")
    print(df["tipe_norm"].value_counts().to_string())

    print(f"\n=== Tipe yang perlu dilihat judulnya ===")
    for t in TIPE_TAMPIL:
        sub = df[df["tipe_norm"] == t]
        if sub.empty:
            continue
        print(f"\n[{t}] {len(sub)} paper")
        for _, r in sub.iterrows():
            tier = punya_tier(r)
            st = "DIKECUALIKAN" if r["tipe_alasan"] else "dipertahankan"
            print(f"  {st:13} {r['paper_id']} | layak {r['layak_topik_final_sebelum_tipe']} | {r['judul'][:85]}"
                  + (f"\n      TIER: {tier}" if tier else ""))

    ex = df[kecuali]
    print(f"\n=== Dikecualikan: {len(ex)} paper ===")
    print(ex["tipe_alasan"].str.split(";").str[0].value_counts().to_string())
    print(f"layak_topik_final: {int(dasar.sum())} -> {int(baru.sum())}")
    bertier = ex[ex.apply(punya_tier, axis=1) != ""]
    if len(bertier):
        print(f"[!] {len(bertier)} yang dikecualikan PUNYA tier (akan keluar dari hitungan Kriteria 1):")
        for _, r in bertier.iterrows():
            print(f"    {r['paper_id']} | {r['tipe_norm']} | {punya_tier(r)} | {r['judul'][:70]}")

    if DRY_RUN:
        print("\n(DRY_RUN=True: belum ada yang ditulis)")
        return
    shutil.copy2(CORPUS, CORPUS.with_suffix(".BAK_tipe.csv"))
    df.to_csv(CORPUS, index=False, encoding="utf-8")
    print(f"\nDITULIS ke {CORPUS} (backup .BAK_tipe.csv)")


if __name__ == "__main__":
    main()