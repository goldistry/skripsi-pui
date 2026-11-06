"""
app/preprocessing/merge/tandai_jurnal_internal.py

Tambah kolom `jurnal_internal_petra` (True/False) ke corpus_gabungan_tier.csv, memakai
daftar yang sama dengan filter Garuda: data/publikasi/jurnal_internal_petra.csv
(kolom nama_jurnal, p_issn, e_issn).

Tujuan: analisis sensitivitas Kriteria 1 (A4/A6 dengan vs tanpa jurnal institusi sendiri).
TIDAK membuang baris apa pun.

Jalankan SETELAH enrich_tier_corpus.py (kalau enrich dijalankan ulang, jalankan ini lagi).
Output: menimpa corpus_gabungan_tier.csv (backup .BAK_internal.csv)
        data/review/jurnal_internal_cek.csv

Penanda internal: ISSN ada di daftar, ATAU nama sama dgn daftar, ATAU penerbit = Petra Christian University
(yang terakhir untuk jurnal Petra yang belum masuk daftar; dicetak supaya daftarnya dilengkapi).
"""

import re
import shutil
from difflib import SequenceMatcher

import pandas as pd

from enrich_tier_corpus import BASE_DIR, issns_of, norm_nama_jurnal

TIER_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_gabungan_tier.csv"
JURNAL_PETRA_CSV = BASE_DIR / "data" / "publikasi" / "garuda" / "jurnal_internal_petra.csv"
OUT_CEK = BASE_DIR / "data" / "review" / "jurnal_internal_cek.csv"


def load_petra_journals():
    if not JURNAL_PETRA_CSV.exists():
        raise SystemExit(f"Tidak ada {JURNAL_PETRA_CSV}")
    jp = pd.read_csv(JURNAL_PETRA_CSV, dtype=str, keep_default_na=False)
    issn = {}
    for _, r in jp.iterrows():
        for col in ["p_issn", "e_issn"]:
            c = re.sub(r"[^0-9xX]", "", str(r.get(col, ""))).upper()
            if len(c) == 8:
                issn[c] = r.get("nama_jurnal", "")
    nama = {norm_nama_jurnal(n, False) for n in jp.get("nama_jurnal", []) if len(norm_nama_jurnal(n, False)) >= 6}
    nama |= {norm_nama_jurnal(n, True) for n in jp.get("nama_jurnal", []) if len(norm_nama_jurnal(n, True)) >= 6}
    return issn, nama, len(jp)


def main():
    df = pd.read_csv(TIER_CSV, dtype=str, keep_default_na=False)
    petra_issn, petra_nama, n_jp = load_petra_journals()
    print(f"Daftar jurnal Petra: {n_jp} jurnal | {len(petra_issn)} ISSN")

    via, nama_petra = [], []
    for _, r in df.iterrows():
        hit = [i for i in issns_of(r) if i in petra_issn]
        nm = {norm_nama_jurnal(r["jurnal"], False), norm_nama_jurnal(r["jurnal"], True)}
        if hit:
            via.append("issn")
            nama_petra.append(petra_issn[hit[0]])
        elif nm & petra_nama:
            via.append("nama")
            nama_petra.append("")
        elif re.search(r"petra christian university|universitas kristen petra", str(r.get("penerbit", "")), re.I):
            via.append("penerbit")          # jurnal Petra yang belum ada di daftar
            nama_petra.append("")
        else:
            via.append("")
            nama_petra.append("")
    df["jurnal_internal_via"] = via
    df["jurnal_internal_petra"] = [bool(v) for v in via]

    # Cocok via ISSN tapi nama jurnalnya jauh beda -> curiga ISSN tercampur, cek manual
    df["_mirip"] = [round(SequenceMatcher(None, norm_nama_jurnal(j), norm_nama_jurnal(n)).ratio(), 2) if n else None
                    for j, n in zip(df["jurnal"], nama_petra)]
    curiga = df[(df["jurnal_internal_via"] == "issn") & (df["_mirip"] < 0.5)]

    a4 = df["sinta_tier_historis"].str.upper().str.match(r"^S[1-6]$")
    a6 = df["scopus_tier_akhir"].isin(["Q1", "Q2"])
    it = df["jurnal_internal_petra"]
    print("\n" + "=" * 64)
    print("JURNAL INTERNAL PETRA")
    print("=" * 64)
    vc = df["jurnal_internal_via"].value_counts()
    print(f"Paper di jurnal internal : {int(it.sum())} dari {len(df)}  (via ISSN {vc.get('issn', 0)}, "
          f"via nama {vc.get('nama', 0)}, via penerbit {vc.get('penerbit', 0)})")
    lewat_pen = df[df["jurnal_internal_via"] == "penerbit"]
    if len(lewat_pen):
        print("\n[!] Jurnal berpenerbit Petra yang BELUM ada di jurnal_internal_petra.csv (tambahkan ke daftar):")
        for (jr, iss), g in lewat_pen.groupby(["jurnal", "issn_all"]):
            print(f"    [{len(g):3d}] {jr[:55]:55s} | ISSN {iss or '-'}")
        print()
    print(f"A4 (S1-S6) semua         : {int(a4.sum())}")
    print(f"A4 tanpa jurnal internal : {int((a4 & ~it).sum())}   (internal: {int((a4 & it).sum())})")
    print(f"A6 (Q1/Q2) semua         : {int(a6.sum())}")
    print(f"A6 tanpa jurnal internal : {int((a6 & ~it).sum())}")

    print("\nJurnal internal terbanyak (A4):")
    print(df[a4 & it]["jurnal"].value_counts().head(15).to_string())
    print("\nJurnal NON-internal terbanyak di A4 (cek: ada jurnal Petra yang belum masuk daftar?):")
    print(df[a4 & ~it]["jurnal"].value_counts().head(15).to_string())

    if "prodi" in df.columns:
        per = (df[a4].assign(prodi=df["prodi"].str.split(";")).explode("prodi")
                 .assign(prodi=lambda d: d["prodi"].str.strip()))
        tab = per.groupby("prodi")["jurnal_internal_petra"].agg(A4_total="size", A4_internal="sum")
        tab["pct_internal"] = (100 * tab["A4_internal"] / tab["A4_total"]).round(0)
        print("\nA4 per prodi (10 terbesar):")
        print(tab.sort_values("A4_total", ascending=False).head(10).to_string())

    if len(curiga):
        print(f"\n[!] {len(curiga)} paper cocok via ISSN tapi nama jurnal beda jauh (cek manual di file cek):")
        for _, r in curiga.drop_duplicates("jurnal").head(10).iterrows():
            print(f"    {r['jurnal'][:50]}")

    OUT_CEK.parent.mkdir(parents=True, exist_ok=True)
    df[it | df.index.isin(curiga.index)][
        [c for c in ["paper_id", "judul", "jurnal", "tahun", "issn_all", "jurnal_internal_via", "_mirip",
                     "sinta_tier_historis", "scopus_tier_akhir", "prodi"] if c in df.columns]
    ].to_csv(OUT_CEK, index=False, encoding="utf-8-sig")

    shutil.copy2(TIER_CSV, TIER_CSV.with_suffix(".BAK_internal.csv"))
    df.drop(columns=["_mirip"]).to_csv(TIER_CSV, index=False, encoding="utf-8")
    print(f"\nKolom ditambahkan ke: {TIER_CSV}\nDaftar cek: {OUT_CEK}")


if __name__ == "__main__":
    main()