"""
app/analysis/rekap_data.py   (READ ONLY: tidak mengubah file data apa pun)

REKAP ALUR DATA: dari data mentah tiap sumber sampai korpus analisis, lengkap dengan alasan pembuangan
dan contoh judul. Untuk slide "Dari data mentah ke 2.247 paper" (presentasi LPPM) dan pertanyaan penguji
"awalnya berapa, difilter apa, kenapa jadi segitu".

Tahap yang direkap:
  1. OpenAlex : total ditarik -> dibuang per alasan (dropped_records) -> file bersih -> + alias
  2. Garuda   : total hasil scraping -> status awal -> verifikasi OpenAlex -> PETRA -> paper kembar
  3. Scopus   : total ditarik -> status filter -> status final (setelah review manual & alias)
  4. Merge    : jumlah baris 3 sumber -> paper unik + kombinasi sumber
  5. Korpus   : dikecualikan (tipe, jurnal mahasiswa, atribusi) -> korpus analisis -> riset / PkM -> pembentuk topik

Input (lokasi sesuai laptop, 16 Des 2026):
  data/logs/openalex/dropped_records_20260928_1014.csv
  data/publikasi/openalex/data_publikasi_petra_20260928_1014.csv (+ _plus_alias.csv)
  data/publikasi/garuda/MASTER_GARUDA_SINTA_FINAL_20260928_1346.csv
  data/publikasi/garuda/garuda_openalex_verified.csv, garuda_petra_only_2.csv
  data/publikasi/scopus/scopus_master_pcu_20260921_2052.csv
  data/publikasi/scopus/scopus_filtered_status.csv, scopus_final_status.csv, scopus_petra_only.csv
  data/publikasi/final/corpus_gabungan.csv, corpus_siap_topik.csv

Output: data/review/rekap_data/
  rekap_alur.csv            satu baris per langkah (tahap, langkah, jumlah, keterangan)
  dibuang_openalex.csv      paper OpenAlex yang dibuang + alasan
  dibuang_garuda.csv        paper Garuda yang dibuang + alasan
  dibuang_scopus.csv        paper Scopus yang dibuang + alasan
  dikecualikan_korpus.csv   paper yang dikecualikan setelah merge + alasan
  kombinasi_sumber.csv      jumlah paper per kombinasi sumber

Cara RUN: python app/analysis/rekap_data.py
"""

import re
from pathlib import Path

import pandas as pd

N_CONTOH = 3            # contoh judul per alasan yang dicetak di layar
N_SAMPEL_GARUDA = 50    # sampel cek manual kelompok Garuda "afiliasi Unknown"


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE = find_base_dir(Path(__file__).resolve())
PUB = BASE / "data" / "publikasi"
OUT = BASE / "data" / "review" / "rekap_data"

F = {
    "oa_drop": BASE / "data" / "logs" / "openalex" / "dropped_records_20260928_1014.csv",
    "oa_bersih": PUB / "openalex" / "data_publikasi_petra_20260928_1014.csv",
    "oa_alias": PUB / "openalex" / "data_publikasi_petra_20260928_1014_plus_alias.csv",
    "g_master": PUB / "garuda" / "MASTER_GARUDA_SINTA_FINAL_20260928_1346.csv",
    "g_verif": PUB / "garuda" / "garuda_openalex_verified.csv",
    "g_petra": PUB / "garuda" / "garuda_petra_only_2.csv",
    "s_master": PUB / "scopus" / "scopus_master_pcu_20260921_2052.csv",
    "s_filter": PUB / "scopus" / "scopus_filtered_status.csv",
    "s_final": PUB / "scopus" / "scopus_final_status.csv",
    "s_petra": PUB / "scopus" / "scopus_petra_only.csv",
    "gabungan": PUB / "final" / "corpus_gabungan.csv",
    "korpus": PUB / "final" / "corpus_siap_topik.csv",
}

ALASAN_OA = {
    "no_active_lecturer": "tidak ada penulis yang cocok dengan dosen aktif",
    "retracted": "paper ditarik (retracted)",
    "retracted_title_only": "paper ditarik (terdeteksi dari judul)",
    "satu_kata_bukan_petra": "nama dosen 1 kata cocok, tetapi penulisnya tidak berafiliasi Petra",
}
ALASAN_G = {
    "BUANG": "nama penulis tidak cocok dengan dosen aktif",
    "REVIEW_UNKNOWN": "nama cocok, afiliasi tidak diketahui, tidak terkonfirmasi Petra di OpenAlex",
    "REVIEW_LAIN": "nama cocok, afiliasi bukan Petra, tidak terkonfirmasi Petra di OpenAlex",
}

rekap = []


def catat(tahap, langkah, jumlah, ket=""):
    rekap.append({"tahap": tahap, "langkah": langkah, "jumlah": jumlah, "keterangan": ket})
    print(f"  {langkah:<58} {jumlah:>6}  {ket}")


def baca(kunci, wajib=True):
    p = F[kunci]
    if not p.exists():
        cadangan = sorted(BASE.joinpath("data").rglob(p.name))
        if cadangan:
            p = cadangan[-1]
            print(f"[i] {kunci}: dipakai {p.relative_to(BASE)}")
        elif wajib:
            raise SystemExit(f"File tidak ada: {F[kunci].relative_to(BASE)}")
        else:
            print(f"[!] {kunci}: {F[kunci].relative_to(BASE)} tidak ada, dilewati")
            return None
    return pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def benar(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().eq("true")


def kolom(df, *calon):
    for c in calon:
        if c in df.columns:
            return c
    return None


def contoh(df, kol_alasan):
    kj = kolom(df, "judul", "title", "title_en")
    if not kj or df.empty:
        return
    for alasan, g in df.groupby(kol_alasan, sort=False):
        print(f"      - {alasan} ({len(g)}):")
        for _, r in g.head(N_CONTOH).iterrows():
            th = next((r[c] for c in ("tahun", "publication_year", "year") if c in r and str(r[c]).strip()), "")
            print(f"          · {str(r[kj])[:95]} ({th})")


def simpan(df, nama, kol_pertama):
    if df is None or df.empty:
        return
    awal = [c for c in kol_pertama if c in df.columns]
    df[awal + [c for c in df.columns if c not in awal]].to_csv(OUT / nama, index=False, encoding="utf-8-sig")


def tahap_openalex():
    print("\n1. OPENALEX (API, filter institusi Petra, terbit > 2020)")
    drop = baca("oa_drop")
    bersih = baca("oa_bersih")
    alias = baca("oa_alias", wajib=False)
    catat("OpenAlex", "Total ditarik", len(drop) + len(bersih))
    drop["alasan_teks"] = drop["alasan"].map(ALASAN_OA).fillna(drop["alasan"])
    for a, n in drop["alasan_teks"].value_counts().items():
        catat("OpenAlex", f"  dibuang: {a}", -n)
    catat("OpenAlex", "Bersih (28 Sep 2026)", len(bersih))
    if alias is not None:
        catat("OpenAlex", "Setelah tambahan alias dosen (3 Okt 2026)", len(alias),
              f"+{len(alias) - len(bersih)} paper")
    contoh(drop, "alasan_teks")
    simpan(drop, "dibuang_openalex.csv", ["alasan_teks", "judul", "tahun", "penulis"])


def tahap_garuda():
    print("\n2. GARUDA (scraping profil Garuda tiap dosen, 20-28 Sep 2026)")
    master = baca("g_master", wajib=False)
    verif = baca("g_verif")
    petra = baca("g_petra")
    if master is not None:
        catat("Garuda", "Total hasil scraping (file master)", len(master))
    catat("Garuda", "Total yang diverifikasi", len(verif))
    if master is not None and len(master) != len(verif):
        kunci = lambda d: (d["judul"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
                           + "|" + d["tahun"].astype(str))
        lebih = verif[~kunci(verif).isin(set(kunci(master)))]
        print(f"      [i] master {len(master)} != verifikasi {len(verif)}; "
              f"{len(lebih)} baris verifikasi tidak ada di master:")
        for _, r in lebih.head(10).iterrows():
            print(f"          · {str(r['judul'])[:80]} ({r['tahun']}) | status {r['_status_final']}")
    for s, n in verif["_status"].value_counts().items():
        catat("Garuda", f"  status awal {s}", n)
    fin = verif["_status_final"].value_counts()
    catat("Garuda", "  dikonfirmasi Petra lewat OpenAlex (PETRA_OPENALEX)", int(fin.get("PETRA_OPENALEX", 0)))
    dibuang = verif[verif["_status_final"] == "BUANG"].copy()
    dibuang["alasan_teks"] = dibuang["_status"].map(ALASAN_G).fillna(dibuang["_status"])
    for a, n in dibuang["alasan_teks"].value_counts().items():
        catat("Garuda", f"  dibuang: {a}", -n)
    lolos = int(fin.get("PETRA", 0) + fin.get("PETRA_OPENALEX", 0))
    catat("Garuda", "Lolos (PETRA + PETRA_OPENALEX)", lolos)
    catat("Garuda", "Setelah paper kembar antar profil dibuang", len(petra), f"-{lolos - len(petra)}")
    contoh(dibuang, "alasan_teks")
    unk = dibuang[dibuang["_status"] == "REVIEW_UNKNOWN"]
    if len(unk):
        sampel = unk.sample(min(N_SAMPEL_GARUDA, len(unk)), random_state=42).copy()
        sampel.insert(0, "cek_manual", "")      # isi: ya = paper dosen Petra | bukan | ragu
        simpan(sampel, "sampel_cek_garuda_unknown.csv",
               ["cek_manual", "judul", "tahun", "penulis", "dosen_cocok", "jurnal", "afiliasi_garuda",
                "_openalex_note", "link_external"])
        print(f"      [i] sampel {len(sampel)} dari {len(unk)} paper 'afiliasi Unknown' disimpan untuk cek manual")
    simpan(dibuang, "dibuang_garuda.csv",
           ["alasan_teks", "_status", "_alasan", "_openalex_note", "judul", "tahun", "penulis", "afiliasi_garuda"])


def tahap_scopus():
    print("\n3. SCOPUS (Search API, affiliation ID Petra, 21 Sep 2026)")
    master = baca("s_master", wajib=False)
    filt = baca("s_filter", wajib=False)
    fin = baca("s_final")
    petra = baca("s_petra", wajib=False)
    if master is not None:
        catat("Scopus", "Total ditarik", len(master))
    if filt is not None:
        ks = kolom(filt, "_status_scopus", "_status")
        if ks:
            for s, n in filt[ks].value_counts().items():
                catat("Scopus", f"  status filter otomatis {s}", n)
    kf = kolom(fin, "_status_final", "_status_scopus", "_status")
    for s, n in fin[kf].value_counts().items():
        catat("Scopus", f"  status final {s}", n,
              "setelah review manual, aturan nama baru, dan alias")
    dibuang = fin[fin[kf].str.upper() != "PETRA"].copy()
    ka = kolom(dibuang, "_alasan_final", "_alasan", "_alasan_scopus", "alasan")
    dibuang["alasan_teks"] = dibuang[ka] if ka else "penulis tidak cocok dengan dosen aktif"
    def rapikan(a):
        a = str(a)
        if a.startswith("dosen aktif cocok"):
            return "nama 1 kata cocok, penulis tidak berafiliasi Petra (aturan nama baru)"
        if "author lengkap ada" in a:
            return "tidak ada penulis yang cocok dengan dosen aktif"
        if "kosong" in a or "NOAUTHOR" in a.upper():
            return "daftar penulis tidak tersedia; review manual: bukan dosen aktif"
        return re.sub(r"\s*\(.*?\)", "", a).strip()
    dibuang["alasan_asli"] = dibuang["alasan_teks"]
    dibuang["alasan_teks"] = dibuang["alasan_teks"].map(rapikan)
    for a, n in dibuang["alasan_teks"].value_counts().items():
        catat("Scopus", f"  dibuang: {a}", -n)
    if petra is not None:
        catat("Scopus", "Lolos (file scopus_petra_only)", len(petra))
    else:
        catat("Scopus", "Lolos (status final PETRA)", int((fin[kf].str.upper() == "PETRA").sum()))
    contoh(dibuang, "alasan_teks")
    simpan(dibuang, "dibuang_scopus.csv", ["alasan_teks", "alasan_asli", kf, "judul", "tahun", "penulis"])


def tahap_merge():
    print("\n4. PENGGABUNGAN DAN DEDUPLIKASI")
    gab = baca("gabungan")
    n_masuk = 0
    for kunci in ("oa_alias", "g_petra", "s_petra"):
        d = baca(kunci, wajib=False)
        n_masuk += 0 if d is None else len(d)
    catat("Merge", "Jumlah baris dari 3 sumber", n_masuk)
    catat("Merge", "Paper unik setelah deduplikasi", len(gab), f"-{n_masuk - len(gab)} baris ganda")
    ks = kolom(gab, "sumber")
    if ks:
        komb = (gab[ks].str.split("+").map(lambda x: "+".join(sorted(t.strip() for t in x)))
                .value_counts().rename_axis("kombinasi").reset_index(name="jumlah"))
        komb.to_csv(OUT / "kombinasi_sumber.csv", index=False, encoding="utf-8-sig")
        lebih = int(komb.loc[komb["kombinasi"].str.contains(r"\+"), "jumlah"].sum())
        n_sumber = komb["kombinasi"].str.count(r"\+") + 1
        ganda_lintas = int(((n_sumber - 1) * komb["jumlah"]).sum())
        catat("Merge", "  digabung karena paper sama di sumber berbeda", ganda_lintas)
        catat("Merge", "  digabung karena ganda di dalam satu sumber", n_masuk - len(gab) - ganda_lintas,
              "perkiraan = selisih total - lintas sumber")
        catat("Merge", "  ditemukan di lebih dari satu sumber", lebih, f"{lebih / len(gab):.1%} dari {len(gab)}")
        for _, r in komb.iterrows():
            print(f"      {r['kombinasi']:<28} {r['jumlah']:>5}")


def tahap_korpus():
    print("\n5. PENGECUALIAN DAN KORPUS ANALISIS")
    k = baca("korpus")
    catat("Korpus", "Paper unik", len(k))
    aturan = [("tipe_dikecualikan", "bukan karya riset (peer review, erratum, dataset, dll.)"),
              ("jurnal_mahasiswa", "terbit di jurnal tugas akhir mahasiswa"),
              ("atribusi_dikecualikan", "salah atribusi / entri ganda")]
    sisa = pd.Series(True, index=k.index)
    k["alasan_teks"] = ""
    for kol, teks in aturan:
        if kol not in k.columns:
            print(f"[!] kolom {kol} tidak ada di korpus")
            continue
        m = benar(k[kol])
        baru = m & sisa
        k.loc[baru, "alasan_teks"] = teks
        catat("Korpus", f"  dikecualikan: {teks}", -int(baru.sum()),
              f"(total bertanda {int(m.sum())})" if int(m.sum()) != int(baru.sum()) else "")
        sisa &= ~m
    catat("Korpus", "Korpus analisis", int(sisa.sum()))
    if "pkm" in k.columns:
        pkm = benar(k["pkm"]) & sisa
        catat("Korpus", "  paper riset", int((sisa & ~pkm).sum()))
        catat("Korpus", "  artikel PkM (tidak membentuk topik, tidak diskor)", int(pkm.sum()))
        if "layak_topik_final" in k.columns:
            lay = benar(k["layak_topik_final"])
            catat("Korpus", "    riset dengan abstrak layak (membentuk topik)", int((sisa & ~pkm & lay).sum()))
            catat("Korpus", "    riset tanpa abstrak layak (ditempel lewat judul)", int((sisa & ~pkm & ~lay).sum()))
    kt = kolom(k, "tahun")
    if kt:
        th = pd.to_numeric(k.loc[sisa, kt], errors="coerce")
        print(f"      tahun terbit korpus analisis: {int(th.min())}-{int(th.max())}, kosong {int(th.isna().sum())}")
    if "sumber" in k.columns:
        ks = k["sumber"].str.split("+").map(lambda x: "+".join(sorted(t.strip() for t in x)))
        tab = pd.crosstab(ks, sisa.map({True: "korpus_analisis", False: "dikecualikan"}))
        tab.to_csv(OUT / "kombinasi_sumber_korpus.csv", encoding="utf-8-sig")
        multi = ks.str.contains(r"\+")
        print(f"      di >1 sumber: {int((multi & sisa).sum())} dari {int(sisa.sum())} korpus analisis "
              f"({(multi & sisa).sum() / sisa.sum():.1%}); dikecualikan yang di >1 sumber: {int((multi & ~sisa).sum())}")
        print("      " + tab.to_string().replace("\n", "\n      "))
    dk = k[k["alasan_teks"] != ""]
    contoh(dk, "alasan_teks")
    simpan(dk, "dikecualikan_korpus.csv", ["alasan_teks", "paper_id", "judul", "tahun", "jurnal", "sumber"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("REKAP ALUR DATA")
    print("=" * 80)
    for f in (tahap_openalex, tahap_garuda, tahap_scopus, tahap_merge, tahap_korpus):
        try:
            f()
        except Exception as e:        # satu tahap gagal tidak menghentikan tahap lain
            print(f"[ERROR] {f.__name__}: {type(e).__name__}: {e}")
    pd.DataFrame(rekap).to_csv(OUT / "rekap_alur.csv", index=False, encoding="utf-8-sig")
    print(f"\nOutput: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()