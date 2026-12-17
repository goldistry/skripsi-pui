"""
app/analysis/profil_kandidat.py   (READ ONLY: tidak mengubah file hasil apa pun)

BAHAN SLIDE LPPM untuk kandidat (default T4, T1, T6, dengan pembanding T7 dan T0):
  A. Sebaran prodi per topik   paper riset 2021-2025 (basis skor); satu paper dibagi rata ke prodi penulisnya
                               (sama dengan kondisi_dosen.py), plus jumlah dosen per prodi.
  B. Tim inti                  dosen dengan >= 2 / 3 / 5 paper riset di topik (nama hanya di file, tidak dicetak).
  C. Skenario mutu publikasi   5 besar dua skenario mutu dari skor_sensitivitas.csv.
  D. Pecahan di SPECTER2       status kekokohan + topik SPECTER2 'anak' dari kekokohan.csv.
  E. Peta fokus riset LPPM     topik per fokus (F1-F5) dari peta_fokus.csv (fokus_final bila diisi peneliti,
                               selain itu fokus_terkait usulan Gemini).

Output: data/review/profil_kandidat/
  sebaran_prodi_per_topik.csv   semua topik x prodi
  tim_inti.csv                  nama dosen per kandidat (UNTUK LPPM, jangan ditampilkan di slide umum)
  fokus_per_topik.csv
  ringkasan.txt
Cara RUN: python app/analysis/profil_kandidat.py
"""

import re
import sys
from pathlib import Path

import pandas as pd

APP = Path(__file__).resolve().parents[1]
for sub in ("topic_modeling", "criteria"):
    sys.path.insert(0, str(APP / sub))
import topic_modeling as tm_mod  # noqa: E402
import score_topics as st  # noqa: E402

MODEL = "e5q"
KANDIDAT = [4, 1, 6]
PEMBANDING = [7, 0]
AMBANG_INTI = (2, 3, 5)
BASE = tm_mod.BASE_DIR
OUT = BASE / "data" / "review" / "profil_kandidat"


def daftar(s):
    return [x.strip() for x in re.split(r"[;|]", str(s)) if x.strip()]


def singkat(u):
    return re.sub(r"^Program (Studi )?", "", str(u))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = tm_mod.dir_hasil(MODEL)
    nm = st.nama_topik(d)
    sk = st.baca_csv(d / "skor_topik.csv").set_index("topik")
    sk.index = sk.index.astype(int)
    pantau = KANDIDAT + PEMBANDING
    lap = []
    p = lap.append

    # data dasar: paper riset 2021-2025 bertopik, satu baris per pasangan paper-dosen
    dok = st.paper_riset(st.baca_csv(d / "dokumen_topik.csv"))
    dok = dok[dok["tahun"].isin([str(t) for t in st.TAHUN])].copy()
    dok["t"] = dok["topik"].astype(int)
    dosen = st.baca_csv(BASE / "data" / "dosen" / "Dosen.csv")
    unit = dict(zip(dosen["Nama"].str.strip(), dosen["Unit"].map(singkat)))
    pas = dok[["paper_id", "t", "dosen_cocok"]].assign(dsn=dok["dosen_cocok"].map(daftar)).explode("dsn")
    pas = pas.dropna(subset=["dsn"])
    pas["prodi"] = pas["dsn"].map(unit).fillna("(tidak di Dosen.csv)")

    # A. sebaran prodi
    pu = pas.drop_duplicates(["paper_id", "prodi"]).copy()
    pu["pecahan"] = 1 / pu.groupby("paper_id")["prodi"].transform("size")
    seb = (pu.groupby(["t", "prodi"]).agg(paper=("paper_id", "nunique"), pecahan=("pecahan", "sum"))
           .join(pas.groupby(["t", "prodi"])["dsn"].nunique().rename("dosen")))
    tot = pu.groupby("t")["pecahan"].sum()
    seb["porsi_pct"] = (100 * seb["pecahan"] / seb.index.get_level_values("t").map(tot)).round(1)
    seb = seb.reset_index().rename(columns={"t": "topik"})
    seb["nama_topik"] = seb["topik"].map(nm["nama"])
    seb["pecahan"] = seb["pecahan"].round(1)
    seb.sort_values(["topik", "pecahan"], ascending=[True, False]).to_csv(
        OUT / "sebaran_prodi_per_topik.csv", index=False, encoding="utf-8-sig")
    p("A. SEBARAN PRODI (paper riset 2021-2025; porsi = paper dibagi rata ke prodi penulis)")
    for t in pantau:
        s = seb[seb["topik"] == t].sort_values("pecahan", ascending=False)
        n_prodi_utama = int((s["porsi_pct"] >= 10).sum())
        p(f"  T{t} {nm.loc[t, 'nama']} | peringkat {sk.loc[t, 'peringkat']} | {int(dok[dok['t'] == t].shape[0])} paper"
          f" | {len(s)} prodi, {n_prodi_utama} prodi dengan porsi >= 10%")
        for _, r in s.head(5).iterrows():
            p(f"      {r['prodi'][:38]:<38} {r['porsi_pct']:5.1f}%  ({int(r['paper'])} paper, {int(r['dosen'])} dosen)")

    # B. tim inti
    per = pas.groupby(["t", "dsn"]).agg(paper=("paper_id", "nunique")).reset_index()
    per["prodi"] = per["dsn"].map(unit)
    inti = per[per["t"].isin(pantau) & (per["paper"] >= min(AMBANG_INTI))].copy()
    inti["topik_nama"] = inti["t"].map(nm["nama"])
    inti.sort_values(["t", "paper"], ascending=[True, False]).rename(columns={"t": "topik", "dsn": "dosen"}) \
        .to_csv(OUT / "tim_inti.csv", index=False, encoding="utf-8-sig")
    p("\nB. TIM INTI (jumlah dosen dengan >= k paper riset 2021-2025 di topik; nama di tim_inti.csv)")
    p(f"  {'topik':<44}" + "".join(f"{'>=' + str(k):>6}" for k in (1,) + AMBANG_INTI) + "   prodi tim inti (>=3)")
    for t in pantau:
        x = per[per["t"] == t]
        pr = x[x["paper"] >= 3]["prodi"].value_counts()
        p(f"  T{t:<3}{nm.loc[t, 'nama'][:40]:<41}" + "".join(f"{int((x['paper'] >= k).sum()):>6}"
                                                          for k in (1,) + AMBANG_INTI)
          + "   " + ", ".join(f"{u} {n}" for u, n in pr.items()))

    # C. skenario mutu
    f_sens = d / "skor_sensitivitas.csv"
    if f_sens.exists():
        sens = st.baca_csv(f_sens)
        p("\nC. SKENARIO MUTU PUBLIKASI (skor_sensitivitas.csv)")
        for _, r in sens[sens["varian"].str.startswith("Mutu")].iterrows():
            p(f"  {r['varian']}: 5 besar {r['5_besar']} | irisan {r['irisan_5_besar']}/5 | Spearman "
              f"{r['spearman_vs_utama']}")
            p(f"      peringkat rekomendasi utama: {r['peringkat_rekomendasi_utama']}")
        q = sk.loc[pantau, ["nama", "porsi_q1q2", "kum_per_paper"]] if "kum_per_paper" in sk else None
        if q is not None:
            med_q, med_k = pd.to_numeric(sk["porsi_q1q2"]).median(), pd.to_numeric(sk["kum_per_paper"]).median()
            p(f"  porsi Q1-Q2 dan KUM per paper (median 34 topik: {med_q:.1f}% / {med_k:.1f}):")
            for t, r in q.iterrows():
                p(f"      T{t:<3}{r['nama'][:40]:<41} Q1-Q2 {float(r['porsi_q1q2']):5.1f}%  KUM/paper "
                  f"{float(r['kum_per_paper']):5.1f}")
    else:
        p(f"\nC. {f_sens.name} tidak ada")

    # D. pecahan SPECTER2
    f_kk = d / "kekokohan.csv"
    if f_kk.exists():
        kk = st.baca_csv(f_kk).set_index("topik")
        kk.index = kk.index.astype(int)
        p("\nD. KEKOKOHAN LINTAS MODEL (kekokohan.csv)")
        for t in pantau:
            if t not in kk.index:
                continue
            r = kk.loc[t]
            pas_s2 = (f"pasangan S2 T{r['topik_s2']} (Jaccard {float(r['jaccard']):.2f}, peringkat {r['peringkat_s2']})"
                      if str(r.get("peringkat_s2", "")) not in ("", "nan") else r.get("keterangan_pasangan", "-"))
            p(f"  T{t:<3}{nm.loc[t, 'nama'][:40]:<41} status {r.get('status_25', '-')} | {pas_s2}")
            if str(r.get("anak_s2", "")).strip():
                p(f"       pecahan (anak) di SPECTER2: {r['anak_s2']}")
    else:
        p(f"\nD. {f_kk.name} tidak ada (jalankan score_topics.py banding)")

    # E. peta fokus LPPM
    hit = sorted((d / "peta_fokus").glob("*/peta_fokus.csv"))
    if hit:
        pf = st.baca_csv(hit[-1])
        pf["topik"] = pf["topik"].astype(int)
        fin = pf["fokus_final"].str.strip() if "fokus_final" in pf else pd.Series("", index=pf.index)
        pf["fokus_dipakai"] = fin.where(fin != "", pf["fokus_terkait"].str.strip())
        pf["sumber_fokus"] = (fin != "").map({True: "peneliti", False: "usulan Gemini"})
        pf["peringkat"] = pf["topik"].map(sk["peringkat"].astype(int))
        pf["nama"] = pf["topik"].map(nm["nama"])
        pf.sort_values("peringkat")[["topik", "nama", "peringkat", "fokus_dipakai", "fokus_utama", "sumber_fokus"]] \
            .to_csv(OUT / "fokus_per_topik.csv", index=False, encoding="utf-8-sig")
        nama_f = {}
        ff = BASE / "data" / "referensi" / "fokus_riset_pcu.csv"
        if ff.exists():
            fr = st.baca_csv(ff)
            kol = next((c for c in fr.columns if c not in ("kode", "deskripsi_id") and "nama" in c.lower()), None)
            if kol:
                nama_f = dict(zip(fr["kode"], fr[kol]))
        p(f"\nE. PETA FOKUS RISET LPPM ({hit[-1].parent.name}; fokus_final peneliti: "
          f"{int((pf['sumber_fokus'] == 'peneliti').sum())} topik)")
        ex = pf.assign(f=pf["fokus_dipakai"].map(daftar)).explode("f")
        for kode in sorted(ex["f"].dropna().unique()):
            s = ex[ex["f"] == kode].sort_values("peringkat")
            p(f"  {kode} {nama_f.get(kode, '')[:50]}: {len(s)} topik -> "
              + ", ".join(f"T{t} (#{r})" for t, r in zip(s["topik"], s["peringkat"])))
        tanpa = pf[pf["fokus_dipakai"] == ""].sort_values("peringkat")
        p(f"  tanpa fokus: {len(tanpa)} topik -> " + ", ".join(f"T{t} (#{r})" for t, r in
                                                              zip(tanpa["topik"], tanpa["peringkat"])))
        for t in pantau:
            r = pf[pf["topik"] == t]
            if len(r):
                r = r.iloc[0]
                p(f"  T{t}: fokus {r['fokus_dipakai'] or '-'} (utama {r['fokus_utama'] or '-'}, {r['sumber_fokus']})")
    else:
        p("\nE. peta_fokus.csv tidak ditemukan di folder topik")

    teks = "\n".join(lap)
    print(teks)
    (OUT / "ringkasan.txt").write_text(teks, encoding="utf-8")
    print(f"\nOutput: {OUT.relative_to(BASE)}  (tim_inti.csv berisi nama: hanya untuk LPPM)")


if __name__ == "__main__":
    main()