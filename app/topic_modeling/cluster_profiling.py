"""
app/topic_modeling/profil_klaster.py   (hanya membaca hasil topic_modeling.py MODE "final" + uji_stabilitas.py)

Profil "klaster dengan karakteristiknya" di DUA tingkat:
  - TOPIK  : hasil HDBSCAN final (spesifik, mis. 'struktur tahan gempa')
  - BIDANG : gabungan topik yang mirip (agglomerative clustering centroid topik di ruang SPECTER2, cosine),
             mis. 'keuangan & tata kelola perusahaan'. Jumlah bidang diatur N_BIDANG.

Karakteristik tiap topik/bidang (tanpa bobot; ini deskripsi, bukan skor akhir):
  identitas   : kata kunci, contoh judul, jumlah paper (inti klaster vs hasil tempel)
  SDM         : jumlah dosen, 3 dosen terbanyak, porsi dosen teratas (konsentrasi), prodi teratas
  mutu        : Scopus Q1-Q2, Q3-Q4, SINTA, tidak terindeks; % SINTA di jurnal internal Petra
  tren        : paper per tahun 2021-2025 + kemiringan (paper/tahun) -> naik / turun / datar
  kolaborasi  : % paper yang ditulis dosen dari >= 2 prodi
  stabilitas  : % varian UMAP/seed di mana topik tetap muncul (dari uji_stabilitas.py)

Paper yang dihitung: semua yang punya topik (inti klaster + outlier yang ditempel + paper tanpa abstrak yang
ditempel via judul). Paper dikecualikan (tipe / jurnal mahasiswa) dan outlier yang tidak ditempel TIDAK dihitung.

Pengelompokan BIDANG ada dua cara:
  1. OTOMATIS (bawaan): average linkage cosine centroid topik. Hanya usulan; di data kita hasilnya kurang rapi
     karena cosine SPECTER2 antar-centroid terkompresi (semua 0.9x) -> pohon dangkal, bidang besar campur aduk.
  2. MANUAL (dipakai kalau file data/topik/bidang_manual.csv ADA): kolom topik, bidang_nama, kata_cek (opsional).
     Diisi peneliti + divalidasi dosen pembimbing, dengan bantuan data/topik/bidang_usulan.csv
     (berisi kelompok otomatis + 3 topik tetangga terdekat tiap topik sebagai bukti).
     kata_cek = satu kata kunci yg HARUS ada di topik itu -> pengaman kalau penomoran topik berubah.

Output: data/topik/profil_topik.csv, data/topik/profil_bidang.csv, data/topik/profil_ringkasan.txt,
        data/topik/bidang_usulan.csv
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_BIDANG = 10                 # jumlah bidang OTOMATIS (dipakai hanya kalau bidang_manual.csv belum ada)
TAHUN_TREN = list(range(2021, 2026))   # 2026 belum setahun penuh -> tidak dipakai utk tren


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
TOPIK_DIR = BASE_DIR / "data" / "topik"
F_MANUAL = TOPIK_DIR / "bidang_manual.csv"


def pisah(s) -> list:
    return [re.sub(r"\s+", " ", x).strip() for x in re.split(r"[;|]", str(s)) if x.strip()]


def singkat(u: str) -> str:
    return re.sub(r"^Program (Studi )?", "", str(u))


def kategori_indeks(q: str, s: str) -> str:
    q, s = str(q).upper(), str(s).upper()
    if re.search(r"Q[12]\b", q):
        return "q1q2"
    if re.search(r"Q[34]\b", q):
        return "q3q4"
    if re.search(r"S[1-6]\b", s):
        return "sinta"
    return "tidak_terindeks"


def profil(g: pd.DataFrame) -> dict:
    n = len(g)
    dosen = g["_dosen"].explode().dropna()
    vc_d = dosen.value_counts()
    prodi = g["_prodi"].explode().dropna()
    vc_p = prodi.value_counts()
    idx = g["_indeks"].value_counts()
    th = pd.to_numeric(g["tahun"].astype(str).str[:4], errors="coerce") if "tahun" in g.columns else pd.Series(dtype=float)
    per_th = [int((th == t).sum()) for t in TAHUN_TREN]
    slope = float(np.polyfit(TAHUN_TREN, per_th, 1)[0]) if sum(per_th) >= 5 else np.nan
    rata = np.mean(per_th) if per_th else 0
    tren = ("naik" if slope > 0.15 * max(rata, 1) else "turun" if slope < -0.15 * max(rata, 1) else "datar") \
        if not np.isnan(slope) else "-"
    sinta = g["_indeks"] == "sinta"
    return {
        "n_paper": n,
        "n_inti": int((g["topik_via"] == "klaster").sum()),
        "n_dosen": int(vc_d.size),
        "dosen_teratas": "; ".join(f"{d} ({c})" for d, c in vc_d.head(3).items()),
        "porsi_dosen_teratas_pct": round(100 * vc_d.iloc[0] / n, 0) if vc_d.size else np.nan,
        "prodi_teratas": "; ".join(f"{singkat(p)} {100 * c / n:.0f}%" for p, c in vc_p.head(3).items()),
        "n_prodi_terlibat": int(vc_p.size),
        "q1q2": int(idx.get("q1q2", 0)), "q3q4": int(idx.get("q3q4", 0)),
        "sinta": int(idx.get("sinta", 0)), "tidak_terindeks": int(idx.get("tidak_terindeks", 0)),
        "pct_terindeks": round(100 * (1 - idx.get("tidak_terindeks", 0) / n), 0) if n else np.nan,
        "pct_sinta_internal": round(100 * g.loc[sinta, "_internal"].mean(), 0) if sinta.any() else np.nan,
        "paper_per_tahun_2021_2025": "/".join(map(str, per_th)),
        "tren_kemiringan": round(slope, 2) if not np.isnan(slope) else np.nan,
        "tren": tren,
        "pct_lintas_prodi": round(100 * (g["_prodi"].map(len) >= 2).mean(), 0),
    }


def main():
    f_dok = TOPIK_DIR / "dokumen_topik.csv"
    if not f_dok.exists():
        raise SystemExit("dokumen_topik.csv belum ada -> jalankan topic_modeling.py MODE='final' dulu.")
    dok = pd.read_csv(f_dok, dtype=str, keep_default_na=False)
    info = pd.read_csv(TOPIK_DIR / "topik_info.csv", dtype=str, keep_default_na=False)
    C = np.load(TOPIK_DIR / "centroid_topik_specter2.npy")
    ids = pd.read_csv(TOPIK_DIR / "centroid_topik_specter2_ids.csv")["topik"].astype(int).tolist()
    stab_f = TOPIK_DIR / "stabilitas_topik.csv"
    stab = pd.read_csv(stab_f) if stab_f.exists() else None

    d = dok[(dok["topik"] != "") & (dok["topik"] != "-1") & ~dok["topik_via"].str.startswith("dikecualikan")].copy()
    d["topik"] = d["topik"].astype(int)
    d["_dosen"] = d["dosen_cocok"].map(pisah) if "dosen_cocok" in d.columns else [[]] * len(d)
    d["_prodi"] = d["prodi"].map(pisah) if "prodi" in d.columns else [[]] * len(d)
    kosong = pd.Series([""] * len(d), index=d.index)
    d["_indeks"] = [kategori_indeks(q, s) for q, s in zip(d["scopus_tier_akhir"] if "scopus_tier_akhir" in d else kosong,
                                                          d["sinta_tier_historis"] if "sinta_tier_historis" in d else kosong)]
    d["_internal"] = d["jurnal_internal_petra"].astype(str).str.lower().eq("true") if "jurnal_internal_petra" in d.columns else False
    print(f"Paper bertopik: {len(d)} | topik: {d['topik'].nunique()} | "
          f"tidak bertopik/dikecualikan: {len(dok) - len(d)}")

    # ── TOPIK ──
    kata = dict(zip(info["topik"].astype(int), info["kata_kunci"]))
    contoh = dict(zip(info["topik"].astype(int), info.get("contoh_judul", pd.Series([""] * len(info)))))
    rows = []
    for t, g in d.groupby("topik"):
        r = {"topik": t, "kata_kunci": ", ".join(kata.get(t, "").split(", ")[:6])}
        r.update(profil(g))
        r["contoh_judul"] = contoh.get(t, "")
        rows.append(r)
    pt = pd.DataFrame(rows)

    if stab is not None:
        # cocokkan dgn uji_stabilitas lewat ukuran klaster inti (topik_awal) supaya penomoran terverifikasi
        ukuran_awal = dok[dok["topik_awal"] != ""]["topik_awal"].astype(int).value_counts()
        cocok = all(ukuran_awal.get(int(r.topik), -1) == int(r.jumlah) for r in stab.itertuples())
        if cocok:
            kol = "pct_stabil_umap_seed" if "pct_stabil_umap_seed" in stab.columns else "pct_varian_stabil"
            pt = pt.merge(stab[["topik", kol]].rename(columns={kol: "stabilitas_pct"}), on="topik", how="left")
        else:
            print("[!] Penomoran topik di stabilitas_topik.csv tidak cocok dgn model final -> jalankan ulang "
                  "uji_stabilitas.py setelah final. Kolom stabilitas dikosongkan.")
            pt["stabilitas_pct"] = np.nan
    else:
        pt["stabilitas_pct"] = np.nan

    # ── BIDANG OTOMATIS (selalu dihitung, sebagai usulan & pembanding) ──
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.metrics import adjusted_rand_score
    pos = {t: i for i, t in enumerate(ids)}
    tp = [t for t in pt["topik"] if t in pos]
    Ct = C[[pos[t] for t in tp]]
    Cn = Ct / np.linalg.norm(Ct, axis=1, keepdims=True)
    S = Cn @ Cn.T                                     # cosine antar-centroid topik
    k = min(N_BIDANG, len(tp))
    lab = fcluster(linkage(Ct, method="average", metric="cosine"), t=k, criterion="maxclust")
    auto_of = dict(zip(tp, lab))
    pt["bidang_otomatis"] = pt["topik"].map(auto_of)
    # 3 tetangga terdekat tiap topik (bukti utk pemetaan manual)
    tet = {}
    for i, t in enumerate(tp):
        urut = [j for j in np.argsort(-S[i]) if j != i][:3]
        tet[t] = "; ".join(f"T{tp[j]} {S[i, j]:.3f}" for j in urut)
    pt["topik_terdekat"] = pt["topik"].map(tet)

    usulan = pt[["topik", "bidang_otomatis", "n_paper", "kata_kunci", "prodi_teratas", "topik_terdekat",
                 "contoh_judul"]].sort_values(["bidang_otomatis", "n_paper"], ascending=[True, False]).copy()
    usulan.insert(1, "bidang_nama", "")
    usulan.insert(2, "kata_cek", usulan["kata_kunci"].str.split(", ").str[0])
    usulan.to_csv(TOPIK_DIR / "bidang_usulan.csv", index=False, encoding="utf-8-sig")

    # ── BIDANG yang DIPAKAI: manual kalau ada, kalau tidak otomatis ──
    if F_MANUAL.exists():
        mode_bidang = "MANUAL"
        m = pd.read_csv(F_MANUAL, dtype=str, keep_default_na=False)
        m["topik"] = m["topik"].str.replace("T", "", regex=False).str.strip().astype(int)
        m["bidang_nama"] = m["bidang_nama"].str.strip()
        hilang = sorted(set(tp) - set(m.loc[m["bidang_nama"] != "", "topik"]))
        if hilang:
            raise SystemExit(f"[!] bidang_manual.csv: topik belum diberi bidang_nama: {hilang}")
        lebih = sorted(set(m["topik"]) - set(tp))
        if lebih:
            print(f"[!] bidang_manual.csv berisi topik yang tidak ada di model final (diabaikan): {lebih}")
        if "kata_cek" in m.columns:
            kk = dict(zip(pt["topik"], pt["kata_kunci"].str.lower()))
            salah = [(int(r.topik), r.kata_cek) for r in m.itertuples()
                     if r.topik in kk and r.kata_cek.strip() and r.kata_cek.strip().lower() not in kk[r.topik]]
            if salah:
                raise SystemExit(f"[!] kata_cek tidak cocok (penomoran topik berubah?): {salah}\n"
                                 f"    Cek ulang bidang_manual.csv terhadap bidang_usulan.csv terbaru.")
        nama_of = dict(zip(m["topik"], m["bidang_nama"]))
        # nomor bidang: urut dari jumlah paper terbesar
        besar = pt.assign(_b=pt["topik"].map(nama_of)).groupby("_b")["n_paper"].sum().sort_values(ascending=False)
        no_of = {b: i + 1 for i, b in enumerate(besar.index)}
        bidang_of = {t: no_of[nama_of[t]] for t in tp}
        nama_b = {v: k_ for k_, v in no_of.items()}
        ari = adjusted_rand_score([auto_of[t] for t in tp], [bidang_of[t] for t in tp])
        print(f"Bidang MANUAL: {len(no_of)} bidang | kesesuaian dgn pengelompokan otomatis (ARI) = {ari:.2f}")
    else:
        mode_bidang = f"OTOMATIS (N_BIDANG={N_BIDANG}, nama sementara)"
        bidang_of = auto_of
        nama_b = {}
        for b, g in pt.groupby("bidang_otomatis"):
            top2 = g.sort_values("n_paper", ascending=False).head(2)
            nama_b[b] = " / ".join(", ".join(x.split(", ")[:2]) for x in top2["kata_kunci"])
        print(f"bidang_manual.csv belum ada -> pakai pengelompokan otomatis. Usulan utk diisi: "
              f"{TOPIK_DIR / 'bidang_usulan.csv'}")
    pt["bidang"] = pt["topik"].map(bidang_of)
    pt["bidang_nama"] = pt["bidang"].map(nama_b)

    # kekompakan bidang: rata-rata cosine antar-centroid topik anggotanya (relatif; cosine SPECTER2 terkompresi)
    def kompak(anggota):
        ii = [tp.index(t) for t in anggota if t in tp]
        if len(ii) < 2:
            return np.nan
        sub = S[np.ix_(ii, ii)]
        return float(sub[np.triu_indices(len(ii), 1)].mean())

    d["bidang"] = d["topik"].map(bidang_of)
    rows = []
    for b, g in d.groupby("bidang"):
        anggota = pt[pt["bidang"] == b].sort_values("n_paper", ascending=False)
        r = {"bidang": int(b), "bidang_nama": nama_b[b], "n_topik": len(anggota),
             "topik_anggota": "; ".join(f"T{t} ({n})" for t, n in zip(anggota["topik"], anggota["n_paper"]))}
        r.update(profil(g))
        r["cos_antar_topik_rata2"] = round(kompak(anggota["topik"].tolist()), 3) if len(anggota) > 1 else np.nan
        r["stabilitas_rata2_topik"] = round(anggota["stabilitas_pct"].mean(), 0) if anggota["stabilitas_pct"].notna().any() else np.nan
        rows.append(r)
    pb = pd.DataFrame(rows).sort_values("n_paper", ascending=False)
    pt = pt.sort_values(["bidang", "n_paper"], ascending=[True, False])

    pt.to_csv(TOPIK_DIR / "profil_topik.csv", index=False, encoding="utf-8-sig")
    pb.to_csv(TOPIK_DIR / "profil_bidang.csv", index=False, encoding="utf-8-sig")

    # ── ringkasan teks ──
    out = []
    pr = out.append
    pr(f"PROFIL {len(pb)} BIDANG / {len(pt)} TOPIK | pengelompokan bidang: {mode_bidang}")
    pr(f"(cos antar-topik = kekompakan bidang; acuan: rata-rata cosine SEMUA pasangan topik = "
       f"{S[np.triu_indices(len(tp), 1)].mean():.3f})\n")
    for _, b in pb.iterrows():
        pr("=" * 100)
        ko = "" if pd.isna(b["cos_antar_topik_rata2"]) else f" | cos antar-topik {b['cos_antar_topik_rata2']:.3f}"
        pr(f"BIDANG {b['bidang']}: {b['bidang_nama']}{ko}")
        pr(f"  {b['n_paper']} paper | {b['n_dosen']} dosen | prodi: {b['prodi_teratas']}")
        pr(f"  Q1-Q2 {b['q1q2']} | Q3-Q4 {b['q3q4']} | SINTA {b['sinta']} (internal {b['pct_sinta_internal']}%) | "
           f"tidak terindeks {b['tidak_terindeks']} | tren {b['tren']} ({b['paper_per_tahun_2021_2025']}) | "
           f"lintas prodi {b['pct_lintas_prodi']}%")
        for _, t in pt[pt["bidang"] == b["bidang"]].iterrows():
            st = "" if pd.isna(t["stabilitas_pct"]) else f" | stabil {t['stabilitas_pct']:.0f}%"
            pr(f"    T{t['topik']:<3} {t['n_paper']:4d} paper | {t['n_dosen']:3d} dosen (teratas {t['porsi_dosen_teratas_pct']:.0f}%) "
               f"| Q1-Q2 {t['q1q2']:3d} SINTA {t['sinta']:3d} | {t['tren']:5s}{st} | {t['kata_kunci'][:60]}")
    teks = "\n".join(out)
    print(teks)
    (TOPIK_DIR / "profil_ringkasan.txt").write_text(teks, encoding="utf-8")
    print(f"\nOutput: {TOPIK_DIR / 'profil_topik.csv'}\n        {TOPIK_DIR / 'profil_bidang.csv'}\n"
          f"        {TOPIK_DIR / 'profil_ringkasan.txt'}")


if __name__ == "__main__":
    sys.exit(main())