"""
app/criteria/score_topics.py   v1.6 (18 Nov 2026: + 2 skenario mutu publikasi setelah validasi pakar)
                               v1.5 (12 Nov 2026: SDM utama >= 1 paper atas arahan pembimbing, >= 2 paper jadi sensitivitas)

SKOR KRITERIA + AHP untuk setiap topik, lalu rekomendasi, insight kuadran, Monte Carlo bobot, sensitivitas,
dan (mode banding) kekokohan lintas embedding E5 vs SPECTER2.
Semua aturan di bawah DITETAPKAN 11 Nov 2026 SEBELUM skor dilihat (KEPUTUSAN_10NOV2026.md).

KRITERIA (bobot AHP dihitung ulang dari matriks pakar di MATRIKS_PAKAR, metode eigenvektor)
  Keunikan terhadap PUI lain   1 - cosine maks(centroid topik, profil 85 PUI)          (makin besar makin unik)
  Tren minat riset             rata-rata pertumbuhan porsi topik OpenAlex anggota, global (aturan_tren.txt)
  Keselarasan prioritas nas.   rata-rata 3 cosine tertinggi(centroid, 329 topik prioritas)
  Kekuatan SDM                 jumlah dosen berbeda dgn >= 1 paper riset di topik, 2021-2025
  Angka kredit publikasi (KUM) jumlah AK maksimal per paper / 5 tahun (2021-2025), Juknis 39/2026
  Sitasi Google Scholar        persentil sitasi per tahun terbit, rata-rata per topik ditarik ke rata-rata kampus (k=10)
  Paper riset = bukan PkM, bukan tipe dikecualikan, bukan jurnal mahasiswa, bukan salah atribusi; topik != -1.
  Semua kriteria -> persentil peringkat 0..1 antar topik (rata-rata utk seri) -> dibobot.

PEMETAAN KUM per paper (nilai maksimal Juknis; bila ada beberapa status, ambil yang tertinggi)
  Scopus Q1 40, Q2 38, Q3 35, Q4 33 (kuartil CiteScore sbg pendekatan SJR) | SINTA S1-S2 25, S3-S4 20, S5-S6 15
  artikel/review jurnal tanpa peringkat 10 | prosiding: terindeks Scopus 20, lainnya 7,5 (konservatif)
  book chapter: terindeks Scopus 15, lainnya 10 | jenis di luar Juknis (preprint, abstrak konferensi, dll.) 0

REKOMENDASI & INSIGHT
  Rekomendasi utama = 5 topik teratas yang BUKAN campuran. Campuran di 5 besar -> insight (tidak dibuang diam-diam).
  Kuadran: X = kekuatan internal (SDM, KUM, sitasi; bobot sub-AHP), Y = peluang eksternal (keunikan, tren, prioritas;
  bobot AHP dinormalisasi ulang); belah di median (>= median = tinggi): Unggulan / Potensi berkembang /
  Kuat tetapi jenuh / Lainnya.
  Monte Carlo bobot (seed 42, 10.000 kali): (a) Dirichlet(50 x bobot AHP) = variasi di sekitar penilaian pakar,
  (b) Dirichlet(1,...,1) = semua kombinasi bobot sama mungkin. Dilaporkan: % masuk 5 besar (non-campuran).
  Sensitivitas: SDM >= 2 paper | prioritas cosine maks | prioritas teks topik saja | PUI nama saja | tanpa sitasi |
  tren Indonesia | K1 dengan PkM | termasuk 2026 (SDM & KUM) | tanpa jurnal internal Petra (SDM, KUM, sitasi) | sitasi diganti h-index topik | h-index ditambahkan (bobot sitasi dibagi dua) |
  mutu = rata-rata KUM per paper | mutu = porsi paper Scopus Q1-Q2 (dua skenario terakhir ditambahkan 18 Nov 2026
  SETELAH validasi pakar; bobot KUM tetap 0,113, hanya definisi ukurannya yang diganti).
  Dilaporkan Spearman vs utama dan irisan 5 besar. h-index topik (Banks 2006) juga dilaporkan beserta korelasinya
  dengan ukuran topik, SDM, KUM, sitasi, dan rata-rata tahun terbit (bukti tumpang tindih / bias umur).

KEKOKOHAN LINTAS EMBEDDING (mode banding; butuh skor kedua model + data/topik/pasangan_topik.csv)
  Spearman skor AHP pada topik berpasangan sah (Jaccard >= 0,5; juga 0,4/0,6).
  Status per topik E5: KOKOH = berpasangan + kuartil atas (ceil 25%) di kedua model; TIDAK KOKOH = berpasangan tapi
  tidak; TIDAK DAPAT DIBANDINGKAN 1:1 = tak berpasangan. Sensitivitas batas 10% / 25% / 50%.

Jalankan (dari app/criteria/):
  python score_topics.py                  -> model FINAL (e5q)
  python score_topics.py model=specter2
  python score_topics.py banding          -> setelah kedua model diskor
Output di folder topik model (data/topik/ atau data/topik/final_specter2/):
  skor_topik.csv, skor_sensitivitas.csv, skor_montecarlo.csv, rekomendasi.txt ; banding -> data/topik/kekokohan.csv
"""

import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "topic_modeling"))
import topic_modeling as tm_mod  # noqa: E402  dir_hasil(), MODEL_FINAL, BASE_DIR

# ─────────────────────────────────────────────
# ATURAN (jangan diubah setelah skor dilihat)
# ─────────────────────────────────────────────
TAHUN = list(range(2021, 2026))
MIN_PAPER_SDM, MIN_PAPER_SDM_SENS = 1, 2   # 12 Nov: diubah atas arahan pembimbing (semula 2, 1)
TOP_PRIORITAS = 3
SUSUT_SITASI = 10
N_REKOM = 5
MC_N, MC_SEED, MC_KONS = 10_000, 42, 50
KUARTIL_ATAS = 0.25
BATAS_SENS_KOKOH = (0.10, 0.25, 0.50)

KRIT = ["keunikan", "tren", "prioritas", "sdm", "kum", "sitasi"]
NAMA_KRIT = {"keunikan": "Keunikan", "tren": "Tren", "prioritas": "Prioritas nasional",
             "sdm": "Kekuatan SDM", "kum": "Angka kredit (KUM)", "sitasi": "Sitasi"}
INTERNAL, EKSTERNAL = ["sdm", "kum", "sitasi"], ["keunikan", "tren", "prioritas"]

# Matriks pakar AHP-OS (session fava9Y, 10 Nov 2026). Tambah pakar = tambah matriks ke daftar.
MATRIKS_PAKAR = {
    "kriteria": [  # urutan: Keunikan, Tren, Prioritas Nasional, Kekuatan SDM dan Publikasi
        [[1, 3, 5, 1 / 3], [1 / 3, 1, 5, 1 / 7], [1 / 5, 1 / 5, 1, 1 / 9], [3, 7, 9, 1]],
    ],
    "sub_k1": [    # urutan: Kekuatan SDM, Angka Kredit Publikasi, Sitasi Google Scholar
        [[1, 5, 7], [1 / 5, 1, 3], [1 / 7, 1 / 3, 1]],
    ],
}

KUM_SCOPUS = {"Q1": 40, "Q2": 38, "Q3": 35, "Q4": 33}
KUM_SINTA = {"S1": 25, "S2": 25, "S3": 20, "S4": 20, "S5": 15, "S6": 15}
JENIS_ARTIKEL = {"article", "review"}

BASE = tm_mod.BASE_DIR
PUI_DIR = BASE / "data" / "pui" / "embedding"
PRIO_DIR = BASE / "data" / "prioritas_nasional" / "embedding"
SITASI_CSV = BASE / "data" / "sitasi" / "sitasi_scholar.csv"
TREN_DIR = BASE / "data" / "tren_riset"


# ─────────────────────────────────────────────
# ALAT
# ─────────────────────────────────────────────
def baca_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig", dtype=str, keep_default_na=False)


def benar(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "ya", "yes"])


def persentil(x: pd.Series) -> pd.Series:
    """Persentil peringkat 0..1 (rata-rata utk seri); NaN tetap NaN."""
    r = x.rank(method="average")
    n = r.notna().sum()
    return (r - 1) / (n - 1) if n > 1 else r * 0


def bobot_ahp(mats: list):
    """Gabung pakar (rata-rata geometrik per sel), lalu eigenvektor utama. CR versi Alonso-Lamata (spt AHP-OS)."""
    M = np.exp(np.mean([np.log(np.array(m, float)) for m in mats], axis=0))
    w, v = np.linalg.eig(M)
    i = int(np.argmax(w.real))
    x = np.abs(v[:, i].real)
    x /= x.sum()
    n = len(M)
    cr = (w[i].real - n) / (2.7699 * n - 4.3513 - n)
    return x, float(cr)


def bobot_global() -> dict:
    a, cr_a = bobot_ahp(MATRIKS_PAKAR["kriteria"])
    b, cr_b = bobot_ahp(MATRIKS_PAKAR["sub_k1"])
    w = dict(zip(["keunikan", "tren", "prioritas"], a[:3]))
    w.update(dict(zip(["sdm", "kum", "sitasi"], a[3] * b)))
    print(f"Bobot AHP ({len(MATRIKS_PAKAR['kriteria'])} pakar): "
          + ", ".join(f"{NAMA_KRIT[k]} {w[k]:.4f}" for k in KRIT) + f" | CR {cr_a:.4f} / {cr_b:.4f}")
    if max(cr_a, cr_b) > 0.10:
        print("[!] CR > 0,10 -> penilaian pakar tidak konsisten.")
    return w


def nama_topik(d: Path) -> pd.DataFrame:
    nm = baca_csv(d / "nama_topik.csv")
    nf = nm["nama_final"].str.strip() if "nama_final" in nm else pd.Series("", index=nm.index)
    nm["nama"] = nf.where(nf != "", nm["nama_usulan_id"].str.strip())
    c = nm["campuran_final"].str.strip().str.lower() if "campuran_final" in nm else pd.Series("", index=nm.index)
    nm["campuran"] = c.replace("", "tidak")
    nm["topik"] = nm["topik"].astype(int)
    return nm.set_index("topik")[["nama", "campuran"]]


# ─────────────────────────────────────────────
# KRITERIA
# ─────────────────────────────────────────────
def paper_riset(dok: pd.DataFrame, dengan_pkm: bool = False) -> pd.DataFrame:
    m = pd.Series(True, index=dok.index)
    for c in ("tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan") + (() if dengan_pkm else ("pkm",)):
        if c in dok:
            m &= ~benar(dok[c])
    m &= ~dok["topik"].isin(["-1", ""])
    return dok[m].copy()


def kum_paper(r) -> float:
    tipe = r["tipe_norm"].strip().lower()
    scopus = "scopus" in r["sumber"].lower()
    q, s = r["scopus_tier_akhir"].strip(), r["sinta_tier_historis"].strip()
    if tipe in JENIS_ARTIKEL:
        return float(max(KUM_SCOPUS.get(q, 0), KUM_SINTA.get(s, 0), 10))
    if tipe == "conference-paper":
        return 20.0 if scopus else 7.5
    if tipe == "book-chapter":
        return 15.0 if scopus else 10.0
    return 0.0


def kriteria_internal(riset: pd.DataFrame, topik: list, min_sdm: int, sitasi: pd.DataFrame,
                      tahun: list = TAHUN, lama_tahun: float | None = None) -> pd.DataFrame:
    """tahun/lama_tahun hanya diubah utk skenario 'termasuk 2026' (pembagi KUM = lama periode dalam tahun)."""
    r = riset[riset["tahun"].isin([str(t) for t in tahun])].copy()
    r["t"] = r["topik"].astype(int)
    r["kum"] = r.apply(kum_paper, axis=1)
    dos = r[["t", "dosen_cocok"]].assign(d=r["dosen_cocok"].str.split(";")).explode("d")
    dos["d"] = dos["d"].str.strip()
    dos = dos[dos["d"] != ""]
    per = dos.groupby(["t", "d"]).size()
    sdm = (per >= min_sdm).groupby(level=0).sum()

    # sitasi: persentil per tahun terbit di antara paper riset 2021-2025 yang punya data, lalu susut ke rata-rata kampus
    s = r[["paper_id", "t", "tahun"]].merge(sitasi, on="paper_id", how="inner")
    s["p"] = s.groupby("tahun")["gs_kutipan"].rank(pct=True, method="average")
    rata = s["p"].mean()
    g = s.groupby("t")["p"].agg(["mean", "size"])
    sit = (g["size"] * g["mean"] + SUSUT_SITASI * rata) / (g["size"] + SUSUT_SITASI)

    # h-index topik (Banks 2006): h paper anggota dengan sitasi Google Scholar >= h. Paper tanpa data tidak
    # menambah h (sama dengan sitasi 0), jadi cakupan data tetap dilaporkan.
    def h_index(c):
        c = np.sort(c.to_numpy())[::-1]
        return int((c >= np.arange(1, len(c) + 1)).sum())
    hidx = s.groupby("t")["gs_kutipan"].apply(h_index)

    out = pd.DataFrame(index=topik)
    out["n_paper_riset_2021_2025"] = r.groupby("t").size()
    out["sdm"] = sdm
    out["kum"] = r.groupby("t")["kum"].sum() / (lama_tahun or len(tahun))
    out["sitasi"] = sit
    out["sitasi_cakupan_pct"] = 100 * g["size"] / out["n_paper_riset_2021_2025"]
    out["h_index"] = hidx
    out["rata_tahun_terbit"] = r.groupby("t")["tahun"].apply(lambda x: x.astype(int).mean())
    # porsi paper riset 2021-2025 di jurnal Scopus Q1/Q2 (persen); dipakai untuk skenario mutu (18 Nov 2026)
    q12 = r["scopus_tier_akhir"].str.strip().isin(["Q1", "Q2"])
    out["porsi_q1q2"] = 100 * q12.groupby(r["t"]).sum() / r.groupby("t").size()
    out[["n_paper_riset_2021_2025", "sdm", "kum"]] = out[["n_paper_riset_2021_2025", "sdm", "kum"]].fillna(0)
    out["sitasi"] = out["sitasi"].fillna(rata)        # topik tanpa data sitasi -> rata-rata kampus
    out["h_index"] = out["h_index"].fillna(0)
    out["porsi_q1q2"] = out["porsi_q1q2"].fillna(0)
    out["sitasi_cakupan_pct"] = out["sitasi_cakupan_pct"].fillna(0).round(1)
    return out


def kemiringan(jml: dict, total: dict) -> float:
    x = np.array(TAHUN, float)
    y = np.log(np.array([(jml.get(t, 0) + 0.5) / total[t] for t in TAHUN]))
    return float(np.polyfit(x - x.mean(), y, 1)[0])


def kriteria_tren(riset_semua: pd.DataFrame, topik: list) -> pd.DataFrame:
    """Sama dengan research_trend.py hitung, tapi untuk dokumen_topik model mana pun."""
    pap = baca_csv(TREN_DIR / "paper_topik_openalex.csv")
    h = pd.read_csv(TREN_DIR / "hitung_topik_openalex.csv", dtype={"topik_oa": str})
    tot = pd.read_csv(TREN_DIR / "total_publikasi.csv")
    g = {}
    for (t, cak), s in h.groupby(["topik_oa", "cakupan"]):
        total = dict(zip(tot.loc[tot["cakupan"] == cak, "tahun"], tot.loc[tot["cakupan"] == cak, "jumlah"]))
        g[(t, cak)] = kemiringan(dict(zip(s["tahun"], s["jumlah"])), total)
    d = riset_semua[["paper_id", "topik"]].merge(pap[["paper_id", "topik_oa"]], on="paper_id", how="left")
    d["topik_oa"] = d["topik_oa"].fillna("")
    out = pd.DataFrame(index=topik)
    for t, s in d.groupby(d["topik"].astype(int)):
        w = s.loc[s["topik_oa"] != "", "topik_oa"].value_counts()
        out.loc[t, "tren_cakupan_pct"] = round(100 * w.sum() / len(s), 1)
        for cak, kol in (("global", "tren"), ("ID", "tren_ID")):
            ww = w[[(i, cak) in g for i in w.index]]
            out.loc[t, kol] = float(np.average([g[(i, cak)] for i in ww.index], weights=ww.values)) if len(ww) else np.nan
    return out


def kriteria_embedding(d: Path, model: str, topik: list) -> pd.DataFrame:
    C = np.load(d / f"centroid_topik_{model}.npy").astype(np.float64)
    ids = pd.read_csv(d / f"centroid_topik_{model}_ids.csv")["topik"].astype(int).tolist()
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    pos = {t: i for i, t in enumerate(ids)}
    C = C[[pos[t] for t in topik]]

    def norm(X):
        X = X.astype(np.float64)
        return X / np.linalg.norm(X, axis=1, keepdims=True)

    Pp, Pn = norm(np.load(PUI_DIR / f"pui_{model}_profil.npy")), norm(np.load(PUI_DIR / f"pui_{model}_nama.npy"))
    pmeta = baca_csv(PUI_DIR / f"pui_{model}_meta.csv")
    Rp, Rt = norm(np.load(PRIO_DIR / f"prioritas_{model}.npy")), norm(np.load(PRIO_DIR / f"prioritas_{model}_topik.npy"))
    rmeta = baca_csv(PRIO_DIR / "prioritas_meta.csv")

    S, Sn, R, Rt_ = C @ Pp.T, C @ Pn.T, C @ Rp.T, C @ Rt.T
    out = pd.DataFrame(index=topik)
    out["keunikan"] = 1 - S.max(1)
    out["keunikan_nama_pui"] = 1 - Sn.max(1)
    top = lambda M, k: np.sort(M, 1)[:, -k:].mean(1)  # noqa: E731
    out["prioritas"] = top(R, TOP_PRIORITAS)
    out["prioritas_maks"] = R.max(1)
    out["prioritas_teks_topik"] = top(Rt_, TOP_PRIORITAS)
    out["pui_terdekat"] = [" | ".join(f"{pmeta.loc[j, 'nama_pui']} ({pmeta.loc[j, 'perguruan_tinggi']}, "
                                      f"{S[i, j]:.3f})" for j in np.argsort(-S[i])[:3]) for i in range(len(topik))]
    out["prioritas_terdekat"] = [" | ".join(f"{rmeta.loc[j, 'id_topik']} {rmeta.loc[j, 'bidang']}: "
                                            f"{rmeta.loc[j, 'topik']} ({R[i, j]:.3f})"
                                            for j in np.argsort(-R[i])[:3]) for i in range(len(topik))]
    return out


# ─────────────────────────────────────────────
# SKOR
# ─────────────────────────────────────────────
def skor(raw: pd.DataFrame, w: dict, kolom: dict | None = None) -> pd.Series:
    """kolom: pengganti kolom mentah per kriteria (utk sensitivitas)."""
    kolom = kolom or {}
    tot = 0
    for k in KRIT:
        if w.get(k, 0) == 0:
            continue
        tot = tot + w[k] * persentil(raw[kolom.get(k, k)])
    return tot


def lima_besar(sk: pd.Series, campur: pd.Series, n=N_REKOM) -> list:
    return [t for t in sk.sort_values(ascending=False).index if campur[t] != "ya"][:n]


def monte_carlo(P: pd.DataFrame, w: dict, campur: pd.Series):
    rng = np.random.default_rng(MC_SEED)
    w0 = np.array([w[k] for k in KRIT])
    M = P[KRIT].to_numpy()
    boleh = (campur.loc[P.index] != "ya").to_numpy()
    hasil = {}
    for nama, alpha in (("sekitar_pakar", MC_KONS * w0), ("bobot_bebas", np.ones(len(KRIT)))):
        W = rng.dirichlet(alpha, MC_N)
        S = M @ W.T                                       # topik x simulasi
        S[~boleh] = -np.inf
        urut = np.argsort(-S, axis=0)[:N_REKOM]
        frek = np.bincount(urut.ravel(), minlength=len(P)) / MC_N
        hasil[nama] = pd.Series(frek, index=P.index)
    return pd.DataFrame(hasil)


def cek_mutu(raw: pd.DataFrame):
    """Porsi Q1-Q2 di sini harus sama dengan mutu_publikasi_per_topik.csv (angka di Tabel 4.11), selisih <= 0,06."""
    hit = [p for p in BASE.rglob("mutu_publikasi_per_topik.csv") if "_arsip" not in p.parts]
    if len(hit) != 1:
        print(f"[i] pemeriksaan porsi Q1-Q2 dilewati (ditemukan {len(hit)} file mutu_publikasi_per_topik.csv)")
        return
    m = baca_csv(hit[0])
    m.index = m["topik"].astype(float).astype(int)
    ref = pd.to_numeric(m["pct_q1q2"], errors="coerce").reindex(raw.index)
    selisih = (raw["porsi_q1q2"] - ref).abs().max()
    print(f"Pemeriksaan porsi Q1-Q2 vs {hit[0].name}: selisih maksimum {selisih:.3f} poin"
          + ("" if selisih <= 0.06 else "  [!] terlalu besar -> definisi Q1-Q2 berbeda, cek sebelum dipakai"))


def jalankan(model: str):
    d = tm_mod.dir_hasil(model)
    print(f"\n=== {model} | {d} ===")
    w = bobot_global()
    nm = nama_topik(d)
    dok = baca_csv(d / "dokumen_topik.csv")
    topik = pd.read_csv(d / f"centroid_topik_{model}_ids.csv")["topik"].astype(int).tolist()
    sit = baca_csv(SITASI_CSV)[["paper_id", "gs_kutipan"]]
    sit["gs_kutipan"] = pd.to_numeric(sit["gs_kutipan"], errors="coerce")
    sit = sit.dropna().drop_duplicates("paper_id")

    riset = paper_riset(dok)
    print(f"Paper riset bertopik: {len(riset)} (2021-2025: {riset['tahun'].isin([str(t) for t in TAHUN]).sum()})")
    raw = kriteria_internal(riset, topik, MIN_PAPER_SDM, sit)
    raw["sdm_min2"] = kriteria_internal(riset, topik, MIN_PAPER_SDM_SENS, sit)["sdm"]
    pk = kriteria_internal(paper_riset(dok, dengan_pkm=True), topik, MIN_PAPER_SDM, sit)
    raw["sdm_pkm"], raw["kum_pkm"] = pk["sdm"], pk["kum"]
    # skenario 'termasuk 2026' (ditambahkan 12 Nov 2026 SETELAH skor utama dilihat; dilaporkan terbuka):
    # SDM & KUM memakai paper 2021-2026 (data sampai September 2026 -> KUM dibagi 5,75 tahun);
    # sitasi & tren tetap 2021-2025 karena keduanya tidak bisa memakai tahun parsial.
    t26 = kriteria_internal(riset, topik, MIN_PAPER_SDM, sit, tahun=TAHUN + [2026], lama_tahun=len(TAHUN) + 0.75)
    raw["sdm_2026"], raw["kum_2026"] = t26["sdm"], t26["kum"]
    if "jurnal_internal_petra" in riset:      # skenario direncanakan sejak bimbingan 30 Sep (pertanyaan no. 9)
        ti = kriteria_internal(riset[~benar(riset["jurnal_internal_petra"])], topik, MIN_PAPER_SDM, sit)
        raw["sdm_tanpa_internal"], raw["kum_tanpa_internal"], raw["sitasi_tanpa_internal"] = \
            ti["sdm"], ti["kum"], ti["sitasi"]
    raw = raw.join(kriteria_tren(riset, topik)).join(kriteria_embedding(d, model, topik))
    # skenario mutu publikasi (ditambahkan 18 Nov 2026 SETELAH validasi pakar; dilaporkan terbuka):
    # KUM per paper = jumlah KUM / jumlah paper (pembagi 5 tahun tidak memengaruhi peringkat)
    n_p = raw["n_paper_riset_2021_2025"].where(raw["n_paper_riset_2021_2025"] > 0)
    raw["kum_per_paper"] = raw["kum"] / n_p
    raw["kum_per_paper"] = raw["kum_per_paper"].fillna(raw["kum_per_paper"].median())
    cek_mutu(raw)
    for k in KRIT:
        if raw[k].isna().any():
            print(f"[!] {k} kosong utk topik {raw.index[raw[k].isna()].tolist()} -> diisi median")
            raw[k] = raw[k].fillna(raw[k].median())
    raw["tren_ID"] = raw["tren_ID"].fillna(raw["tren_ID"].median())

    P = pd.DataFrame({k: persentil(raw[k]) for k in KRIT}, index=topik)
    sk = skor(raw, w)
    campur = nm["campuran"].reindex(topik).fillna("tidak")
    wi = {k: w[k] / sum(w[j] for j in INTERNAL) for k in INTERNAL}
    we = {k: w[k] / sum(w[j] for j in EKSTERNAL) for k in EKSTERNAL}
    X = sum(wi[k] * P[k] for k in INTERNAL)
    Y = sum(we[k] * P[k] for k in EKSTERNAL)
    xt, yt = X >= X.median(), Y >= Y.median()
    kuadran = np.select([xt & yt, ~xt & yt, xt & ~yt], ["Unggulan", "Potensi berkembang", "Kuat tetapi jenuh"],
                        "Lainnya")

    hasil = pd.DataFrame(index=topik)
    hasil.index.name = "topik"
    hasil["nama"] = nm["nama"].reindex(topik)
    hasil["campuran"] = campur
    fb = d / "bidang_topik.csv"
    if fb.exists():
        b = baca_csv(fb)
        hasil["bidang"] = b.set_index(b["topik"].astype(int))["bidang"].reindex(topik)
    hasil["skor_ahp"] = sk.round(4)
    hasil["peringkat"] = sk.rank(ascending=False, method="min").astype(int)
    for k in KRIT:
        hasil[f"p_{k}"] = P[k].round(3)
    hasil["internal_X"], hasil["eksternal_Y"], hasil["kuadran"] = X.round(3), Y.round(3), kuadran
    hasil = hasil.join(raw.round(4))
    mc = monte_carlo(P, w, campur)
    hasil["mc_top5_sekitar_pakar"], hasil["mc_top5_bobot_bebas"] = mc["sekitar_pakar"].round(3), mc["bobot_bebas"].round(3)
    hasil = hasil.sort_values("peringkat")
    hasil.to_csv(d / "skor_topik.csv", encoding="utf-8-sig")
    mc.round(4).to_csv(d / "skor_montecarlo.csv", encoding="utf-8-sig")

    # ── sensitivitas ──
    varian = {
        "SDM >= 2 paper": dict(kolom={"sdm": "sdm_min2"}),
        "Prioritas cosine maks": dict(kolom={"prioritas": "prioritas_maks"}),
        "Prioritas teks topik saja": dict(kolom={"prioritas": "prioritas_teks_topik"}),
        "PUI nama saja": dict(kolom={"keunikan": "keunikan_nama_pui"}),
        "Tanpa sitasi": dict(w={**w, "sitasi": 0}),
        "Tren Indonesia": dict(kolom={"tren": "tren_ID"}),
        "K1 dengan PkM": dict(kolom={"sdm": "sdm_pkm", "kum": "kum_pkm"}),
        "Termasuk 2026 (SDM & KUM)": dict(kolom={"sdm": "sdm_2026", "kum": "kum_2026"}),
        "Tanpa jurnal internal Petra": dict(kolom={"sdm": "sdm_tanpa_internal", "kum": "kum_tanpa_internal",
                                                   "sitasi": "sitasi_tanpa_internal"}),
        "Sitasi diganti h-index topik": dict(kolom={"sitasi": "h_index"}),
        "h-index ditambahkan (bobot sitasi dibagi dua)": dict(w={**w, "sitasi": w["sitasi"] / 2},
                                                             tambah=[("h_index", w["sitasi"] / 2)]),
        # ditambahkan 18 Nov 2026 SETELAH validasi pakar (pakar: mutu publikasi seharusnya kriteria wajib);
        # bobot KUM tetap 0,113, hanya definisi ukurannya yang diganti
        "Mutu = rata-rata KUM per paper": dict(kolom={"kum": "kum_per_paper"}),
        "Mutu = porsi paper Q1-Q2": dict(kolom={"kum": "porsi_q1q2"}),
    }
    utama5 = lima_besar(sk, campur)
    rows = []
    for nama, v in list(varian.items()):
        if any(c not in raw for c in v.get("kolom", {}).values()):
            print(f"[i] skenario '{nama}' dilewati (kolom data tidak ada)")
            varian.pop(nama)
    for nama, v in varian.items():
        s2 = skor(raw, v.get("w", w), v.get("kolom"))
        for kol, bb in v.get("tambah", []):
            s2 = s2 + bb * persentil(raw[kol])
        l5 = lima_besar(s2, campur)
        pr = s2.rank(ascending=False, method="min").astype(int)
        rows.append({"varian": nama, "spearman_vs_utama": round(sk.corr(s2, method="spearman"), 3),
                     "irisan_5_besar": len(set(l5) & set(utama5)), "5_besar": ", ".join(f"T{t}" for t in l5),
                     "peringkat_rekomendasi_utama": ", ".join(f"T{t} #{pr[t]}" for t in utama5)})
    sens = pd.DataFrame(rows)
    sens.to_csv(d / "skor_sensitivitas.csv", index=False, encoding="utf-8-sig")

    # ── cetak & rekomendasi ──
    lap = []
    p = lap.append
    p(f"REKOMENDASI {model} | dijalankan {datetime.now():%Y-%m-%d %H:%M} | {len(topik)} topik")
    p(f"Korelasi Spearman SDM vs KUM: {raw['sdm'].corr(raw['kum'], method='spearman'):.3f} "
      f"| SDM vs ukuran topik: {raw['sdm'].corr(raw['n_paper_riset_2021_2025'], method='spearman'):.3f}")
    # bukti untuk h-index (diminta penguji): seberapa besar informasinya tumpang tindih dgn kriteria lain
    hx = raw["h_index"]
    sp = lambda a: hx.corr(raw[a], method="spearman")  # noqa: E731
    p(f"h-INDEX TOPIK (Google Scholar, paper riset 2021-2025): median {hx.median():.0f}, rentang {hx.min():.0f}-"
      f"{hx.max():.0f}, {hx.nunique()} nilai berbeda untuk {len(hx)} topik "
      f"({int(hx.duplicated(keep=False).sum())} topik bernilai sama dengan topik lain)")
    p(f"  Spearman h-index vs: jumlah paper {sp('n_paper_riset_2021_2025'):.3f} | SDM {sp('sdm'):.3f} | "
      f"KUM {sp('kum'):.3f} | sitasi (persentil per tahun) {sp('sitasi'):.3f} | rata-rata tahun terbit "
      f"{sp('rata_tahun_terbit'):.3f} | cakupan sitasi {sp('sitasi_cakupan_pct'):.3f}")
    p("\n10 besar (persentil per kriteria 0-1):")
    p(f"  {'#':>2} {'topik':<48} {'skor':>5}  " + " ".join(f"{k[:5]:>5}" for k in KRIT) + "  MC-pakar MC-bebas  kuadran")
    for t, r in hasil.head(10).iterrows():
        lbl = f"T{t} {r['nama'][:40]}" + (" *" if r["campuran"] == "ya" else "")
        p(f"  {r['peringkat']:>2} {lbl:<48} {r['skor_ahp']:.3f}  " + " ".join(f"{r[f'p_{k}']:5.2f}" for k in KRIT)
          + f"  {r['mc_top5_sekitar_pakar']:7.0%} {r['mc_top5_bobot_bebas']:8.0%}  {r['kuadran']}")
    p("  (* = topik campuran)")
    p(f"\nREKOMENDASI UTAMA ({N_REKOM} teratas bukan campuran):")
    for i, t in enumerate(utama5, 1):
        r = hasil.loc[t]
        p(f"  {i}. T{t} {r['nama']} | peringkat {r['peringkat']} | SDM {int(r['sdm'])} dosen, "
          f"{int(r['n_paper_riset_2021_2025'])} paper | MC pakar {r['mc_top5_sekitar_pakar']:.0%}")
        p(f"     PUI terdekat: {r['pui_terdekat']}")
    camp5 = [t for t in hasil.index[:N_REKOM + 3] if hasil.loc[t, "campuran"] == "ya"
             and hasil.loc[t, "peringkat"] <= hasil.loc[utama5[-1], "peringkat"]]
    insight = hasil[~hasil.index.isin(utama5) & hasil["kuadran"].isin(["Unggulan", "Potensi berkembang"])]
    p(f"\nINSIGHT")
    for t in camp5:
        p(f"  [campuran di 5 besar] T{t} {hasil.loc[t, 'nama']} (peringkat {hasil.loc[t, 'peringkat']})")
    for kd in ("Potensi berkembang", "Unggulan"):
        sub = insight[insight["kuadran"] == kd].sort_values("eksternal_Y", ascending=False)
        p(f"  [{kd}] {len(sub)} topik di luar rekomendasi utama:")
        for t, r in sub.iterrows():
            p(f"     T{t} {r['nama'][:45]} | X {r['internal_X']:.2f} Y {r['eksternal_Y']:.2f} | "
              f"{int(r['n_paper_riset_2021_2025'])} paper, SDM {int(r['sdm'])}"
              + (" | campuran" if r["campuran"] == "ya" else ""))
    p("\nSENSITIVITAS (vs skor utama):")
    for r in sens.itertuples():
        p(f"  {r.varian:<28} Spearman {r.spearman_vs_utama:.3f} | irisan 5 besar {r.irisan_5_besar}/5 | {r._4}")
        p(f"  {'':<28} peringkat rekomendasi utama: {r.peringkat_rekomendasi_utama}")
    teks = "\n".join(lap)
    print(teks)
    (d / "rekomendasi.txt").write_text(teks, encoding="utf-8")
    print(f"\nOutput: {d}\\skor_topik.csv, skor_sensitivitas.csv, skor_montecarlo.csv, rekomendasi.txt")


# ─────────────────────────────────────────────
# BANDING LINTAS EMBEDDING
# ─────────────────────────────────────────────
def banding():
    da, db = tm_mod.dir_hasil("e5q"), tm_mod.dir_hasil("specter2")
    A = baca_csv(da / "skor_topik.csv").set_index("topik")
    B = baca_csv(db / "skor_topik.csv").set_index("topik")
    pas = baca_csv(da / "pasangan_topik.csv")
    for X in (A, B):
        X.index = X.index.astype(int)
        X["skor_ahp"] = X["skor_ahp"].astype(float)
        X["peringkat"] = X["peringkat"].astype(int)
    pas["jaccard"] = pas["jaccard"].astype(float)
    pas["topik_e5"] = pas["topik_e5"].astype(int)
    pas["topik_s2"] = pd.to_numeric(pas["topik_s2"], errors="coerce").astype("Int64")
    print("Spearman skor AHP E5 vs SPECTER2 pada topik berpasangan:")
    for b in (0.4, 0.5, 0.6):
        s = pas[pas["jaccard"] >= b]
        xa = A.loc[s["topik_e5"], "skor_ahp"].to_numpy()
        xb = B.loc[s["topik_s2"], "skor_ahp"].to_numpy()
        rho = pd.Series(xa).corr(pd.Series(xb), method="spearman")
        print(f"  Jaccard >= {b}: n = {len(s)}, Spearman {rho:.3f}" + ("   <- aturan" if b == 0.5 else ""))

    out = A[["nama", "campuran", "skor_ahp", "peringkat"]].copy()
    pp = pas.set_index("topik_e5")
    out["topik_s2"] = pp["topik_s2"].reindex(out.index)
    out["jaccard"] = pp["jaccard"].reindex(out.index)
    out["keterangan_pasangan"] = pp["keterangan"].reindex(out.index)
    sah = out["jaccard"] >= 0.5
    out["peringkat_s2"] = [B.loc[t, "peringkat"] if s else np.nan for t, s in zip(out["topik_s2"], sah)]

    # relasi induk/anak (informasi, tidak mengubah status): semesta sama dgn topic_pair.py (paper non-PkM)
    def anggota(d):
        x = baca_csv(d / "dokumen_topik.csv")
        x = x[~benar(x["pkm"])] if "pkm" in x else x
        return x.set_index("paper_id")["topik"].str.strip()
    ta, tb = anggota(da), anggota(db)
    sem = ta.index.intersection(tb.index)
    ct = pd.crosstab(ta.loc[sem], tb.loc[sem])
    ct = ct.drop(index=["-1", ""], columns=["-1", ""], errors="ignore")
    ct.index, ct.columns = ct.index.astype(int), ct.columns.astype(int)
    ct = ct.loc[ct.index.isin(A.index), ct.columns.isin(B.index)]
    anak, induk, terbaik = {}, {}, {}
    for a in out.index:
        if a not in ct.index:
            continue
        isi_b = ct.loc[a] / ct.sum(axis=0)                     # porsi anggota topik S2 yang berada di topik E5 ini
        isi_a = ct.loc[a] / ct.loc[a].sum()               # porsi anggota topik E5 ini yang berada di topik S2
        mitra = out.loc[a, "topik_s2"] if out.loc[a, "jaccard"] >= 0.5 else None   # pasangan sah tidak diulang
        ak = [b for b in ct.columns if isi_b[b] >= 0.5 and isi_a[b] >= 0.05 and b != mitra]
        ak = sorted(ak, key=lambda b: B.loc[b, "peringkat"])
        anak[a] = " | ".join(f"S2 T{b} #{B.loc[b, 'peringkat']} ({isi_b[b]:.0%} di dalam)" for b in ak)
        terbaik[a] = min((B.loc[b, "peringkat"] for b in ak), default=np.nan)
        ik = [b for b in ct.columns if isi_a[b] >= 0.5 and b != mitra]
        induk[a] = " | ".join(f"S2 T{b} #{B.loc[b, 'peringkat']} ({isi_a[b]:.0%} anggota E5)" for b in ik)
    out["anak_s2"] = pd.Series(anak)
    out["peringkat_terbaik_anak_s2"] = pd.Series(terbaik)
    out["induk_s2"] = pd.Series(induk)
    for b in BATAS_SENS_KOKOH:
        na, nb = math.ceil(b * len(A)), math.ceil(b * len(B))
        atas_a, atas_b = out["peringkat"] <= na, out["peringkat_s2"] <= nb
        out[f"status_{int(b * 100)}"] = np.where(~sah, "tidak dapat dibandingkan 1:1",
                                                 np.where(atas_a & atas_b, "kokoh", "tidak kokoh"))
    out = out.sort_values("peringkat")
    out.to_csv(da / "kekokohan.csv", encoding="utf-8-sig")
    na = math.ceil(KUARTIL_ATAS * len(A))
    print(f"\nKuartil atas E5 (peringkat <= {na}) dan statusnya (batas 10% / 25% / 50%):")
    for t, r in out[out["peringkat"] <= na].iterrows():
        ps2 = "" if pd.isna(r["peringkat_s2"]) else f"S2 T{r['topik_s2']} peringkat {int(r['peringkat_s2'])}"
        sing = lambda s: "tdk 1:1" if s.startswith("tidak dapat") else s  # noqa: E731
        print(f"  {r['peringkat']:>2} T{t} {r['nama'][:40]:<40} | {sing(r['status_10']):<11} "
              f"{sing(r['status_25']):<11} {sing(r['status_50']):<11} | {ps2 or r['keterangan_pasangan']}")
        if isinstance(r["anak_s2"], str) and r["anak_s2"]:
            print(f"       anak SPECTER2: {r['anak_s2']}")
        if isinstance(r["induk_s2"], str) and r["induk_s2"]:
            print(f"       induk SPECTER2: {r['induk_s2']}")
    print("  (status: kokoh / tidak kokoh / tdk 1:1 = tidak dapat dibandingkan satu-satu; anak = topik SPECTER2 yang"
          " >= 50% anggotanya ada di topik E5 ini)")
    print(f"\nOutput: {da}\\kekokohan.csv")


def main():
    if "banding" in sys.argv[1:]:
        banding()
        return
    arg = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    jalankan(arg.get("model", tm_mod.MODEL_FINAL))


if __name__ == "__main__":
    main()