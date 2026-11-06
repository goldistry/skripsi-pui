"""
app/analysis/gambar_bab3.py   (HANYA MEMBACA, tidak mengubah data apa pun)

Membuat GAMBAR (PNG 300 dpi, warna abu-abu, siap tempel ke Word) dan TABEL (satu file Excel, satu sheet per tabel)
untuk Bab 3 Analisis Data. Semua angka dihitung ulang dari corpus_siap_topik.csv dengan aturan yang SAMA dengan
eda_korpus.py, jadi angkanya cocok dengan eda_ringkasan.txt.

Korpus analisis = semua paper KECUALI tipe_dikecualikan, jurnal_mahasiswa, atribusi_dikecualikan (sama dgn EDA).

Output:
  data/review/bab3/gambar/*.png
  data/review/bab3/tabel_bab3.xlsx   (kalau openpyxl tidak ada -> data/review/bab3/tabel/*.csv)

Butuh: pip install pandas numpy matplotlib openpyxl
Jalankan dari folder app:  python analysis/gambar_bab3.py
"""

import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DPI = 300
TAHUN_MIN, TAHUN_MAX = 2021, 2026
# palet abu-abu (gelap -> terang); dipakai untuk semua gambar supaya seragam & tetap terbaca kalau dicetak hitam-putih
ABU = ["#262626", "#5e5e5e", "#969696", "#c8c8c8", "#e8e8e8"]
KATEGORI = ["scopus_q1q2", "scopus_q3q4", "sinta", "tidak_terindeks"]
LABEL_KATEGORI = {"scopus_q1q2": "Scopus Q1–Q2", "scopus_q3q4": "Scopus Q3–Q4", "sinta": "SINTA S1–S6",
                  "tidak_terindeks": "Tidak terindeks"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": DPI,
})


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
DOSEN = BASE_DIR / "data" / "dosen" / "Dosen.csv"
OUT = BASE_DIR / "data" / "review" / "bab3"
OUT_GBR = OUT / "gambar"
OUT_XLSX = OUT / "tabel_bab3.xlsx"


# ─────────────────────────────────────────────
# helper (aturan sama dengan eda_korpus.py)
# ─────────────────────────────────────────────
def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


def norm_unit(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def pisah(s) -> list:
    return [norm_unit(x) for x in re.split(r"[;|]", str(s)) if x.strip()]


def norm_nama(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def singkat(u: str) -> str:
    return re.sub(r"^Program (Studi )?", "", str(u))


def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() else float("nan")


def kategori_indeks(r) -> str:
    q = str(r.get("scopus_tier_akhir", "")).upper()
    s = str(r.get("sinta_tier_historis", "")).upper()
    if re.search(r"Q[12]\b", q):
        return "scopus_q1q2"
    if re.search(r"Q[34]\b", q):
        return "scopus_q3q4"
    if re.search(r"S[1-6]\b", s) or re.search(r"SINTA\s*[1-6]", s):
        return "sinta"
    return "tidak_terindeks"


def kat_bahasa(r) -> str:
    if not str(r.get("abstract", "")).strip():
        return "tanpa_abstrak"
    if is_true(r.get("bilingual_duplicate_abstrak", "")) or str(r.get("category_bahasa", "")) == "Bilingual":
        return "bilingual"
    b = str(r.get("bahasa_abstrak_asli", "")).strip().lower()
    return b if b in ("id", "en") else (f"lain:{b}" if b else "tidak_diketahui")


def n_kata(s) -> int:
    return len(str(s).split())


def simpan(fig, nama: str):
    f = OUT_GBR / f"{nama}.png"
    fig.savefig(f)
    plt.close(fig)
    print(f"  gambar: {f.name}")


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
def muat():
    full = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    dosen = pd.read_csv(DOSEN, dtype=str, keep_default_na=False)
    dosen["Unit"] = dosen["Unit"].map(norm_unit)

    alur = [("Korpus gabungan tiga sumber (setelah deduplikasi)", len(full), "")]
    df = full.copy()
    for kol, ket in [("tipe_dikecualikan", "Dikecualikan: bukan karya penelitian (tipe publikasi)"),
                     ("jurnal_mahasiswa", "Dikecualikan: jurnal tugas akhir mahasiswa"),
                     ("atribusi_dikecualikan", "Dikecualikan: salah atribusi penulis / entri ganda")]:
        if kol in df.columns:
            m = df[kol].map(is_true)
            alur.append((ket, -int(m.sum()), kol))
            df = df[~m].copy()
        else:
            print(f"[!] kolom {kol} tidak ada -> jalankan penandanya dulu (angka akan beda dgn EDA)")
    alur.append(("Korpus analisis", len(df), ""))
    layak = df["layak_topik_final"].map(is_true)
    alur.append(("  - pembentuk topik (abstrak layak)", int(layak.sum()), ""))
    alur.append(("  - hanya ditempel ke topik lewat judul (tanpa abstrak / abstrak rusak)", int((~layak).sum()), ""))

    df = df.reset_index(drop=True)
    df["indeks"] = df.apply(kategori_indeks, axis=1)
    df["daftar_prodi"] = df["prodi"].map(pisah)
    df.loc[df["daftar_prodi"].map(len) == 0, "daftar_prodi"] = \
        [["(prodi kosong)"]] * int((df["daftar_prodi"].map(len) == 0).sum())
    df["bobot"] = 1 / df["daftar_prodi"].map(len)
    df["daftar_dosen"] = df["dosen_cocok"].map(pisah)
    df["tahun_bersih"] = df["tahun"].str.extract(r"(\d{4})")[0]
    df["sumber"] = df["sumber"].str.strip().str.lower()
    df["layak"] = layak.values
    if "bahasa_abstrak_asli" in df.columns:
        df["bahasa_abs"] = df.apply(kat_bahasa, axis=1)
    return full, df, dosen, pd.DataFrame(alur, columns=["tahap", "jumlah_paper", "kolom_penanda"])


# ─────────────────────────────────────────────
# GAMBAR
# ─────────────────────────────────────────────
def g_irisan_sumber(df) -> pd.DataFrame:
    nama = {"openalex": "OpenAlex", "garuda": "Garuda", "scopus": "Scopus",
            "openalex+garuda": "OpenAlex + Garuda", "scopus+openalex": "Scopus + OpenAlex",
            "scopus+garuda": "Scopus + Garuda", "scopus+openalex+garuda": "Scopus + Openalex + Garuda"}
    vc = df["sumber"].value_counts()
    t = pd.DataFrame({"kombinasi_sumber": [nama.get(k, k) for k in vc.index], "kode": vc.index,
                      "jumlah_paper": vc.values})
    t["persen"] = (100 * t["jumlah_paper"] / len(df)).round(1)
    t = t.sort_values("jumlah_paper")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    warna = [ABU[1] if "+" in k else ABU[3] for k in t["kode"]]
    ax.barh(t["kombinasi_sumber"], t["jumlah_paper"], color=warna, edgecolor=ABU[0], linewidth=0.5)
    for y, (v, p) in enumerate(zip(t["jumlah_paper"], t["persen"])):
        ax.text(v + 8, y, f"{v} ({p:.1f}%)", va="center", fontsize=8)
    ax.set_xlabel("Jumlah paper")
    ax.set_xlim(0, t["jumlah_paper"].max() * 1.25)
    tot = {s: int(df["sumber"].str.contains(s).sum()) for s in ("openalex", "garuda", "scopus")}
    ax.set_title("Asal Sumber Paper pada Korpus Analisis\n"
                 f"(total per sumber: OpenAlex {tot['openalex']}, Garuda {tot['garuda']}, Scopus {tot['scopus']}; "
                 f"n = {len(df)})", fontsize=9)
    simpan(fig, "irisan_sumber")
    return t.sort_values("jumlah_paper", ascending=False)


def g_paper_per_tahun(df) -> pd.DataFrame:
    th = pd.crosstab(df["tahun_bersih"], df["indeks"]).reindex(columns=KATEGORI, fill_value=0)
    th = th.loc[[str(y) for y in range(TAHUN_MIN, TAHUN_MAX + 1) if str(y) in th.index]]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bawah = np.zeros(len(th))
    for k, w in zip(KATEGORI, ABU[:4]):
        ax.bar(th.index, th[k], bottom=bawah, color=w, edgecolor=ABU[0], linewidth=0.5, label=LABEL_KATEGORI[k])
        bawah += th[k].values
    for x, v in zip(th.index, bawah):
        ax.text(x, v + 5, str(int(v)), ha="center", fontsize=8)
    ax.set_xlabel("Tahun terbit")
    ax.set_ylabel("Jumlah paper")
    ax.set_title("Jumlah Paper per Tahun Menurut Kategori Indeks\n(2026: data sampai Sept)", fontsize=9)
    ax.legend(ncol=2, frameon=False, loc="upper left")
    ax.set_ylim(0, bawah.max() * 1.25)
    simpan(fig, "paper_per_tahun_indeks")
    out = th.copy()
    out["total"] = out.sum(axis=1)
    return out.rename(columns=LABEL_KATEGORI).reset_index().rename(columns={"tahun_bersih": "tahun"})


def tabel_prodi(df, dosen) -> pd.DataFrame:
    ex = df.explode("daftar_prodi").rename(columns={"daftar_prodi": "unit"})
    g = ex.groupby("unit")
    tab = pd.DataFrame({"n_paper_penuh": g.size(), "n_paper_pecahan": g["bobot"].sum().round(1),
                        "n_layak_topik": g["layak"].sum()})
    for k in KATEGORI:
        tab[k] = ex[ex["indeks"] == k].groupby("unit").size()
    tab["hanya_garuda"] = ex[ex["sumber"] == "garuda"].groupby("unit").size()
    tab = tab.join(dosen.groupby("Unit").size().rename("n_dosen"), how="outer")
    punya = {norm_nama(n) for ds in df["daftar_dosen"] for n in ds}
    dosen = dosen.assign(punya=dosen["Nama"].map(norm_nama).isin(punya))
    tab = tab.join(dosen.groupby("Unit")["punya"].sum().rename("n_dosen_berpublikasi"), how="left").fillna(0)
    tot_p, tot_d = len(df), tab["n_dosen"].sum()
    tab["pct_korpus"] = (100 * tab["n_paper_pecahan"] / tot_p).round(1)
    tab["pct_dosen"] = (100 * tab["n_dosen"] / tot_d).round(1)
    tab["rasio_representasi"] = np.where(tab["pct_dosen"] > 0, (tab["pct_korpus"] / tab["pct_dosen"]).round(2),
                                         np.nan)
    tab["paper_per_dosen"] = np.where(tab["n_dosen"] > 0, (tab["n_paper_pecahan"] / tab["n_dosen"]).round(2), np.nan)
    tab["pct_terindeks"] = np.where(tab["n_paper_penuh"] > 0,
                                    (100 * (1 - tab["tidak_terindeks"] / tab["n_paper_penuh"])).round(1), np.nan)
    tab["pct_hanya_garuda"] = np.where(tab["n_paper_penuh"] > 0,
                                       (100 * tab["hanya_garuda"] / tab["n_paper_penuh"]).round(1), np.nan)
    tab = tab[tab["n_paper_penuh"] > 0].sort_values("n_paper_pecahan", ascending=False)
    tab.index = [singkat(u) for u in tab.index]
    tab.index.name = "prodi"
    for c in ["n_paper_penuh", "n_layak_topik", "n_dosen", "n_dosen_berpublikasi", "hanya_garuda"] + KATEGORI:
        tab[c] = tab[c].astype(int)
    return tab


def g_paper_per_prodi(tab):
    t = tab.sort_values("n_paper_pecahan")
    fig, ax = plt.subplots(figsize=(6.3, 7.2))
    warna = [ABU[0] if r >= 1.5 else (ABU[3] if r <= 0.5 else ABU[2]) for r in t["rasio_representasi"].fillna(1)]
    ax.barh(t.index, t["n_paper_pecahan"], color=warna, edgecolor=ABU[0], linewidth=0.4)
    for y, (v, r, nd) in enumerate(zip(t["n_paper_pecahan"], t["rasio_representasi"], t["n_dosen"])):
        ax.text(v + 2, y, f"{v:.0f}  (rasio {r:.2f}; {nd} dosen)", va="center", fontsize=7)
    ax.set_xlabel("Jumlah paper (hitung pecahan: paper lintas prodi dibagi rata)")
    ax.set_xlim(0, t["n_paper_pecahan"].max() * 1.45)
    ax.tick_params(axis="y", labelsize=7.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=ABU[0], label="rasio ≥ 1,5 (porsi paper jauh di atas porsi dosen)"),
                       Patch(facecolor=ABU[2], label="0,5 < rasio < 1,5"),
                       Patch(facecolor=ABU[3], edgecolor=ABU[0], label="rasio ≤ 0,5 (porsi paper jauh di bawah)")],
              frameon=False, loc="lower right", fontsize=7)
    ax.set_title("Jumlah Paper per Program Studi dan Rasio Representasi\n"
                 "(rasio = porsi paper prodi ÷ porsi dosen prodi)", fontsize=9)
    simpan(fig, "paper_per_prodi")


def g_lorenz(df, dosen) -> pd.DataFrame:
    cnt = Counter(norm_nama(n) for ds in df["daftar_dosen"] for n in ds)
    n = dosen["Nama"].map(lambda x: cnt.get(norm_nama(x), 0)).to_numpy()
    x = np.sort(n)
    kum = np.concatenate([[0], np.cumsum(x) / x.sum()])
    pop = np.linspace(0, 1, len(kum))
    g = gini(n)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], color=ABU[2], linestyle="--", linewidth=1, label="Pemerataan sempurna")
    ax.plot(pop, kum, color=ABU[0], linewidth=1.6, label=f"Kurva Lorenz (Gini = {g:.3f})")
    ax.fill_between(pop, kum, pop, color=ABU[4])
    ax.set_xlabel("Proporsi kumulatif dosen (urut paper paling sedikit)")
    ax.set_ylabel("Proporsi kumulatif kredit kepenulisan")
    ax.set_title(f"Ketimpangan Jumlah Paper Antar Dosen (n = {len(n)} dosen)", fontsize=9)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    simpan(fig, "lorenz_paper_dosen")
    ada = n[n > 0]
    return pd.DataFrame([
        ("Jumlah dosen di Dosen.csv", len(n)), ("Dosen tanpa paper di korpus", int((n == 0).sum())),
        ("Dosen dengan paper", len(ada)), ("Rata-rata paper per dosen (yang punya paper)", round(ada.mean(), 1)),
        ("Median", float(np.median(ada))), ("Persentil ke-90", float(np.percentile(ada, 90))),
        ("Maksimum", int(ada.max())), ("Koefisien Gini (semua dosen)", round(g, 3)),
        ("Porsi kredit 10 dosen terproduktif (%)", round(100 * np.sort(n)[-10:].sum() / n.sum(), 1)),
    ], columns=["statistik", "nilai"])


def g_heatmap_prodi_indeks(tab):
    t = tab[KATEGORI].div(tab["n_paper_penuh"], axis=0).mul(100)
    t = t.loc[tab.sort_values("n_paper_pecahan", ascending=False).index]
    t = t[tab.loc[t.index, "n_paper_penuh"] >= 10]           # prodi < 10 paper: persentase tidak stabil
    fig, ax = plt.subplots(figsize=(5.6, 7.0))
    im = ax.imshow(t.values, cmap="Greys", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(KATEGORI)))
    ax.set_xticklabels([LABEL_KATEGORI[k] for k in KATEGORI], rotation=20, ha="right")
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{u} (n={tab.loc[u, 'n_paper_penuh']})" for u in t.index], fontsize=7.5)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="% paper prodi")
    ax.set_title("Komposisi Kategori Indeks per Program Studi (% baris)\n(prodi dengan ≥ 10 paper)", fontsize=9)
    ax.spines[:].set_visible(False)
    simpan(fig, "heatmap_prodi_indeks")


def g_hanya_garuda(tab):
    t = tab[tab["n_paper_penuh"] >= 10].sort_values("pct_hanya_garuda")
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    ax.barh(t.index, t["pct_hanya_garuda"], color=ABU[2], edgecolor=ABU[0], linewidth=0.4)
    for y, (v, n) in enumerate(zip(t["pct_hanya_garuda"], t["hanya_garuda"])):
        ax.text(v + 0.3, y, f"{v:.0f}% ({n})", va="center", fontsize=7)
    ax.set_xlabel("% paper prodi yang HANYA ada di Garuda (tanpa verifikasi afiliasi & tanpa data sitasi)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlim(0, max(t["pct_hanya_garuda"].max() * 1.3, 5))
    ax.set_title("Ketergantungan Program Studi pada Sumber Garuda\n(prodi dengan ≥ 10 paper)", fontsize=9)
    simpan(fig, "hanya_garuda_per_prodi")


def g_bahasa(df) -> pd.DataFrame:
    ab = df["bahasa_abs"].value_counts()
    ju = df["bahasa_judul_asli"].replace("", "tidak_diproses").str.lower().value_counts() \
        if "bahasa_judul_asli" in df.columns else pd.Series(dtype=int)
    urut = ["en", "id", "bilingual", "tanpa_abstrak"]
    lab = {"en": "Inggris", "id": "Indonesia", "bilingual": "Bilingual", "tanpa_abstrak": "Tanpa abstrak",
           "lainnya": "Lainnya"}
    a = [int(ab.get(k, 0)) for k in urut] + [int(ab.drop(urut, errors="ignore").sum())]
    j = [int(ju.get("en", 0)), int(ju.get("id", 0)), 0, 0, int(ju.drop(["en", "id"], errors="ignore").sum())]
    kat = [lab[k] for k in urut] + ["Lainnya"]
    x = np.arange(len(kat))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(x - 0.2, j, 0.4, color=ABU[3], edgecolor=ABU[0], linewidth=0.5, label="Judul")
    ax.bar(x + 0.2, a, 0.4, color=ABU[1], edgecolor=ABU[0], linewidth=0.5, label="Abstrak")
    for xi, v in zip(x - 0.2, j):
        if v:
            ax.text(xi, v + 15, str(v), ha="center", fontsize=7)
    for xi, v in zip(x + 0.2, a):
        if v:
            ax.text(xi, v + 15, str(v), ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(kat)
    ax.set_ylabel("Jumlah paper")
    ax.set_ylim(0, max(a + j) * 1.15)
    ax.legend(frameon=False)
    ax.set_title(f"Bahasa Asli Judul dan Abstrak Sebelum Translasi (n = {len(df)})\n"
                 "'Lainnya' pada judul = Mandarin & paper yang tidak dideteksi (tanpa abstrak)", fontsize=9)
    simpan(fig, "bahasa_asli")
    return pd.DataFrame({"kategori": kat, "judul": j, "abstrak": a})


def g_panjang_abstrak(df) -> pd.DataFrame:
    d = df[df["layak"]]
    sebelum = d["abstract"].map(n_kata)
    sesudah = d["abstract_en_bersih"].map(n_kata) if "abstract_en_bersih" in d.columns else None
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.arange(0, 525, 25)
    ax.hist(sebelum.clip(upper=500), bins=bins, histtype="step", color=ABU[2], linewidth=1.4,
            label=f"Abstrak asli (median {sebelum.median():.0f} kata)")
    if sesudah is not None:
        ax.hist(sesudah.clip(upper=500), bins=bins, histtype="stepfilled", color=ABU[4], edgecolor=ABU[0],
                linewidth=1, label=f"Abstrak bahasa Inggris bersih (median {sesudah.median():.0f} kata)")
        ax.axvline(350, color=ABU[1], linestyle=":", linewidth=1)
        ax.text(355, ax.get_ylim()[1] * 0.85, "≈ batas 512 token\nSPECTER2", fontsize=7, color=ABU[1])
    ax.set_xlabel("Jumlah kata (nilai > 500 digabung di 500)")
    ax.set_ylabel("Jumlah paper")
    ax.legend(frameon=False)
    ax.set_title(f"Panjang Abstrak Paper Pembentuk Topik (n = {len(d)})", fontsize=9)
    simpan(fig, "panjang_abstrak")
    rows = [("abstrak asli", sebelum)] + ([("abstrak bersih (input embedding)", sesudah)] if sesudah is not None else [])
    return pd.DataFrame([{"teks": n, "n": len(s), "min": int(s.min()), "p5": int(np.percentile(s, 5)),
                          "p25": int(np.percentile(s, 25)), "median": int(s.median()),
                          "p75": int(np.percentile(s, 75)), "p95": int(np.percentile(s, 95)), "maks": int(s.max()),
                          "kurang_dari_50_kata": int((s < 50).sum()), "lebih_dari_350_kata": int((s > 350).sum())}
                         for n, s in rows])


def g_kolaborasi(df) -> pd.DataFrame:
    pas = Counter()
    for ps in df["daftar_prodi"]:
        for a, b in combinations(sorted(set(ps)), 2):
            pas[(singkat(a), singkat(b))] += 1
    t = pd.DataFrame([{"pasangan": f"{a} + {b}", "n_paper": c} for (a, b), c in pas.most_common(12)])
    nprodi = df["daftar_prodi"].map(len)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    tt = t.iloc[::-1]
    ax.barh(tt["pasangan"], tt["n_paper"], color=ABU[2], edgecolor=ABU[0], linewidth=0.4)
    for y, v in enumerate(tt["n_paper"]):
        ax.text(v + 0.5, y, str(v), va="center", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlabel("Jumlah paper yang ditulis bersama")
    ax.set_title(f"Pasangan Program Studi yang Paling Sering Berkolaborasi\n(paper 1 prodi: {int((nprodi == 1).sum())}"
                 f" | 2 prodi: {int((nprodi == 2).sum())} | ≥ 3 prodi: {int((nprodi >= 3).sum())})", fontsize=9)
    simpan(fig, "kolaborasi_prodi")
    return t


def g_sitasi(df) -> pd.DataFrame:
    kol = next((c for c in df.columns if re.search(r"kutip|cited|citation", c, re.I)), None)
    if not kol:
        print("  [i] kolom sitasi tidak ada -> gambar sitasi dilewati")
        return pd.DataFrame()
    s = pd.to_numeric(df[kol], errors="coerce").mask(df["sumber"] == "garuda")
    bins = [("tidak tersedia", s.isna()), ("0", s == 0), ("1–2", s.between(1, 2)), ("3–5", s.between(3, 5)),
            ("6–10", s.between(6, 10)), ("> 10", s > 10)]
    t = pd.DataFrame([(n, int(m.sum())) for n, m in bins], columns=["jumlah_sitasi", "jumlah_paper"])
    t["persen"] = (100 * t["jumlah_paper"] / len(df)).round(1)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    warna = [ABU[4]] + [ABU[2]] * (len(t) - 1)
    ax.bar(t["jumlah_sitasi"], t["jumlah_paper"], color=warna, edgecolor=ABU[0], linewidth=0.5)
    for x, (v, p) in enumerate(zip(t["jumlah_paper"], t["persen"])):
        ax.text(x, v + 10, f"{v}\n({p:.0f}%)", ha="center", fontsize=7)
    ax.set_ylim(0, t["jumlah_paper"].max() * 1.25)
    ax.set_ylabel("Jumlah paper")
    ax.set_xlabel(f"Jumlah sitasi ({kol}, OpenAlex/Scopus)")
    ax.set_title("Sebaran Sitasi Paper\n('tidak tersedia' = paper hanya-Garuda, Garuda tidak menyediakan sitasi)",
                 fontsize=9)
    simpan(fig, "sebaran_sitasi")
    per = df.assign(_s=s).groupby("sumber")["_s"].agg(
        n="size", tidak_tersedia=lambda x: int(x.isna().sum()), nol=lambda x: int((x == 0).sum()),
        lebih_dari_0=lambda x: int((x > 0).sum()), median=lambda x: x.median()).reset_index()
    return t, per


# ─────────────────────────────────────────────
# TABEL TANPA GAMBAR
# ─────────────────────────────────────────────
def t_indeks(df) -> pd.DataFrame:
    vc = df["indeks"].value_counts().reindex(KATEGORI, fill_value=0)
    t = pd.DataFrame({"kategori": [LABEL_KATEGORI[k] for k in KATEGORI], "jumlah_paper": vc.values})
    t["persen"] = (100 * t["jumlah_paper"] / len(df)).round(1)
    return pd.concat([t, pd.DataFrame([{"kategori": "Total", "jumlah_paper": len(df), "persen": 100.0}])])


def t_tipe(full) -> pd.DataFrame:
    kol = "tipe_norm" if "tipe_norm" in full.columns else "tipe_publikasi"
    t = full.groupby(kol).agg(jumlah_paper=("paper_id", "size")).reset_index().rename(columns={kol: "tipe"})
    if "tipe_dikecualikan" in full.columns:
        ex = full[full["tipe_dikecualikan"].map(is_true)]
        t["dikecualikan"] = t["tipe"].map(ex[kol].value_counts()).fillna(0).astype(int)
    if "tipe_alasan" in full.columns:
        als = full[full["tipe_alasan"].str.strip() != ""].groupby(kol)["tipe_alasan"].first()
        t["alasan"] = t["tipe"].map(als).fillna("")
    return t.sort_values("jumlah_paper", ascending=False)


def t_label_tipe_asli(full) -> pd.DataFrame:
    if "tipe_norm" not in full.columns:
        return pd.DataFrame()
    return full.groupby(["tipe_publikasi", "tipe_norm"]).size().rename("jumlah_paper").reset_index() \
        .sort_values("jumlah_paper", ascending=False)


KETERANGAN = {
    "paper_id": "ID unik paper (W... = OpenAlex, angka = Scopus EID, GRD_... = Garuda); kunci penghubung antar file",
    "judul": "Judul asli publikasi (bahasa asli)",
    "abstract": "Abstrak asli (bahasa asli, sebelum translasi dan cleaning)",
    "title_en": "Judul dalam bahasa Inggris (hasil translasi bila judul asli bukan bahasa Inggris)",
    "abstract_en_bersih": "Abstrak bahasa Inggris setelah cleaning; input embedding SPECTER2",
    "teks_topik": "Teks gabungan untuk label topik (c-TF-IDF)",
    "tahun": "Tahun terbit (prioritas Scopus > OpenAlex > Garuda)",
    "jurnal": "Nama jurnal / prosiding / buku",
    "issn_l": "ISSN-L (dari OpenAlex)", "issn_all": "Semua ISSN yang diketahui dari ketiga sumber",
    "penerbit": "Nama penerbit", "doi": "DOI (dinormalisasi; dikosongkan bila terbukti bukan DOI artikel)",
    "tipe_publikasi": "Label tipe publikasi asli dari sumber", "tipe_norm": "Tipe publikasi setelah penyeragaman",
    "sumber": "Sumber tempat paper ditemukan (openalex / garuda / scopus, digabung dengan '+')",
    "dosen_cocok": "Dosen aktif UKP yang menjadi penulis (hasil pencocokan nama, dipisah ';')",
    "penulis_cocok": "Nama penulis di sumber yang cocok dengan dosen", "cocok_via": "Aturan pencocokan yang dipakai",
    "prodi": "Program studi dosen penulis (dari Dosen.csv, dipisah ';')", "n_prodi": "Jumlah prodi penulis",
    "total_kutipan": "Jumlah sitasi menurut OpenAlex/Scopus (tidak tersedia untuk paper hanya-Garuda)",
    "scopus_tier_akhir": "Kuartil Scopus (CiteScore tahun terbit; kuartil terbaik antar bidang) atau Unranked",
    "sinta_tier_historis": "Peringkat SINTA jurnal pada tahun terbit (S1–S6) atau Unranked",
    "sinta_sumber": "Asal tier SINTA (garuda / sinta_lookup / garuda_dikoreksi)",
    "sinta_ragu": "True bila tier SINTA tidak dapat dipastikan (dianggap tidak terakreditasi)",
    "jurnal_internal_petra": "True bila terbit di jurnal milik UK Petra",
    "jurnal_mahasiswa": "True bila terbit di jurnal tugas akhir mahasiswa (dikecualikan dari analisis)",
    "tipe_dikecualikan": "True bila bukan karya penelitian (erratum, peer-review, dataset, dll.)",
    "atribusi_dikecualikan": "True bila tidak tersisa dosen UKP setelah koreksi homonim, atau entri ganda",
    "layak_topik": "True bila punya abstrak (dipakai deteksi bahasa dan translasi penuh)",
    "layak_topik_final": "True bila abstrak layak membentuk topik (bukan halaman web/sitasi/boilerplate)",
    "bahasa_judul_asli": "Bahasa asli judul (Gemini): en / id / lainnya",
    "bahasa_abstrak_asli": "Bahasa asli abstrak (Gemini): en / id / lainnya",
    "bilingual_duplicate_abstrak": "True bila abstrak memuat versi dua bahasa",
    "translate_status": "Status translasi (success / success_judul / tidak_diproses)",
    "abstrak_rusak": "Jenis kerusakan abstrak bila ada (halaman web, string sitasi, dll.)",
}


def t_kamus(full) -> pd.DataFrame:
    rows = []
    for c in KETERANGAN:
        if c not in full.columns:
            continue
        v = full[c].astype(str)
        isi = v[v.str.strip() != ""]
        if isi.str.lower().isin(["true", "false"]).all() and len(isi):
            tipe = "boolean"
        elif len(isi) and pd.to_numeric(isi, errors="coerce").notna().all():
            tipe = "numerik"
        else:
            tipe = "teks"
        contoh = isi.iloc[0][:60] + ("…" if len(isi) and len(isi.iloc[0]) > 60 else "") if len(isi) else ""
        rows.append({"kolom": c, "tipe": tipe, "terisi": f"{len(isi)}/{len(full)}", "contoh": contoh,
                     "keterangan": KETERANGAN[c]})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
def main():
    OUT_GBR.mkdir(parents=True, exist_ok=True)
    full, df, dosen, alur = muat()
    print(f"Korpus: {len(full)} | korpus analisis: {len(df)} (harus sama dgn 'Paper dianalisis' di eda_ringkasan.txt)")

    tabel = {"alur_jumlah_paper": alur}
    tabel["sumber_kombinasi"] = g_irisan_sumber(df)
    tabel["paper_per_tahun"] = g_paper_per_tahun(df)
    tabel["kategori_indeks"] = t_indeks(df)
    tp = tabel_prodi(df, dosen)
    tabel["per_prodi"] = tp.reset_index()
    g_paper_per_prodi(tp)
    tabel["statistik_dosen"] = g_lorenz(df, dosen)
    g_heatmap_prodi_indeks(tp)
    g_hanya_garuda(tp)
    if "bahasa_abs" in df.columns:
        tabel["bahasa_asli"] = g_bahasa(df)
    tabel["panjang_abstrak"] = g_panjang_abstrak(df)
    tabel["kolaborasi_prodi"] = g_kolaborasi(df)
    sit = g_sitasi(df)
    if isinstance(sit, tuple):
        tabel["sitasi_sebaran"], tabel["sitasi_per_sumber"] = sit
    tabel["tipe_publikasi"] = t_tipe(full)
    tabel["label_tipe_asli"] = t_label_tipe_asli(full)
    tabel["kamus_data"] = t_kamus(full)

    try:
        import openpyxl  # noqa: F401
        with pd.ExcelWriter(OUT_XLSX) as w:
            for nama, t in tabel.items():
                if len(t):
                    t.to_excel(w, sheet_name=nama[:31], index=False)
        print(f"\nTabel: {OUT_XLSX}  ({len(tabel)} sheet)")
    except ImportError:
        d = OUT / "tabel"
        d.mkdir(parents=True, exist_ok=True)
        for nama, t in tabel.items():
            t.to_csv(d / f"{nama}.csv", index=False, encoding="utf-8-sig")
        print(f"\n[i] openpyxl tidak ada -> tabel disimpan sebagai CSV di {d}")
    print(f"Gambar: {OUT_GBR}")
    print("\nCek cepat (bandingkan dgn eda_ringkasan.txt):")
    print(alur.to_string(index=False))


if __name__ == "__main__":
    main()