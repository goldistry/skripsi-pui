"""
app/analysis/image_bab3.py   (HANYA MEMBACA, tidak mengubah data apa pun)
v1.5 (13 Nov 2026): istilah "rumpun" di tabel diganti "kelompok prodi" (sheet kelompok_prodi);
  gambar dibuat "terbaca dalam 5 detik" (pesan utama ditulis langsung di gambar)
  - panjang abstrak: satu histogram (abstrak bersih), garis median dan batas token berlabel
  - paper per prodi: batang = rasio representasi, garis di 1, jumlah paper & dosen di label
  - Lorenz: anotasi porsi kredit 20% dosen terproduktif dan 50% dosen terbawah; legenda bahasa awam
  - bahasa: persen di atas batang; 1 abstrak "tidak_diproses" masuk "tidak dideteksi", bukan "bahasa lain"
  - paper per tahun: "2026 (s.d. Sept.)" di sumbu; heatmap: "tiap baris = 100%"; hanya-Garuda: "(n paper)"
v1.4 (13 Nov 2026): tampilan siap cetak hitam-putih
  - desimal koma dan pemisah ribuan titik (EYD)
  - arsiran (hatch) agar kategori tetap terbedakan saat dicetak hitam-putih (pedoman 2.7 b)
  - "OpenAlex", "Finance and Investment"
  - heatmap diurutkan menurut n yang tertulis di label
  - bahasa judul: judul yang tidak dideteksi dipisah dari "Lainnya"
  - panjang abstrak: hanya paper RISET pembentuk topik (tanpa PkM); label "batas 512 token model embedding"
  - kamus data: kolom PkM ditambahkan, "input embedding" tanpa nama model
v1.3 (12 Nov 2026): kolaborasi per RUMPUN prodi; alur memisahkan riset & PkM; gambar TANPA judul

Membuat GAMBAR (PNG 300 dpi, abu-abu, siap tempel ke Word) dan TABEL (satu file Excel, satu sheet per tabel)
untuk Bab 3 Analisis Data. Semua angka dihitung ulang dari corpus_siap_topik.csv dengan aturan yang SAMA dengan
eda_korpus.py, jadi angkanya cocok dengan eda_ringkasan.txt.

Korpus analisis = semua paper KECUALI tipe_dikecualikan, jurnal_mahasiswa, atribusi_dikecualikan (sama dgn EDA).

Output:
  data/review/bab3/gambar/*.png
  data/review/bab3/tabel_bab3.xlsx   (kalau openpyxl tidak ada -> data/review/bab3/tabel/*.csv)

Butuh: pip install pandas numpy matplotlib openpyxl
Jalankan dari folder app:  python analysis/image_bab3.py   (atau dari folder analysis: python image_bab3.py)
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
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

DPI = 300
JUDUL = False   # False = gambar tanpa judul (judul ditulis di caption Word)
TAHUN_MIN, TAHUN_MAX = 2021, 2026
ABU = ["#262626", "#5e5e5e", "#969696", "#c8c8c8", "#e8e8e8"]
GARIS = ABU[0]
KATEGORI = ["scopus_q1q2", "scopus_q3q4", "sinta", "tidak_terindeks"]
LABEL_KATEGORI = {"scopus_q1q2": "Scopus Q1–Q2", "scopus_q3q4": "Scopus Q3–Q4", "sinta": "SINTA S1–S6",
                  "tidak_terindeks": "Tidak terindeks"}
GAYA_KATEGORI = {"scopus_q1q2": (ABU[0], None), "scopus_q3q4": (ABU[1], "xx"), "sinta": (ABU[2], "//"),
                 "tidak_terindeks": (ABU[4], "..")}
MIN_PAPER = 10   # prodi dengan < 10 paper tidak ditampilkan pada heatmap dan hanya-Garuda

# Rumpun prodi untuk KOLABORASI (sama dengan app/criteria/recommendation_report.py).
RUMPUN = {**{u: "Manajemen" for u in ("Business Management", "Finance And Investment", "Branding and Digital Marketing",
                                      "International Business Management", "Hotel Management", "Creative Tourism",
                                      "Magister Manajemen", "Doktor Ilmu Manajemen")},
          **{u: "Akuntansi" for u in ("Business Accounting", "Tax Accounting", "International Business Accounting")},
          "Magister Teknik Industri": "Teknik Industri", "Sastra Inggris": "Sastra", "Magister Sastra": "Sastra"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": DPI,
    "hatch.linewidth": 0.6,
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


def label_prodi(u: str) -> str:
    """Nama untuk tampilan (gambar dan tabel). Pemetaan rumpun tetap memakai nama asli Dosen.csv."""
    return singkat(u).replace("Finance And Investment", "Finance and Investment")


def rumpun(u: str) -> str:
    s = singkat(norm_unit(u))
    return RUMPUN.get(s, s)


def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() else float("nan")


def koma(x, d=1) -> str:
    """Angka gaya Indonesia: 1.234,5"""
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def ribuan(x) -> str:
    return f"{int(round(x)):,}".replace(",", ".")


FMT_RIBUAN = FuncFormatter(lambda v, _: ribuan(v))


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
    for ax in fig.axes:
        if not JUDUL:
            ax.set_title("")
        if ax.get_ylabel() == "Jumlah paper":
            ax.yaxis.set_major_formatter(FMT_RIBUAN)
        if ax.get_xlabel() == "Jumlah paper":
            ax.xaxis.set_major_formatter(FMT_RIBUAN)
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
    pkm = df["pkm"].map(is_true) if "pkm" in df.columns else pd.Series(False, index=df.index)
    if pkm.any():
        alur.append(("  Paper riset", int((~pkm).sum()), "pkm"))
        alur.append(("    - pembentuk topik (abstrak layak)", int((layak & ~pkm).sum()), ""))
        alur.append(("    - hanya ditempel ke topik lewat judul (tanpa abstrak / abstrak rusak)",
                     int((~layak & ~pkm).sum()), ""))
        alur.append(("  Artikel PkM (tidak membentuk topik; ditempel bila cukup mirip)", int(pkm.sum()), "pkm"))
    else:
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
    df["is_pkm"] = pkm.values
    if "bahasa_abstrak_asli" in df.columns:
        df["bahasa_abs"] = df.apply(kat_bahasa, axis=1)
    return full, df, dosen, pd.DataFrame(alur, columns=["tahap", "jumlah_paper", "kolom_penanda"])


# ─────────────────────────────────────────────
# GAMBAR
# ─────────────────────────────────────────────
def g_irisan_sumber(df) -> pd.DataFrame:
    nama = {"openalex": "OpenAlex", "garuda": "Garuda", "scopus": "Scopus",
            "openalex+garuda": "OpenAlex + Garuda", "scopus+openalex": "Scopus + OpenAlex",
            "scopus+garuda": "Scopus + Garuda", "scopus+openalex+garuda": "Scopus + OpenAlex + Garuda"}
    vc = df["sumber"].value_counts()
    t = pd.DataFrame({"kombinasi_sumber": [nama.get(k, k) for k in vc.index], "kode": vc.index,
                      "jumlah_paper": vc.values})
    t["persen"] = (100 * t["jumlah_paper"] / len(df)).round(1)
    t = t.sort_values("jumlah_paper").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    for y, r in t.iterrows():
        multi = "+" in r.kode
        ax.barh(y, r.jumlah_paper, color=ABU[1] if multi else ABU[3], edgecolor=GARIS, linewidth=0.5,
                hatch="//" if multi else None)
        ax.text(r.jumlah_paper + 8, y, f"{ribuan(r.jumlah_paper)} ({koma(r.persen)}%)", va="center", fontsize=8)
    ax.set_yticks(range(len(t)), t["kombinasi_sumber"])
    ax.set_xlabel("Jumlah paper")
    ax.set_xlim(0, t["jumlah_paper"].max() * 1.25)
    ax.legend(handles=[Patch(facecolor=ABU[1], edgecolor=GARIS, hatch="//", label="Ditemukan di lebih dari satu sumber"),
                       Patch(facecolor=ABU[3], edgecolor=GARIS, label="Hanya di satu sumber")],
              frameon=False, loc="lower right")
    simpan(fig, "irisan_sumber")
    return t.sort_values("jumlah_paper", ascending=False)


def g_paper_per_tahun(df) -> pd.DataFrame:
    th = pd.crosstab(df["tahun_bersih"], df["indeks"]).reindex(columns=KATEGORI, fill_value=0)
    th = th.loc[[str(y) for y in range(TAHUN_MIN, TAHUN_MAX + 1) if str(y) in th.index]]
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    bawah = np.zeros(len(th))
    for k in KATEGORI:
        w, h = GAYA_KATEGORI[k]
        ax.bar(th.index, th[k], bottom=bawah, color=w, edgecolor=GARIS, linewidth=0.5, hatch=h,
               label=LABEL_KATEGORI[k])
        bawah += th[k].values
    for x, v in zip(th.index, bawah):
        ax.text(x, v + 6, ribuan(v), ha="center", fontsize=8)
    # v1.5: tahun berjalan ditandai langsung di sumbu, bukan hanya di label sumbu
    ax.set_xticks(range(len(th)), [f"{y}\n(s.d. Sept.)" if y == str(TAHUN_MAX) else y for y in th.index])
    ax.set_xlabel("Tahun terbit")
    ax.set_ylabel("Jumlah paper")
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
    tab.index = [label_prodi(u) for u in tab.index]
    tab.index.name = "prodi"
    for c in ["n_paper_penuh", "n_layak_topik", "n_dosen", "n_dosen_berpublikasi", "hanya_garuda"] + KATEGORI:
        tab[c] = tab[c].astype(int)
    return tab


def g_paper_per_prodi(tab):
    """v1.5: batang = rasio representasi (pesan utama gambar), garis di 1 = porsi paper sama dengan porsi dosen."""
    t = tab.dropna(subset=["rasio_representasi"]).sort_values("rasio_representasi")
    fig, ax = plt.subplots(figsize=(6.6, 7.6))
    for y, (u, r) in enumerate(t.iterrows()):
        rasio = r.rasio_representasi
        w, h = (ABU[0], None) if rasio >= 1.5 else ((ABU[4], "//") if rasio <= 0.5 else (ABU[2], None))
        ax.barh(y, rasio, color=w, edgecolor=GARIS, linewidth=0.5, hatch=h)
        ax.text(rasio + 0.04, y, f"{koma(rasio, 2)}  ({ribuan(r.n_paper_pecahan)} paper, {int(r.n_dosen)} dosen)",
                va="center", fontsize=7, zorder=3, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.axvline(1, color=ABU[0], linestyle="--", linewidth=0.9, zorder=1)
    ax.text(1.05, len(t) - 0.3, "garis = porsi paper sama dengan porsi dosen", fontsize=7, ha="left", va="bottom")
    ax.set_yticks(range(len(t)), t.index, fontsize=8)
    ax.set_ylim(-0.7, len(t) + 0.6)
    ax.set_xlabel("Rasio representasi = porsi paper prodi ÷ porsi dosen prodi")
    ax.set_xlim(0, t["rasio_representasi"].max() * 1.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: koma(v, 0) if v == int(v) else koma(v, 1)))
    ax.legend(handles=[Patch(facecolor=ABU[0], edgecolor=GARIS, label="≥ 1,5"),
                       Patch(facecolor=ABU[2], edgecolor=GARIS, label="0,5–1,5"),
                       Patch(facecolor=ABU[4], edgecolor=GARIS, hatch="//", label="≤ 0,5")],
              title="Rasio", frameon=False, loc="lower right")
    simpan(fig, "paper_per_prodi")


def g_lorenz(df, dosen) -> pd.DataFrame:
    cnt = Counter(norm_nama(n) for ds in df["daftar_dosen"] for n in ds)
    n = dosen["Nama"].map(lambda x: cnt.get(norm_nama(x), 0)).to_numpy()
    x = np.sort(n)
    kum = np.concatenate([[0], np.cumsum(x) / x.sum()])
    pop = np.linspace(0, 1, len(kum))
    g = gini(n)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], color=ABU[2], linestyle="--", linewidth=1, label="Bila semua dosen sama produktif")
    ax.plot(pop, kum, color=ABU[0], linewidth=1.6, label=f"Kondisi UKP (Gini = {koma(g, 3)})")
    ax.fill_between(pop, kum, pop, color=ABU[4])
    # v1.5: pesan utama langsung di gambar -> porsi kredit 20% dosen terproduktif dan 50% dosen terbawah
    y80 = float(np.interp(0.8, pop, kum))
    y50 = float(np.interp(0.5, pop, kum))
    for xv, yv in ((0.8, y80), (0.5, y50)):
        ax.plot([xv, xv], [0, yv], color=ABU[1], linewidth=0.7, linestyle=":")
        ax.plot(xv, yv, "o", color=ABU[0], markersize=3.5)
    ax.annotate(f"20% dosen terproduktif\nmenulis {100 * (1 - y80):.0f}% kredit".replace(".", ","),
                xy=(0.8, y80), xytext=(0.03, 0.64), fontsize=7.5,
                arrowprops=dict(arrowstyle="-", color=ABU[1], linewidth=0.7))
    ax.annotate(f"50% dosen terbawah\nhanya {100 * y50:.0f}% kredit",
                xy=(0.5, y50), xytext=(0.03, 0.42), fontsize=7.5,
                arrowprops=dict(arrowstyle="-", color=ABU[1], linewidth=0.7))
    ax.set_xlabel("Proporsi kumulatif dosen (urut paper paling sedikit)")
    ax.set_ylabel("Proporsi kumulatif kredit kepenulisan")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: koma(v, 1)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: koma(v, 1)))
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
        ("Porsi kredit 20% dosen terproduktif (%)", round(100 * (1 - y80), 1)),
        ("Porsi kredit 50% dosen terbawah (%)", round(100 * y50, 1)),
    ], columns=["statistik", "nilai"])


def g_heatmap_prodi_indeks(tab):
    t = tab[tab["n_paper_penuh"] >= MIN_PAPER].sort_values("n_paper_penuh", ascending=False)
    m = t[KATEGORI].div(t["n_paper_penuh"], axis=0).mul(100).values
    fig, ax = plt.subplots(figsize=(6.4, 7.4))
    im = ax.imshow(m, cmap="Greys", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(KATEGORI)), [LABEL_KATEGORI[k] for k in KATEGORI])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(t)), [f"{u} (n={n})" for u, n in zip(t.index, t["n_paper_penuh"])], fontsize=8)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if m[i, j] >= 55 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("% paper prodi (tiap baris = 100%)")
    for s in ax.spines.values():
        s.set_visible(False)
    simpan(fig, "heatmap_prodi_indeks")


def g_hanya_garuda(tab):
    t = tab[tab["n_paper_penuh"] >= MIN_PAPER].sort_values("pct_hanya_garuda")
    fig, ax = plt.subplots(figsize=(6.3, 6.6))
    ax.barh(range(len(t)), t["pct_hanya_garuda"], color=ABU[2], edgecolor=GARIS, linewidth=0.5)
    for y, (v, n) in enumerate(zip(t["pct_hanya_garuda"], t["hanya_garuda"])):
        ax.text(v + 0.3, y, f"{v:.0f}% ({n} paper)", va="center", fontsize=7.5)
    ax.set_yticks(range(len(t)), t.index, fontsize=8)
    ax.set_xlabel("% paper prodi yang hanya ada di Garuda")
    ax.set_xlim(0, max(t["pct_hanya_garuda"].max() * 1.35, 5))
    simpan(fig, "hanya_garuda_per_prodi")


def g_bahasa(df) -> pd.DataFrame:
    ab = df["bahasa_abs"].value_counts()
    ju = df["bahasa_judul_asli"].replace("", "tidak_diproses").str.lower().value_counts() \
        if "bahasa_judul_asli" in df.columns else pd.Series(dtype=int)
    # abstrak yang ada tetapi tidak diproses deteksi bahasa ikut kategori "tidak dideteksi", bukan "bahasa lain"
    tidak_abs = ["tanpa_abstrak", "lain:tidak_diproses", "tidak_diketahui"]
    a = [int(ab.get("en", 0)), int(ab.get("id", 0)), int(ab.get("bilingual", 0)),
         int(sum(ab.get(k, 0) for k in tidak_abs)),
         int(ab.drop(["en", "id", "bilingual"] + tidak_abs, errors="ignore").sum())]
    # judul: yang tidak diproses deteksi bahasa (umumnya paper tanpa abstrak) dipisah dari bahasa lain
    j_tidak = int(ju.get("tidak_diproses", 0))
    j = [int(ju.get("en", 0)), int(ju.get("id", 0)), 0, j_tidak,
         int(ju.drop(["en", "id", "tidak_diproses"], errors="ignore").sum())]
    kat = ["Inggris", "Indonesia", "Bilingual", "Tidak\ndideteksi /\ntanpa abstrak", "Bahasa lain"]
    x = np.arange(len(kat))
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    b1 = ax.bar(x - 0.2, j, 0.4, color=ABU[4], edgecolor=GARIS, linewidth=0.5, hatch="//", label="Judul")
    b2 = ax.bar(x + 0.2, a, 0.4, color=ABU[1], edgecolor=GARIS, linewidth=0.5, label="Abstrak")
    n = len(df)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            # v1.5: persen ditulis langsung (teks 3.3.2 memakai persen); batang kecil cukup jumlahnya
            lab = f"{ribuan(v)}\n({koma(100 * v / n)}%)" if v >= 0.01 * n else (ribuan(v) if v > 0 else "")
            if lab:
                ax.text(b.get_x() + b.get_width() / 2, v + max(a + j) * 0.012, lab, ha="center", fontsize=7)
    ax.text(x[2] - 0.2, max(a + j) * 0.012, "–", ha="center", fontsize=8)   # judul tidak dikategorikan bilingual
    ax.set_xticks(x, kat)
    ax.set_ylabel("Jumlah paper")
    ax.set_ylim(0, max(a + j) * 1.2)
    ax.legend(frameon=False)
    simpan(fig, "bahasa_asli")
    return pd.DataFrame({"kategori": [k.replace("\n", " ") for k in kat], "judul": j, "abstrak": a})


def g_panjang_abstrak(df) -> pd.DataFrame:
    d = df[df["layak"] & ~df["is_pkm"]]          # paper RISET pembentuk topik (harus 1.960)
    sebelum = d["abstract"].map(n_kata)
    sesudah = d["abstract_en_bersih"].map(n_kata) if "abstract_en_bersih" in d.columns else None
    # v1.5: satu histogram saja (abstrak bersih = yang masuk model). Abstrak asli tidak digambar karena
    # campuran bahasa Inggris dan Indonesia, jadi jumlah katanya tidak sebanding; statistiknya tetap di tabel.
    s = sesudah if sesudah is not None else sebelum
    BATAS = 350
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    ax.hist(s, bins=np.arange(0, s.max() + 25, 25), color=ABU[3], edgecolor=GARIS, linewidth=0.5)
    ymax = ax.get_ylim()[1]
    med = int(s.median())
    ax.axvline(med, color=ABU[0], linestyle="--", linewidth=1)
    ax.text(med + 6, ymax * 0.93, f"median {med} kata", fontsize=7.5, va="top",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.axvline(BATAS, color=ABU[0], linestyle=":", linewidth=1)
    ax.text(BATAS + 6, ymax * 0.93, f"≈ batas 512 token model\n{int((s > BATAS).sum())} abstrak di kanan garis\n"
                                    f"mungkin terpotong", fontsize=7.5, va="top")
    ax.set_xlim(0, 500)
    ax.set_xlabel("Jumlah kata abstrak bahasa Inggris yang sudah dibersihkan")
    ax.set_ylabel("Jumlah paper")
    simpan(fig, "panjang_abstrak")
    print(f"  panjang abstrak dihitung dari {len(d)} paper riset pembentuk topik (harus 1.960)")
    rows = [("abstrak asli", sebelum)] + ([("abstrak bersih (input embedding)", sesudah)] if sesudah is not None else [])
    return pd.DataFrame([{"teks": n, "n": len(s), "min": int(s.min()), "p5": int(np.percentile(s, 5)),
                          "p25": int(np.percentile(s, 25)), "median": int(s.median()),
                          "p75": int(np.percentile(s, 75)), "p95": int(np.percentile(s, 95)), "maks": int(s.max()),
                          "kurang_dari_50_kata": int((s < 50).sum()), "lebih_dari_350_kata": int((s > 350).sum())}
                         for n, s in rows])


def g_kolaborasi(df):
    rp = df["daftar_prodi"].map(lambda ps: sorted({rumpun(u) for u in ps}))
    pas = Counter(p for ps in rp for p in combinations(ps, 2))
    t = pd.DataFrame([{"pasangan": f"{a} + {b}", "n_paper": c} for (a, b), c in pas.most_common(12)])
    n = rp.map(len)
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    tt = t.iloc[::-1].reset_index(drop=True)
    ax.barh(range(len(tt)), tt["n_paper"], color=ABU[2], edgecolor=GARIS, linewidth=0.5)
    for y, v in enumerate(tt["n_paper"]):
        ax.text(v + 0.5, y, str(v), va="center", fontsize=8)
    ax.set_yticks(range(len(tt)), tt["pasangan"], fontsize=8)
    ax.set_xlabel("Jumlah paper yang ditulis bersama")
    ax.set_xlim(0, tt["n_paper"].max() * 1.12)
    simpan(fig, "kolaborasi_prodi")
    ringkas = pd.DataFrame([("1 kelompok prodi", int((n == 1).sum())), ("2 kelompok prodi", int((n == 2).sum())),
                            ("3 kelompok prodi atau lebih", int((n >= 3).sum())),
                            ("% lintas kelompok prodi", round(100 * float((n >= 2).mean()), 1))],
                           columns=["keterangan", "nilai"], dtype=object)
    peta = pd.DataFrame(sorted(RUMPUN.items(), key=lambda x: (x[1], x[0])), columns=["unit", "kelompok_prodi"])
    peta["unit"] = peta["unit"].map(label_prodi)
    return t, ringkas, peta


def g_sitasi(df):
    kol = next((c for c in df.columns if re.search(r"kutip|cited|citation", c, re.I)), None)
    if not kol:
        print("  [i] kolom sitasi tidak ada -> gambar sitasi dilewati")
        return pd.DataFrame()
    s = pd.to_numeric(df[kol], errors="coerce").mask(df["sumber"] == "garuda")
    bins = [("tidak tersedia", s.isna()), ("0", s == 0), ("1–2", s.between(1, 2)), ("3–5", s.between(3, 5)),
            ("6–10", s.between(6, 10)), ("> 10", s > 10)]
    t = pd.DataFrame([(n, int(m.sum())) for n, m in bins], columns=["jumlah_sitasi", "jumlah_paper"])
    t["persen"] = (100 * t["jumlah_paper"] / len(df)).round(1)
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    for x, r in t.iterrows():
        ada = r.jumlah_sitasi != "tidak tersedia"
        ax.bar(x, r.jumlah_paper, color=ABU[2] if ada else ABU[4], edgecolor=GARIS, linewidth=0.5,
               hatch=None if ada else "//")
        ax.text(x, r.jumlah_paper + t["jumlah_paper"].max() * 0.015, f"{ribuan(r.jumlah_paper)}\n({koma(r.persen)}%)",
                ha="center", fontsize=7.5)
    ax.set_xticks(range(len(t)), t["jumlah_sitasi"])
    ax.set_ylim(0, t["jumlah_paper"].max() * 1.22)
    ax.set_ylabel("Jumlah paper")
    ax.set_xlabel(f"Jumlah sitasi menurut OpenAlex/Scopus (persentase terhadap {ribuan(len(df))} paper)")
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
    "abstract_en_bersih": "Abstrak bahasa Inggris setelah cleaning; input embedding",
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
    "pkm_status_otomatis": "Hasil deteksi otomatis artikel PkM: kuat / mungkin / tidak",
    "pkm_keputusan": "Keputusan manual atas kandidat PkM yang diperiksa (pkm / riset)",
    "pkm": "True bila artikel melaporkan pelaksanaan kegiatan pengabdian (tidak membentuk topik, tidak masuk skor utama)",
    "pkm_catatan": "Asal keputusan PkM: otomatis atau manual",
    "layak_topik": "True bila punya abstrak (dipakai deteksi bahasa dan translasi penuh)",
    "layak_topik_final": "True bila abstrak layak membentuk topik (bukan halaman web/sitasi/boilerplate)",
    "bahasa_judul_asli": "Bahasa asli judul (Gemini): en / id / lainnya; kosong bila tidak diproses",
    "bahasa_abstrak_asli": "Bahasa asli abstrak (Gemini): en / id / lainnya",
    "bilingual_duplicate_abstrak": "True bila abstrak memuat versi dua bahasa",
    "translate_status": "Status translasi (success / success_judul / tidak_diproses)",
    "abstrak_rusak": "Penanda abstrak yang bukan abstrak (halaman web, string sitasi, boilerplate, sama dengan judul)",
}


def t_kamus(full) -> pd.DataFrame:
    rows = []
    for c in KETERANGAN:
        if c not in full.columns:
            print(f"  [i] kamus data: kolom {c} tidak ada di korpus -> dilewati")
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
    tabel["kolaborasi_prodi"], tabel["kolaborasi_ringkas"], tabel["kelompok_prodi"] = g_kolaborasi(df)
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
    print("\nKolaborasi (per kelompok prodi):")
    print(tabel["kolaborasi_ringkas"].to_string(index=False))
    if "bahasa_asli" in tabel:
        print("\nBahasa asli (untuk teks 3.3.2):")
        print(tabel["bahasa_asli"].to_string(index=False))
    print("\nPanjang abstrak (untuk teks 3.3.2 dan Lampiran 2):")
    print(tabel["panjang_abstrak"].to_string(index=False))
    print("\nCek cepat (bandingkan dgn eda_ringkasan.txt):")
    print(alur.to_string(index=False))


if __name__ == "__main__":
    main()