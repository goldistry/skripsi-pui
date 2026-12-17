"""
app/analysis/lppm_charts.py   (HANYA MEMBACA, tidak mengubah data apa pun)
v1.3 (17 Des 2026): label bobot jadi legenda satu baris. v1.2: font Poppins. v1.1: tanpa karakter panah (tidak ada di sebagian versi DM Sans); label T0/T9 digeser

Membuat ulang empat grafik deck LPPM langsung dari data, dengan tema warna deck
(kertas krem, maroon, kuning tua). Angka dihitung dengan aturan yang SAMA dengan image_bab3.py
dan image_bab4.py, jadi hasilnya harus cocok dengan buku.

  1. sumber_irisan.png        kombinasi sumber tiap paper di korpus analisis     (= Gambar 3.2)
  2. lorenz_dosen.png         ketimpangan kredit kepenulisan antardosen           (= Gambar 3.x Lorenz)
  3. sebaran_topik.png        kekuatan internal vs peluang eksternal, 34 topik    (= Gambar 4.2)
  4. peringkat_skenario.png   peringkat lima rekomendasi di skor utama + 13 skenario (= Gambar 4.4 / Tabel 4.9)
  5. bobot_kriteria.png       bobot global AHP keenam (sub)kriteria (= Tabel 4.6)
  6. mutu_q1q2.png            porsi paper Scopus Q1–Q2 per topik (aturan = check_publication_quality.py)
  7. prodi_T4.png, prodi_T1.png, prodi_T6.png   sebaran prodi tiga kandidat (dari candidate_profile.py)

Input : data/publikasi/final/corpus_siap_topik.csv, data/dosen/Dosen.csv, data/topik/skor_topik.csv,
        data/topik/dokumen_topik.csv, data/review/profil_kandidat/sebaran_prodi_per_topik.csv
Output: data/review/lppm/gambar/*.png   (ukuran sudah pas dengan kotak di slide)

Font: Poppins (Google Fonts). Pasang Poppins di laptop, atau taruh file Poppins-Regular.ttf dan
Poppins-Bold.ttf di folder app/analysis/fonts/. Tanpa itu otomatis jatuh ke DM Sans / Arial / DejaVu Sans
(cek baris "Font:" yang dicetak di awal).
"""
import logging
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.ticker import FuncFormatter

# TEMA (sama dengan deck.css)
KERTAS = "#F5F0E6"
TINTA = "#221C1A"
TEKS = "#4E4440"
REDUP = "#6B5F59"
MAROON = "#7A2E2E"
MAWAR = "#C98A80"
KUNING = "#C98B2B"
PASIR = "#E7C98F"
GARIS_HALUS = "#CBBFB1"
ARSIR = "#E9DFCF"

DPI = 200
TRANSPARAN = True        # latar transparan: grafik menyatu dengan latar slide mana pun (krem / krem tua)
FONT_DASAR = 14          # ±20 px di slide 1920 px: tetap terbaca saat ditampilkan (Poppins lebih lebar)


def pasang_font() -> str:
    folder = Path(__file__).resolve().parent / "fonts"
    if folder.exists():
        for f in list(folder.glob("*.ttf")) + list(folder.glob("*.otf")):
            fm.fontManager.addfont(str(f))
    ada = {f.name for f in fm.fontManager.ttflist}
    for nama in ("Poppins", "DM Sans", "Arial", "DejaVu Sans"):
        if nama in ada:
            return nama
    return "DejaVu Sans"


FONT = pasang_font()
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # font variabel: "bold" jatuh ke regular
plt.rcParams.update({
    "font.family": FONT, "font.size": FONT_DASAR, "axes.labelsize": FONT_DASAR, "xtick.labelsize": FONT_DASAR - 1,
    "ytick.labelsize": FONT_DASAR - 1, "legend.fontsize": FONT_DASAR - 1,
    "figure.facecolor": KERTAS, "axes.facecolor": KERTAS, "savefig.facecolor": KERTAS,
    "axes.edgecolor": REDUP, "axes.labelcolor": TEKS, "xtick.color": REDUP, "ytick.color": REDUP, "text.color": TINTA,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
    "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.08, "savefig.transparent": TRANSPARAN,
})


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE = find_base_dir(Path(__file__).resolve())
CORPUS = BASE / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
DOSEN = BASE / "data" / "dosen" / "Dosen.csv"
SKOR = BASE / "data" / "topik" / "skor_topik.csv"
DOK = BASE / "data" / "topik" / "dokumen_topik.csv"
PRODI = BASE / "data" / "review" / "profil_kandidat" / "sebaran_prodi_per_topik.csv"
OUT = BASE / "data" / "review" / "lppm" / "gambar"

# Bobot global AHP (Tabel 4.6)
BOBOT = {"p_sdm": 0.4384, "p_kum": 0.1130, "p_sitasi": 0.0486,
         "p_keunikan": 0.2390, "p_tren": 0.1181, "p_prioritas": 0.0429}
KANDIDAT = [4, 1, 6]            # tiga kandidat akhir peneliti
KANDIDAT_URUT = [1, 4, 6]       # urutan di grafik mutu (urut peringkat sistem)

# Tabel 4.9 (run 12 Nov 2026 18:43). Kalau score_topics.py dijalankan ulang, perbarui di sini.
SKENARIO = ["Skor utama", "SDM ≥ 2 paper", "Prioritas: cosine maks", "Prioritas: teks topik", "PUI: nama saja",
            "Tanpa sitasi", "Tren Indonesia", "Dengan PkM", "Termasuk 2026", "Tanpa jurnal UKP",
            "Sitasi diganti h-index", "+ h-index", "Mutu: kredit/paper", "Mutu: porsi Q1–Q2"]
PERINGKAT_SKENARIO = {
    "T1": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    "T4": [2, 2, 2, 2, 3, 2, 2, 2, 2, 2, 2, 2, 3, 3],
    "T6": [3, 3, 3, 3, 4, 3, 3, 3, 4, 8, 3, 3, 7, 7],
    "T7": [4, 5, 5, 4, 5, 4, 4, 4, 3, 3, 5, 4, 6, 4],
    "T0": [5, 4, 4, 5, 2, 5, 8, 5, 8, 5, 4, 5, 8, 8],
}


# helper (aturan sama dengan image_bab3.py)
def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


def pisah(s) -> list:
    return [re.sub(r"\s+", " ", x).strip() for x in re.split(r"[;|]", str(s)) if x.strip()]


def norm_nama(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def koma(x, d=1) -> str:
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def ribuan(x) -> str:
    return f"{int(round(x)):,}".replace(",", ".")


KOMA1 = FuncFormatter(lambda v, _: koma(v, 1))
RIBUAN = FuncFormatter(lambda v, _: ribuan(v))


def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() else float("nan")


def simpan(fig, nama: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / nama)
    plt.close(fig)
    print(f"  gambar: {nama}")


def muat_korpus() -> pd.DataFrame:
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    for kol in ("tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan"):
        if kol in df.columns:
            df = df[~df[kol].map(is_true)]
        else:
            print(f"  PERINGATAN: kolom {kol} tidak ada, angka akan beda dengan buku")
    df = df.reset_index(drop=True)
    df["sumber"] = df["sumber"].str.strip().str.lower()
    df["daftar_dosen"] = df["dosen_cocok"].map(pisah)
    return df


# 1. Kombinasi sumber
def g_sumber_irisan(df):
    nama = {"openalex": "OpenAlex", "garuda": "Garuda", "scopus": "Scopus",
            "openalex+garuda": "OpenAlex + Garuda", "scopus+openalex": "Scopus + OpenAlex",
            "scopus+garuda": "Scopus + Garuda", "scopus+openalex+garuda": "Ketiga sumber"}
    vc = df["sumber"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8.08, 3.63))
    for y, (kode, n) in enumerate(vc.items()):
        multi = "+" in kode
        ax.barh(y, n, height=0.68, color=MAROON if multi else MAWAR)
        ax.text(n + vc.max() * 0.015, y, f"{ribuan(n)}  ({koma(100 * n / len(df))}%)", va="center",
                fontsize=FONT_DASAR - 1, color=TINTA)
    ax.set_yticks(range(len(vc)), [nama.get(k, k) for k in vc.index])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, vc.max() * 1.32)
    ax.xaxis.set_major_formatter(RIBUAN)
    ax.set_xlabel("Jumlah paper")
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=MAROON, label="Di ≥2 sumber"),
                       plt.Rectangle((0, 0), 1, 1, color=MAWAR, label="Hanya satu sumber")],
              frameon=False, loc="lower right")
    simpan(fig, "sumber_irisan.png")
    multi = vc[[k for k in vc.index if "+" in k]].sum()
    print(f"    korpus {len(df)} paper | di >=2 sumber {multi} ({koma(100 * multi / len(df))}%) "
          f"| hanya Garuda {vc.get('garuda', 0)}")


# 2. Lorenz
def g_lorenz(df, dosen):
    cnt = Counter(norm_nama(n) for ds in df["daftar_dosen"] for n in ds)
    n = dosen["Nama"].map(lambda x: cnt.get(norm_nama(x), 0)).to_numpy()
    x = np.sort(n)
    kum = np.concatenate([[0], np.cumsum(x) / x.sum()])
    pop = np.linspace(0, 1, len(kum))
    g = gini(n)
    y80 = float(np.interp(0.8, pop, kum))
    y50 = float(np.interp(0.5, pop, kum))
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.fill_between(pop, kum, pop, color=ARSIR, zorder=1)
    ax.plot([0, 1], [0, 1], color=REDUP, linestyle="--", linewidth=1.3, label="Bila semua dosen sama produktif", zorder=2)
    ax.plot(pop, kum, color=MAROON, linewidth=3, label=f"Kondisi UK Petra (Gini {koma(g, 3)})", zorder=3)
    for xv, yv in ((0.8, y80), (0.5, y50)):
        ax.plot([xv, xv], [0, yv], color=KUNING, linewidth=1.4, linestyle=":", zorder=2)
        ax.plot(xv, yv, "o", color=KUNING, markersize=9, zorder=4)
    ax.annotate(f"20% dosen teraktif\nmemegang {100 * (1 - y80):.0f}% kredit", xy=(0.8, y80), xytext=(0.04, 0.60),
                fontsize=FONT_DASAR - 1, color=TINTA, arrowprops=dict(arrowstyle="-", color=KUNING, lw=1.2))
    ax.annotate(f"separuh dosen terbawah\nhanya {100 * y50:.0f}% kredit", xy=(0.5, y50), xytext=(0.04, 0.36),
                fontsize=FONT_DASAR - 1, color=TINTA, arrowprops=dict(arrowstyle="-", color=KUNING, lw=1.2))
    ax.set_xlabel("Proporsi kumulatif dosen (urut paper paling sedikit)")
    ax.set_ylabel("Proporsi kumulatif kredit kepenulisan")
    ax.xaxis.set_major_formatter(KOMA1)
    ax.yaxis.set_major_formatter(KOMA1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left")
    simpan(fig, "lorenz_dosen.png")
    print(f"    dosen {len(n)} | punya paper {(n > 0).sum()} | Gini {g:.3f} | 20% teratas {100 * (1 - y80):.1f}% "
          f"| 50% terbawah {100 * y50:.1f}%")


# 3. Sebaran topik (kuadran)
# geser label yang bertumpuk (titik offset dalam pt); sesuaikan kalau posisi topik berubah
GESER = {5: (8, -16), 22: (-30, -20), 17: (-30, 8), 16: (10, -18), 28: (-10, 10), 30: (10, -18),
         0: (-36, -26), 7: (10, -22), 9: (-28, 6), 32: (8, -18)}


def g_sebaran_topik(d):
    d = d.copy()
    d["campuran"] = d["campuran"].astype(str).str.lower().isin(["ya", "true", "1"])
    lima = d[~d["campuran"]].sort_values("peringkat").head(5)["topik"].tolist()
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    mx, my = d["internal_X"].median(), d["eksternal_Y"].median()
    ax.axvline(mx, color=GARIS_HALUS, linestyle="--", linewidth=1.2, zorder=1)
    ax.axhline(my, color=GARIS_HALUS, linestyle="--", linewidth=1.2, zorder=1)
    # garis batas lima besar: skor = wI*X + wE*Y
    wI = BOBOT["p_sdm"] + BOBOT["p_kum"] + BOBOT["p_sitasi"]
    wE = 1 - wI
    bc = d[~d["campuran"]].sort_values("peringkat").reset_index(drop=True)
    selisih = (wI * d["internal_X"] + wE * d["eksternal_Y"] - d["skor_ahp"]).abs().max()
    if selisih < 0.01:
        c = (bc.loc[4, "skor_ahp"] + bc.loc[5, "skor_ahp"]) / 2
        xs = np.linspace(0, 1.02, 200)
        ax.plot(xs, (c - wI * xs) / wE, color=KUNING, linewidth=2, zorder=2)
    else:
        print(f"  PERINGATAN sebaran: skor_ahp != {wI:.2f}X + {wE:.2f}Y (selisih {selisih:.3f}); garis batas tidak digambar")
    for _, r in d.iterrows():
        t = int(r["topik"])
        x, y = r["internal_X"], r["eksternal_Y"]
        if t in KANDIDAT:
            ax.scatter(x, y, s=170, color=MAROON, zorder=6)
        elif t in lima:
            ax.scatter(x, y, s=150, facecolor=KERTAS, edgecolor=MAROON, linewidth=2.5, zorder=6)
        elif r["campuran"]:
            ax.scatter(x, y, s=60, marker="x", color=REDUP, linewidth=1.6, zorder=5)
        else:
            ax.scatter(x, y, s=55, facecolor=KERTAS, edgecolor=MAWAR, linewidth=1.5, zorder=5)
        utama = t in lima
        ax.annotate(f"T{t}", (x, y), xytext=GESER.get(t, (6, 5)), textcoords="offset points",
                    fontsize=FONT_DASAR if utama else FONT_DASAR - 4, fontweight="bold" if utama else "normal",
                    color=MAROON if utama else REDUP, zorder=7,
                    arrowprops=dict(arrowstyle="-", color=GARIS_HALUS, lw=0.8) if t in GESER else None)
    for teks, x, y, ha, va in [("Potensi berkembang", 0.01, 0.99, "left", "top"), ("Unggulan", 0.99, 0.99, "right", "top"),
                               ("Lainnya", 0.01, 0.01, "left", "bottom"), ("Kuat tetapi jenuh", 0.99, 0.01, "right", "bottom")]:
        ax.text(x, y, teks, transform=ax.transAxes, ha=ha, va=va, fontsize=FONT_DASAR - 1, style="italic", color=REDUP)
    ax.set_xlabel("Kekuatan internal (SDM, angka kredit, sitasi)")
    ax.set_ylabel("Peluang eksternal (keunikan, tren, prioritas)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(KOMA1)
    ax.yaxis.set_major_formatter(KOMA1)
    h = [plt.Line2D([], [], marker="o", ls="", color=MAROON, ms=11, label="Kandidat akhir"),
         plt.Line2D([], [], marker="o", ls="", mfc=KERTAS, mec=MAROON, mew=2.5, ms=10, label="Rekomendasi lain"),
         plt.Line2D([], [], marker="o", ls="", mfc=KERTAS, mec=MAWAR, mew=1.5, ms=7, label="Topik lain"),
         plt.Line2D([], [], color=KUNING, lw=2, label="Batas lima besar")]
    ax.legend(handles=h, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    simpan(fig, "sebaran_topik.png")
    print(f"    lima besar (bukan campuran): {['T%d' % t for t in lima]}")


# 4. Peringkat per skenario
GAYA = {"T1": (MAROON, "-", "o"), "T4": (MAROON, "-", "s"), "T6": (MAROON, "-", "^"),
        "T7": (MAWAR, "--", "D"), "T0": (KUNING, "--", "v")}


def g_peringkat_skenario():
    fig, ax = plt.subplots(figsize=(8.0, 5.9))
    x = np.arange(len(SKENARIO))
    ax.axhspan(5.5, 8.7, color=ARSIR, zorder=0)
    ax.text(len(SKENARIO) - 0.6, 8.55, "di luar lima besar", ha="right", va="bottom", fontsize=FONT_DASAR - 2,
            color=REDUP, style="italic")
    for t, pr in PERINGKAT_SKENARIO.items():
        c, ls, mk = GAYA[t]
        kandidat = int(t[1:]) in KANDIDAT
        ax.plot(x, pr, color=c, linestyle=ls, marker=mk, linewidth=2.6 if kandidat else 1.8,
                markersize=8 if kandidat else 7, zorder=3 if kandidat else 2)
        ax.text(x[-1] + 0.35, pr[-1] + (0.0 if t != "T7" else -0.15), t, va="center", fontsize=FONT_DASAR,
                fontweight="bold" if kandidat else "normal", color=c)
    ax.set_xticks(x, SKENARIO, rotation=45, ha="right", rotation_mode="anchor", fontsize=FONT_DASAR - 3)
    ax.set_ylim(8.7, 0.4)
    ax.set_xlim(-0.4, len(SKENARIO) - 0.1)
    ax.set_yticks(range(1, 9))
    ax.set_ylabel("Peringkat (1 = teratas)")
    ax.grid(axis="y", color=GARIS_HALUS, linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    simpan(fig, "peringkat_skenario.png")
    lima_bertahan = sum(all(PERINGKAT_SKENARIO[t][i] <= 5 for t in PERINGKAT_SKENARIO) for i in range(1, len(SKENARIO)))
    print(f"    kelima bertahan di {lima_bertahan} dari {len(SKENARIO) - 1} skenario")


# 5. Bobot kriteria (satu batang bertumpuk)
def g_bobot_kriteria():
    bag = [("Dosen di topik", BOBOT["p_sdm"], MAROON, KERTAS), ("Angka kredit", BOBOT["p_kum"], "#A4544B", KERTAS),
           ("Sitasi", BOBOT["p_sitasi"], MAWAR, TINTA), ("Keunikan", BOBOT["p_keunikan"], KUNING, TINTA),
           ("Tren", BOBOT["p_tren"], PASIR, TINTA), ("Prioritas", BOBOT["p_prioritas"], "#B9ADA2", TINTA)]
    lebar_in = 16.64
    fig, ax = plt.subplots(figsize=(lebar_in, 1.75))
    kiri = 0.0
    for nama, w, warna, teks in bag:
        ax.barh(0, w, left=kiri, height=0.62, color=warna, edgecolor=KERTAS, linewidth=2)
        kiri += w
    # legenda satu baris di bawah batang, urutan sama dengan batang (tidak ada label yang bertumpuk)
    x = 0.0
    for nama, w, warna, _ in bag:
        ax.add_patch(plt.Rectangle((x, -0.78), 0.012, 0.26, color=warna, clip_on=False))
        t = ax.text(x + 0.017, -0.65, f"{nama} {koma(w, 3)}", ha="left", va="center", color=TINTA, fontsize=FONT_DASAR)
        x += len(f"{nama} {koma(w, 3)}") * FONT_DASAR * 0.60 / 72 / lebar_in + 0.045
    ax.annotate("", xy=(0, 0.52), xytext=(sum(b[1] for b in bag[:3]), 0.52),
                arrowprops=dict(arrowstyle="-", color=TINTA, lw=1.5))
    ax.text(0, 0.62, f"Kekuatan SDM & publikasi  {koma(sum(b[1] for b in bag[:3]), 3)}", ha="left", va="bottom",
            fontsize=FONT_DASAR, fontweight="bold", color=TINTA)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.95, 0.95)
    ax.axis("off")
    simpan(fig, "bobot_kriteria.png")


# 6. Mutu publikasi: porsi Q1-Q2 per topik
def g_mutu_q1q2(skor):
    d = pd.read_csv(DOK, low_memory=False)
    d["topik"] = pd.to_numeric(d["topik"], errors="coerce")
    d["tahun"] = pd.to_numeric(d["tahun"], errors="coerce")
    d = d[(d["topik"] >= 0) & d["tahun"].between(2021, 2025)]
    if "pkm" in d:
        d = d[~d["pkm"].astype(str).str.strip().str.lower().isin(["true", "1", "ya", "yes"])]
    q12 = d["scopus_tier_akhir"].astype(str).str.upper().str.strip().isin(["Q1", "Q2"])
    pct = (100 * q12.groupby(d["topik"].astype(int)).mean())
    med = float(pct.median())
    sk = skor.copy()
    sk["campuran"] = sk["campuran"].astype(str).str.lower().isin(["ya", "true", "1"])
    lima = sk[~sk["campuran"]].sort_values("peringkat").head(5)["topik"].astype(int).tolist()
    lain = [t for t in lima if t not in KANDIDAT]
    tertinggi = int(pct.idxmax())
    urut = KANDIDAT_URUT + lain + ([tertinggi] if tertinggi not in KANDIDAT_URUT + lain else [])
    warna = [MAROON if t in KANDIDAT else (KUNING if t == tertinggi else MAWAR) for t in urut]
    nilai = [pct.get(t, 0.0) for t in urut]
    fig, ax = plt.subplots(figsize=(7.6, 5.3))
    x = np.arange(len(urut))
    ax.bar(x, nilai, width=0.64, color=warna)
    for xi, v in zip(x, nilai):
        ax.text(xi, v + max(nilai) * 0.02, f"{koma(v)}%", ha="center", va="bottom", fontsize=FONT_DASAR - 1, color=TINTA)
    ax.axhline(med, color=REDUP, linestyle="--", linewidth=1.4, zorder=0)
    ax.text(len(urut) - 0.45, med + max(nilai) * 0.015, f"median 34 topik\n{koma(med)}%", ha="left", va="bottom",
            fontsize=FONT_DASAR - 2, color=REDUP)
    ax.set_xticks(x, [f"T{t}" for t in urut])
    for tk, t in zip(ax.get_xticklabels(), urut):
        tk.set_color(MAROON if t in KANDIDAT else TEKS)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(urut) + 0.9)
    ax.set_ylim(0, max(nilai) * 1.12)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    simpan(fig, "mutu_q1q2.png")
    print("    porsi Q1-Q2: " + ", ".join(f"T{t} {koma(pct.get(t, 0))}%" for t in urut) + f" | median {koma(med)}%")


# 7. Sebaran prodi per kandidat
def g_prodi(sp):
    xmax = float(sp[sp["topik"].isin(KANDIDAT)]["porsi_pct"].max()) * 1.18
    for t in KANDIDAT:
        s = sp[sp["topik"] == t].sort_values("porsi_pct", ascending=False)
        top, sisa = s.head(5), len(s) - 5
        fig, ax = plt.subplots(figsize=(8.48, 3.1))
        fig.subplots_adjust(left=0.42, right=0.97, top=0.97, bottom=0.10)   # kanvas sama untuk ketiga kandidat
        y = np.arange(len(top))[::-1]
        ax.barh(y, top["porsi_pct"], height=0.62, color=[MAROON] + [MAWAR] * (len(top) - 1))
        for yi, v in zip(y, top["porsi_pct"]):
            ax.text(v + xmax * 0.012, yi, f"{koma(v)}%", va="center", fontsize=FONT_DASAR - 1, fontweight="bold", color=TINTA)
        nama = [str(p).replace("Program Studi ", "").replace("Program ", "").replace("Finance And", "Finance &")
                .replace("and Digital", "& Digital").replace("Business Management", "Business Mgmt")
                .replace("International Business Mgmt", "Intl. Business Mgmt") for p in top["prodi"]]
        ax.set_yticks(y, nama)
        ax.tick_params(axis="y", length=0, labelcolor=TINTA)
        ax.set_xlim(0, xmax)
        ax.set_xticks([])
        for sp_ in ("left", "bottom"):
            ax.spines[sp_].set_visible(False)
        if sisa > 0:
            ax.text(0, -0.95, f"+ {sisa} prodi lain", transform=ax.get_yaxis_transform(), fontsize=FONT_DASAR - 2,
                    color=REDUP, va="center")
            ax.set_ylim(-1.3, len(top) - 0.5)
        OUT.mkdir(parents=True, exist_ok=True)
        with plt.rc_context({"savefig.bbox": "standard"}):
            fig.savefig(OUT / f"prodi_T{t}.png")
        plt.close(fig)
        print(f"  gambar: prodi_T{t}.png")


def main():
    print(f"Font: {FONT}")
    df = muat_korpus()
    dosen = pd.read_csv(DOSEN, dtype=str, keep_default_na=False)
    skor = pd.read_csv(SKOR)
    g_sumber_irisan(df)
    g_lorenz(df, dosen)
    g_sebaran_topik(skor)
    g_peringkat_skenario()
    g_bobot_kriteria()
    if DOK.exists():
        g_mutu_q1q2(skor)
    else:
        print(f"  dilewati mutu_q1q2.png: {DOK} tidak ada")
    if PRODI.exists():
        g_prodi(pd.read_csv(PRODI))
    else:
        print(f"  dilewati prodi_T*.png: jalankan candidate_profile.py dulu ({PRODI.name})")
    print(f"Output: {OUT}")


if __name__ == "__main__":
    main()