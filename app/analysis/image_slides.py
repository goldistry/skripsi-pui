"""
image_slides.py — grafik untuk slide sidang (bahasa Inggris, palet Canva).

Lokasi: app/analysis/image_slides.py (mengimpor app/criteria/score_topics.py)
Jalankan dari folder mana pun:
    python app/analysis/image_slides.py
atau, kalau folder hasil E5 ingin ditentukan sendiri:
    python app/analysis/image_slides.py folder=D:/path/ke/folder_topik_e5

Membaca (hasil run final E5, sudah ada di folder topik):
    skor_topik.csv    -> slide 9 (skor per kriteria) dan slide 11 (Monte Carlo)
    profil_topik.csv  -> slide 16 (porsi Scopus Q1-Q2)
    skor_topik.csv    -> slide 10 (peta kuadran, versi slide dari Gambar 4.2)
Menulis PNG transparan ke <folder topik>/gambar_slide/:
    slide09_skor.png, slide10_kuadran.png, slide11_montecarlo.png, slide16_q1q2.png  (selalu bahasa Inggris)
  Gambar backup mengikuti BAHASA_BACKUP (default "id", koma desimal):
    backup_dosen_vs_keunikan.png              (versi slide Gambar 5.1)
    B4_bahasa.png, B5_paper_per_tahun.png, B5_indeks_per_prodi.png,
    B6_kurva_lorenz.png, B6_rasio_representasi.png  (versi slide gambar Bab 3; lewat impor image_bab3.py,
                                                     dilewati kalau image_bab3 / korpus tidak ditemukan)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import pandas as pd

# ─────────────────────────────────────────────
# PALET — samakan dengan Canva (klik elemen di Canva → warna → salin kode hex)
# ─────────────────────────────────────────────
PALET = {
    "maroon": "#5B1A1E",   # warna utama (kotak gelap, lingkaran nomor)
    "rose":   "#B5654F",
    "amber":  "#E3A857",   # kartu oranye
    "slate":  "#2F3A47",   # panah
    "grey":   "#8E9AA6",
    "sand":   "#D8C3A5",
    "muted":  "#BDB5AA",   # batang yang tidak disorot
    "teks":   "#2B2B2B",
    "garis":  "#D9D0C3",   # gridline
    "latar":  "#F3EBDD",   # warna latar slide Canva (dipakai di belakang label titik kuadran)
}
FONT = ["Poppins", "Montserrat", "Segoe UI", "DejaVu Sans"]  # yang pertama terpasang yang dipakai
DPI = 300

# Nama pendek bahasa Inggris (sama dengan slide). Topik lain memakai nama di skor_topik.csv.
NAMA_EN = {
    1: "Consumer Behavior", 4: "Organizational Behavior", 6: "Financial Literacy",
    7: "Learning Technology", 0: "Corporate Finance & ESG", 11: "Machine Learning",
    24: "Technology Adoption", 2: "Supply Chain", 9: "Digital Communication",
    5: "Robotics & Control", 10: "Semiotics & Visual Culture", 8: "Christian Education", 13: "Entrepreneurship",
}
KRIT = [  # urutan segmen (kiri → kanan) dan warnanya
    ("sdm", "Lecturers", "maroon"), ("keunikan", "Uniqueness", "rose"),
    ("tren", "Trend", "amber"), ("kum", "Credit points", "slate"),
    ("sitasi", "Citations", "grey"), ("prioritas", "National priority", "sand"),
]
BOBOT_CADANGAN = {"sdm": 0.4384, "keunikan": 0.2390, "tren": 0.1181,
                  "kum": 0.1130, "sitasi": 0.0486, "prioritas": 0.0429}
MC_TOPIK = [1, 4, 6, 0, 7, 24, 2, 9, 11, 10, 8]   # sama dengan Gambar 4.3
Q12_TOPIK = [1, 4, 6, 7, 0, 2]                     # sama dengan slide 16
REKOM_AKHIR = [1, 4, 6]

def gaya():
    """Dipanggil ulang setelah impor image_bab3 (modul itu mengubah rcParams)."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT, "font.size": 11, "hatch.linewidth": 0.6,
        "text.color": PALET["teks"], "axes.labelcolor": PALET["teks"],
        "xtick.color": PALET["teks"], "ytick.color": PALET["teks"],
        "axes.edgecolor": PALET["teks"], "axes.spines.top": False, "axes.spines.right": False,
        "savefig.bbox": "standard",
    })


gaya()


def folder_dan_bobot():
    arg = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    try:
        app = Path(__file__).resolve().parents[1]          # .../app
        sys.path.insert(0, str(app / "topic_modeling"))
        sys.path.insert(0, str(app / "criteria"))
        import score_topics as st
        w = st.bobot_global()
        d = Path(arg["folder"]) if "folder" in arg else st.tm_mod.dir_hasil(st.tm_mod.MODEL_FINAL)
    except Exception as e:  # tanpa score_topics: pakai folder= dan bobot cadangan
        if "folder" not in arg:
            sys.exit(f"Tidak bisa impor score_topics ({e}). Jalankan dengan folder=<folder topik E5>.")
        print(f"[i] score_topics tidak diimpor ({e}); memakai bobot cadangan.")
        w, d = BOBOT_CADANGAN, Path(arg["folder"])
    return Path(d), w


def nama(t, df):
    return f"T{t} {NAMA_EN.get(t, df.loc[t, 'nama'])}"


def rapikan(ax, sumbu="x"):
    ax.grid(axis=sumbu, color=PALET["garis"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def simpan(fig, out, nama_file):
    out.mkdir(exist_ok=True)
    fig.savefig(out / nama_file, dpi=DPI, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("  ", out / nama_file)


def slide09(sk, w, out):
    top = sk.sort_values("peringkat").head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.5))
    kiri = pd.Series(0.0, index=top.index)
    for k, lab, c in KRIT:
        v = w[k] * top[f"p_{k}"]
        ax.barh(range(len(top)), v, left=kiri, color=PALET[c], edgecolor="white", linewidth=0.6, height=0.68, label=lab)
        kiri += v
    for i, (t, r) in enumerate(top.iterrows()):
        ax.text(kiri[t] + 0.012, i, f"{r['skor_ahp']:.3f}", va="center", fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(top)), [nama(t, sk) for t in top.index])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Final score (weight × percentile)")
    rapikan(ax)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.42, -0.11), frameon=False, fontsize=9.5,
              handlelength=1.0, columnspacing=1.0)
    simpan(fig, out, "slide09_skor.png")
    beda = (kiri - top["skor_ahp"]).abs().max()
    print(f"     selisih maks jumlah segmen vs skor_ahp: {beda:.4f} (pembulatan persentil)")


def slide11(sk, out):
    t = [x for x in MC_TOPIK if x in sk.index][::-1]
    a = 100 * sk.loc[t, "mc_top5_sekitar_pakar"]
    b = 100 * sk.loc[t, "mc_top5_bobot_bebas"]
    fig, ax = plt.subplots(figsize=(8.4, 5.5))
    y = range(len(t))
    h = 0.38
    ax.barh([i + h / 2 for i in y], a, height=h, color=PALET["maroon"], label="Near the expert's weights")
    ax.barh([i - h / 2 for i in y], b, height=h, color=PALET["amber"], label="Fully random weights")
    for i in y:
        ax.text(a.iloc[i] + 1, i + h / 2, f"{a.iloc[i]:.0f}", va="center", fontsize=9)
        ax.text(b.iloc[i] + 1, i - h / 2, f"{b.iloc[i]:.0f}", va="center", fontsize=9)
    ax.set_yticks(list(y), [nama(x, sk) for x in t])
    ax.set_xlim(0, 108)
    ax.set_xlabel("% of 10,000 weight draws in which the topic is in the top 5")
    rapikan(ax)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.11), frameon=False, fontsize=10)
    simpan(fig, out, "slide11_montecarlo.png")


def slide16(pr, out):
    pct = 100 * pr["indeks_Scopus Q1-Q2"] / pr["n_paper"]
    med = pct.median()
    t = [x for x in Q12_TOPIK if x in pct.index]
    warna = [PALET["maroon"] if x in REKOM_AKHIR else PALET["amber"] if x == 2 else PALET["muted"] for x in t]
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.bar(range(len(t)), pct[t], color=warna, width=0.62)
    for i, x in enumerate(t):
        ax.text(i, pct[x] + 0.8, f"{pct[x]:.1f}%", ha="center", fontsize=10, fontweight="bold")
    ax.axhline(med, color=PALET["slate"], linestyle="--", linewidth=1.2)
    ax.text(-0.4, med + 0.8, f"median of 34 topics = {med:.1f}%", ha="left", fontsize=9.5, color=PALET["slate"])
    ax.set_xticks(range(len(t)), [f"T{x}" for x in t])
    ax.set_ylabel("% of 2021–2025 papers in Scopus Q1–Q2")
    ax.set_ylim(0, max(pct[t].max() * 1.15, med * 1.3))
    rapikan(ax, "y")
    simpan(fig, out, "slide16_q1q2.png")


# Slide 10: peta kuadran (versi slide Gambar 4.2). Offset label sama dengan image_bab4.py.
GESER = {5: (6, -13), 22: (-26, -18), 17: (-24, 7), 16: (9, -15), 28: (-8, 8), 30: (9, -15)}
KUADRAN = [("High opportunity, small team", 0.01, 0.99, "left", "top"),
           ("Strong on both sides", 0.99, 0.99, "right", "top"),
           ("Low on both sides", 0.01, 0.01, "left", "bottom"),
           ("Strong team, limited opportunity", 0.99, 0.01, "right", "bottom")]


def slide10(sk, w, out):
    d = sk.reset_index().sort_values("peringkat").reset_index(drop=True)
    d["campuran"] = d["campuran"].astype(str).str.lower().isin(["ya", "true", "1"])
    bukan = d[~d["campuran"]].reset_index(drop=True)
    lima = bukan.head(5)["topik"].tolist()
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    mx, my = d["internal_X"].median(), d["eksternal_Y"].median()
    ax.axvline(mx, color=PALET["grey"], linestyle="--", linewidth=1)
    ax.axhline(my, color=PALET["grey"], linestyle="--", linewidth=1)
    # garis batas lima besar: skor = wI*X + wE*Y, titik di kanan atas garis = lima besar
    wI = w["sdm"] + w["kum"] + w["sitasi"]
    wE = 1 - wI
    selisih = (wI * d["internal_X"] + wE * d["eksternal_Y"] - d["skor_ahp"]).abs().max()
    ada_garis = selisih < 0.01
    if ada_garis:
        c = (bukan.loc[4, "skor_ahp"] + bukan.loc[5, "skor_ahp"]) / 2
        xs = [i / 100 for i in range(0, 103)]
        ax.plot(xs, [(c - wI * x) / wE for x in xs], color=PALET["amber"], linewidth=1.6, zorder=2)
    else:
        print(f"     [!] skor_ahp != {wI:.2f}X + {wE:.2f}Y (selisih {selisih:.3f}); garis batas tidak digambar")
    for _, r in d.iterrows():
        utama = r["topik"] in lima
        if utama:
            ax.scatter(r["internal_X"], r["eksternal_Y"], s=70, color=PALET["maroon"], zorder=5)
        elif r["campuran"]:
            ax.scatter(r["internal_X"], r["eksternal_Y"], s=40, marker="x", color=PALET["grey"], zorder=5)
        else:
            ax.scatter(r["internal_X"], r["eksternal_Y"], s=34, facecolor=PALET["latar"], edgecolor=PALET["slate"],
                       linewidth=1, zorder=5)
        geser = r["topik"] in GESER
        ax.annotate(f"T{r['topik']}", (r["internal_X"], r["eksternal_Y"]), xytext=GESER.get(r["topik"], (3, 3)),
                    textcoords="offset points", fontsize=10.5 if utama else 8.5,
                    fontweight="bold" if utama else "normal", color=PALET["maroon"] if utama else PALET["teks"],
                    bbox=dict(facecolor=PALET["latar"], edgecolor="none", pad=0.3, alpha=0.85), zorder=4,
                    arrowprops=dict(arrowstyle="-", color=PALET["grey"], lw=0.6, shrinkA=0, shrinkB=3) if geser else None)
    for teks, x, y, ha, va in KUADRAN:
        ax.text(x, y, teks, transform=ax.transAxes, ha=ha, va=va, fontsize=10, style="italic", color=PALET["slate"])
    ax.set_xlabel("Internal strength (lecturers, credit points, citations)")
    ax.set_ylabel("External opportunity (uniqueness, trend, priority)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.tick_params(length=0)
    h = [plt.Line2D([], [], marker="o", linestyle="", color=PALET["maroon"], label="System recommendation"),
         plt.Line2D([], [], marker="o", linestyle="", markerfacecolor=PALET["latar"], markeredgecolor=PALET["slate"],
                    label="Other topic"),
         plt.Line2D([], [], marker="x", linestyle="", color=PALET["grey"], label="Mixed topic"),
         plt.Line2D([], [], linestyle="--", color=PALET["grey"], label="Median")]
    if ada_garis:
        h.append(plt.Line2D([], [], color=PALET["amber"], linewidth=1.6, label="Top-5 boundary (above right = top 5)"))
    ax.legend(handles=h, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=9.5)
    simpan(fig, out, "slide10_kuadran.png")


# ─────────────────────────────────────────────
# Backup: versi slide Gambar 5.1 (jumlah dosen vs keunikan)
# ─────────────────────────────────────────────
BAHASA_BACKUP = "id"   # "id" = gambar backup bahasa Indonesia (koma desimal); "en" = bahasa Inggris
ID = BAHASA_BACKUP == "id"


def tx(en, id_):
    return id_ if ID else en


def angka(x, d=0):
    """1,234.5 (en) atau 1.234,5 (id)"""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".") if ID else s


def fmt_sumbu(d=0):
    return matplotlib.ticker.FuncFormatter(lambda v, _: angka(v, d))


SIPIL_ARSITEKTUR = [3, 12, 14, 20, 21, 25, 26]   # sama dengan image_bab5.py
LABEL_LAIN = [33]


def backup_5_1(sk, out):
    d = sk.reset_index()
    d["campuran"] = d["campuran"].astype(str).str.lower().isin(["ya", "true", "1"])
    lima = d[~d["campuran"]].sort_values("peringkat").head(5)["topik"].tolist()
    med = d["sdm"].median()
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    ax.axvline(med, color=PALET["grey"], linestyle="--", linewidth=1, zorder=1)
    ax.text(med + 0.6, 1.075, tx(f"median team size ({med:g} lecturers)", f"median jumlah dosen ({angka(med, 1 if med % 1 else 0)})"), fontsize=9.5, color=PALET["slate"], va="bottom")
    for _, r in d.iterrows():
        t, x, y = r["topik"], r["sdm"], r["p_keunikan"]
        if t in lima:
            ax.scatter(x, y, s=70, color=PALET["maroon"], zorder=5)
            g = dict(fontsize=10.5, fontweight="bold", color=PALET["maroon"])
        elif t in SIPIL_ARSITEKTUR:
            ax.scatter(x, y, s=62, marker="^", color=PALET["amber"], edgecolor=PALET["slate"], linewidth=0.8, zorder=5)
            g = dict(fontsize=9.5)
        else:
            ax.scatter(x, y, s=30, facecolor=PALET["latar"], edgecolor=PALET["grey"], linewidth=1, zorder=4)
            if t not in LABEL_LAIN:
                continue
            g = dict(fontsize=9, color=PALET["slate"])
        ax.annotate(f"T{t}", (x, y), xytext=(4, 3), textcoords="offset points", zorder=4.5,
                    bbox=dict(facecolor=PALET["latar"], edgecolor="none", pad=0.3, alpha=0.85), **g)
    ax.text(0.02, 0.995, tx("Unique, but small team", "Unik, tetapi tim kecil"), transform=ax.transAxes, ha="left", va="top",
            fontsize=10, style="italic", color=PALET["slate"])
    ax.text(0.98, 0.17, tx("Large team, less unique", "Tim besar, kurang unik"), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, style="italic", color=PALET["slate"])
    ax.set_xlabel(tx("Lecturers publishing in the topic", "Jumlah dosen yang meneliti topik (Kekuatan SDM)"))
    ax.set_ylabel(tx("Uniqueness vs existing PUIs (percentile, 1 = most unique)",
                     "Keunikan terhadap PUI lain (persentil, 1 = paling unik)"))
    ax.set_xlim(0, d["sdm"].max() + 5)
    ax.set_ylim(-0.03, 1.13)
    ax.yaxis.set_major_formatter(fmt_sumbu(1))
    ax.tick_params(length=0)
    h = [plt.Line2D([], [], marker="o", linestyle="", color=PALET["maroon"], markersize=8, label=tx("System recommendation", "Rekomendasi utama")),
         plt.Line2D([], [], marker="^", linestyle="", markerfacecolor=PALET["amber"], markeredgecolor=PALET["slate"],
                    markersize=8, label=tx("Civil engineering & architecture", "Topik teknik sipil dan arsitektur")),
         plt.Line2D([], [], marker="o", linestyle="", markerfacecolor=PALET["latar"], markeredgecolor=PALET["grey"],
                    markersize=6, label=tx("Other topic", "Topik lain")),
         plt.Line2D([], [], linestyle="--", color=PALET["grey"], label=tx("Median team size", "Median jumlah dosen"))]
    ax.legend(handles=h, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9.5)
    simpan(fig, out, tx("backup_size_vs_uniqueness.png", "backup_dosen_vs_keunikan.png"))


# ─────────────────────────────────────────────
# Backup B4-B6: versi slide gambar Bab 3 (data dimuat lewat image_bab3.py, aturan hitung sama)
# ─────────────────────────────────────────────
KAT = ["scopus_q1q2", "scopus_q3q4", "sinta", "tidak_terindeks"]
KAT_EN = {"scopus_q1q2": "Scopus Q1–Q2", "scopus_q3q4": "Scopus Q3–Q4", "sinta": "SINTA S1–S6",
          "tidak_terindeks": "Not indexed"}
KAT_ID = {**KAT_EN, "tidak_terindeks": "Tidak terindeks"}


def kat_label(k):
    return (KAT_ID if ID else KAT_EN)[k]
KAT_WARNA = {"scopus_q1q2": "maroon", "scopus_q3q4": "rose", "sinta": "amber", "tidak_terindeks": "sand"}


def b5_per_tahun(df, out, tahun=range(2021, 2027)):
    th = pd.crosstab(df["tahun_bersih"], df["indeks"]).reindex(columns=KAT, fill_value=0)
    th = th.loc[[str(y) for y in tahun if str(y) in th.index]]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bawah = pd.Series(0, index=th.index)
    for k in KAT:
        ax.bar(range(len(th)), th[k], bottom=bawah, color=PALET[KAT_WARNA[k]], edgecolor="white", linewidth=0.6,
               width=0.65, label=kat_label(k))
        bawah += th[k]
    for i, v in enumerate(bawah):
        ax.text(i, v + bawah.max() * 0.015, angka(v), ha="center", fontsize=10, fontweight="bold")
    akhir = str(max(tahun))
    ax.set_xticks(range(len(th)), [f"{y}\n{tx('(to Sept.)', '(s.d. Sept.)')}" if y == akhir else y for y in th.index])
    ax.set_ylabel(tx("Papers", "Jumlah paper"))
    ax.yaxis.set_major_formatter(fmt_sumbu())
    ax.set_ylim(0, bawah.max() * 1.15)
    ax.grid(axis="y", color=PALET["garis"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9.5)
    simpan(fig, out, tx("B5_papers_per_year.png", "B5_paper_per_tahun.png"))


def b5_indeks_prodi(tp, out, min_paper=10):
    from matplotlib.colors import LinearSegmentedColormap
    t = tp[tp["n_paper_penuh"] >= min_paper].sort_values("n_paper_penuh", ascending=False)
    m = t[KAT].div(t["n_paper_penuh"], axis=0).mul(100).values
    cmap = LinearSegmentedColormap.from_list("palet", ["#FFFFFF", PALET["amber"], PALET["maroon"]])
    fig, ax = plt.subplots(figsize=(7.0, 0.27 * len(t) + 1.4))
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(KAT)), [kat_label(k) for k in KAT], fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(t)), [f"{u} (n={n})" for u, n in zip(t.index, t["n_paper_penuh"])], fontsize=9)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=8.5,
                    color="white" if m[i, j] >= 55 else PALET["teks"])
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(tx("% of the program's papers (each row = 100%)", "% paper prodi (tiap baris = 100%)"))
    cb.outline.set_visible(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    simpan(fig, out, tx("B5_index_by_program.png", "B5_indeks_per_prodi.png"))


def b6_rasio(tp, out, tot_p, tot_d):
    # Rasio dihitung ulang TANPA membulatkan persen dulu (image_bab3.py membulatkan pct ke 1 desimal sebelum
    # membagi, sehingga MM jadi 4,08). Hasil ini sama dengan Gambar 3.4 buku final: MM 3,95; DIM 3,01; F&I 2,74.
    tp = tp.copy()
    tp["rasio_representasi"] = (tp["n_paper_pecahan"] / tot_p) / (tp["n_dosen"] / tot_d)
    tp.loc[tp["n_dosen"] == 0, "rasio_representasi"] = float("nan")
    t = tp.dropna(subset=["rasio_representasi"]).sort_values("rasio_representasi")
    print(f"     rasio teratas: " + ", ".join(f"{u} {v:.2f}" for u, v in t["rasio_representasi"].iloc[::-1][:3].items())
          + " (buku: Magister Manajemen 3.95, Doktor Ilmu Manajemen 3.01, Finance and Investment 2.74)")
    fig, ax = plt.subplots(figsize=(7.4, 0.27 * len(t) + 1.2))
    for y, (u, r) in enumerate(t.iterrows()):
        v = round(r.rasio_representasi, 2)   # warna mengikuti angka yang tertulis (Tax Accounting 1.50 = ≥ 1.5, sama dgn buku)
        c = PALET["maroon"] if v >= 1.5 else (PALET["sand"] if v <= 0.5 else PALET["grey"])
        ax.barh(y, v, color=c, height=0.7)
        np_, nd = round(r.n_paper_pecahan), int(r.n_dosen)
        lab = tx(f"{v:.2f}  ({np_:,} paper{'s' if np_ != 1 else ''}, {nd} lecturer{'s' if nd != 1 else ''})",
                 f"{angka(v, 2)}  ({angka(np_)} paper, {nd} dosen)")
        ax.text(v + 0.04, y, lab,
                va="center", fontsize=8.5, zorder=3, bbox=dict(facecolor=PALET["latar"], edgecolor="none", pad=0.5))
    ax.axvline(1, color=PALET["slate"], linestyle="--", linewidth=1)
    ax.text(1.05, len(t) - 0.3, tx("line = paper share equals lecturer share", "garis = porsi paper sama dengan porsi dosen"), fontsize=9, va="bottom",
            color=PALET["slate"])
    ax.set_yticks(range(len(t)), t.index, fontsize=9)
    ax.set_ylim(-0.7, len(t) + 0.6)
    ax.set_xlim(0, t["rasio_representasi"].max() * 1.55)
    ax.set_xlabel(tx("Representation ratio = program's share of papers ÷ share of lecturers",
                     "Rasio representasi = porsi paper prodi ÷ porsi dosen prodi"))
    ax.tick_params(length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PALET["maroon"], label=f"≥ {angka(1.5, 1)}"),
                       Patch(color=PALET["grey"], label=f"{angka(0.5, 1)}–{angka(1.5, 1)}"),
                       Patch(color=PALET["sand"], label=f"≤ {angka(0.5, 1)}")], title=tx("Ratio", "Rasio"), frameon=False, loc="lower right")
    simpan(fig, out, tx("B6_representation_ratio.png", "B6_rasio_representasi.png"))


def b6_lorenz(df, dosen, out, norm_nama, gini):
    from collections import Counter
    import numpy as np
    cnt = Counter(norm_nama(n) for ds in df["daftar_dosen"] for n in ds)
    n = dosen["Nama"].map(lambda x: cnt.get(norm_nama(x), 0)).to_numpy()
    x = np.sort(n)
    kum = np.concatenate([[0], np.cumsum(x) / x.sum()])
    pop = np.linspace(0, 1, len(kum))
    g = gini(n)
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.plot([0, 1], [0, 1], color=PALET["grey"], linestyle="--", linewidth=1.2, label=tx("If every lecturer were equally productive", "Bila semua dosen sama produktif"))
    ax.plot(pop, kum, color=PALET["maroon"], linewidth=2.2, label=f"{tx('UKP', 'Kondisi UKP')} (Gini = {angka(g, 3)})")
    ax.fill_between(pop, kum, pop, color=PALET["amber"], alpha=0.35)
    y80, y50 = float(np.interp(0.8, pop, kum)), float(np.interp(0.5, pop, kum))
    for xv, yv in ((0.8, y80), (0.5, y50)):
        ax.plot([xv, xv], [0, yv], color=PALET["slate"], linewidth=0.8, linestyle=":")
        ax.plot(xv, yv, "o", color=PALET["maroon"], markersize=5)
    ax.annotate(tx(f"Top 20% of lecturers\nhold {100 * (1 - y80):.0f}% of authorship credit",
                   f"20% dosen terproduktif\nmenulis {100 * (1 - y80):.0f}% kredit"), xy=(0.8, y80),
                xytext=(0.03, 0.62), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=PALET["slate"], lw=0.8))
    ax.annotate(tx(f"Bottom 50%\nhold only {100 * y50:.0f}%", f"50% dosen terbawah\nhanya {100 * y50:.0f}% kredit"), xy=(0.5, y50), xytext=(0.03, 0.40), fontsize=9.5,
                arrowprops=dict(arrowstyle="-", color=PALET["slate"], lw=0.8))
    ax.set_xlabel(tx("Cumulative share of lecturers (fewest papers first)",
                     "Proporsi kumulatif dosen (urut paper paling sedikit)"))
    ax.set_ylabel(tx("Cumulative share of authorship credit", "Proporsi kumulatif kredit kepenulisan"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(fmt_sumbu(1))
    ax.yaxis.set_major_formatter(fmt_sumbu(1))
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    simpan(fig, out, tx("B6_lorenz.png", "B6_kurva_lorenz.png"))


def b4_bahasa(df, out):
    ab = df["bahasa_abs"].value_counts()
    ju = df["bahasa_judul_asli"].replace("", "tidak_diproses").str.lower().value_counts() \
        if "bahasa_judul_asli" in df.columns else pd.Series(dtype=int)
    tidak_abs = ["tanpa_abstrak", "lain:tidak_diproses", "tidak_diketahui"]
    a = [int(ab.get("en", 0)), int(ab.get("id", 0)), int(ab.get("bilingual", 0)),
         int(sum(ab.get(k, 0) for k in tidak_abs)),
         int(ab.drop(["en", "id", "bilingual"] + tidak_abs, errors="ignore").sum())]
    j = [int(ju.get("en", 0)), int(ju.get("id", 0)), 0, int(ju.get("tidak_diproses", 0)),
         int(ju.drop(["en", "id", "tidak_diproses"], errors="ignore").sum())]
    kat = tx(["English", "Indonesian", "Bilingual", "Not detected /\nno abstract", "Other"],
             ["Inggris", "Indonesia", "Bilingual", "Tidak\ndideteksi /\ntanpa abstrak", "Bahasa\nlain"])
    n = len(df)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = range(len(kat))
    b1 = ax.bar([i - 0.2 for i in x], j, 0.4, color=PALET["amber"], label=tx("Title", "Judul"))
    b2 = ax.bar([i + 0.2 for i in x], a, 0.4, color=PALET["maroon"], label=tx("Abstract", "Abstrak"))
    top = max(a + j)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            lab = f"{angka(v)}\n({angka(100 * v / n, 1)}%)" if v >= 0.01 * n else (f"{v:.0f}" if v > 0 else "")
            if lab:
                ax.text(b.get_x() + b.get_width() / 2, v + top * 0.012, lab, ha="center", fontsize=8.5)
    ax.text(2 - 0.2, top * 0.012, "–", ha="center", fontsize=9)
    ax.set_xticks(list(x), kat)
    ax.set_ylabel(tx("Papers", "Jumlah paper"))
    ax.yaxis.set_major_formatter(fmt_sumbu())
    ax.set_ylim(0, top * 1.22)
    ax.grid(axis="y", color=PALET["garis"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False)
    simpan(fig, out, tx("B4_language.png", "B4_bahasa.png"))


def backup_bab3(out):
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import image_bab3 as b3
    except BaseException as e:   # SystemExit dari find_base_dir juga ditangkap
        print(f"  [i] gambar Bab 3 dilewati: image_bab3 tidak bisa diimpor ({e})")
        return
    gaya()
    full, df, dosen, alur = b3.muat()
    tp = b3.tabel_prodi(df, dosen)
    print(f"  korpus analisis Bab 3: {len(df)} paper (harus 2.247)")
    if "bahasa_abs" in df.columns:
        b4_bahasa(df, out)
    b5_per_tahun(df, out, range(b3.TAHUN_MIN, b3.TAHUN_MAX + 1))
    b5_indeks_prodi(tp, out, b3.MIN_PAPER)
    b6_lorenz(df, dosen, out, b3.norm_nama, b3.gini)
    b6_rasio(tp, out, len(df), dosen.groupby("Unit").size().sum())


def main():
    d, w = folder_dan_bobot()
    sk = pd.read_csv(d / "skor_topik.csv", encoding="utf-8-sig").set_index("topik")
    pr = pd.read_csv(d / "profil_topik.csv", encoding="utf-8-sig").set_index("topik")
    out = d / "gambar_slide"
    print(f"Folder: {d}")
    print("Cek angka: T1 skor", f"{sk.loc[1, 'skor_ahp']:.3f}", "| peringkat 1-5:",
          ", ".join(f"T{t}" for t in sk.sort_values("peringkat").index[:5]))
    slide09(sk, w, out)
    slide11(sk, out)
    slide16(pr, out)
    slide10(sk, w, out)
    backup_5_1(sk, out)
    backup_bab3(out)


if __name__ == "__main__":
    main()