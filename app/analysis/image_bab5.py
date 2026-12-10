"""
app/analysis/image_bab5.py   (HANYA MEMBACA, tidak mengubah data apa pun)
v1.1 (13 Nov 2026): T33 diberi label karena dirujuk di 5.3.2
v1.0 (13 Nov 2026)

Gambar 5.1 Jumlah Dosen dan Keunikan Topik
  Pesan 5 detik: rekomendasi utama ada di kanan garis median jumlah dosen (tim besar),
  sedangkan semua topik teknik sipil dan arsitektur ada di kiri (tim kecil), walaupun
  sebagian termasuk yang paling unik.
  Gaya sama dengan image_bab4.py: abu-abu, penanda berbeda bentuk (pedoman 2.7 b), desimal koma,
  tanpa judul di dalam gambar.

Jalankan dari folder analysis:  python image_bab5.py
Input : data/topik/skor_topik.csv (run 12 Nov 2026 18:43)
Output: data/review/bab5/gambar/gambar_5_1.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "topik").exists():
            return p
    raise SystemExit(f"Tidak menemukan folder data/topik di atas {start}")


BASE = find_base_dir(Path(__file__).resolve())
SKOR = BASE / "data" / "topik" / "skor_topik.csv"
OUT = BASE / "data" / "review" / "bab5" / "gambar"

DPI = 300
ABU = ["#262626", "#5e5e5e", "#969696", "#c8c8c8", "#e8e8e8"]
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": DPI,
})
KOMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

# Topik teknik sipil dan arsitektur (prodi teratas Teknik Sipil / Arsitektur), dibahas di subbab 5.5.2
SIPIL_ARSITEKTUR = [3, 12, 14, 20, 21, 25, 26]
# geser label (titik) supaya tidak bertumpuk; topik di sini diberi garis penunjuk
GESER = {}
# topik lain yang disebut di teks Bab 5 (T33 = contoh topik paling unik tetapi sempit, subbab 5.3.2)
LABEL_LAIN = [33]


def main():
    d = pd.read_csv(SKOR)
    d["campuran"] = d["campuran"].astype(str).str.lower().isin(["ya", "true", "1"])
    lima = d[~d["campuran"]].sort_values("peringkat").head(5)["topik"].tolist()
    med = d["sdm"].median()
    print(f"skor_topik.csv: {len(d)} topik; lima rekomendasi {lima}; median jumlah dosen {med:g}")

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.axvline(med, color=ABU[2], linestyle="--", linewidth=0.8, zorder=1)
    ax.text(med + 0.6, 1.045, f"median jumlah dosen ({koma(med)})", fontsize=7.5, color=ABU[1], va="bottom")

    for _, r in d.iterrows():
        t, x, y = r["topik"], r["sdm"], r["p_keunikan"]
        if t in lima:
            ax.scatter(x, y, s=55, color=ABU[0], zorder=5)
            gaya = dict(fontsize=8, fontweight="bold")
        elif t in SIPIL_ARSITEKTUR:
            ax.scatter(x, y, s=48, marker="^", facecolor=ABU[3], edgecolor=ABU[0], linewidth=0.8, zorder=5)
            gaya = dict(fontsize=7.5)
        else:
            ax.scatter(x, y, s=22, facecolor="white", edgecolor=ABU[2], linewidth=0.8, zorder=4)
            if t not in LABEL_LAIN:
                continue                               # topik lain tanpa label supaya gambar bersih
            gaya = dict(fontsize=7, color=ABU[1])
        geser = GESER.get(t, (4, 3))
        ax.annotate(f"T{t}", (x, y), xytext=geser, textcoords="offset points", zorder=4.5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color=ABU[2], lw=0.5, shrinkA=0, shrinkB=3) if t in GESER else None,
                    **gaya)

    # keterangan arti kiri atas
    ax.text(0.02, 0.995, "Unik, tetapi tim kecil", transform=ax.transAxes, ha="left", va="top",
            fontsize=8.5, style="italic", color=ABU[1])
    ax.text(0.98, 0.17, "Tim besar, kurang unik", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, style="italic", color=ABU[1])

    ax.set_xlabel("Jumlah dosen yang meneliti topik (Kekuatan SDM)")
    ax.set_ylabel("Keunikan terhadap PUI lain (persentil, 1 = paling unik)")
    ax.set_xlim(0, d["sdm"].max() + 5)
    ax.set_ylim(-0.03, 1.13)
    ax.yaxis.set_major_formatter(KOMA)
    h = [plt.Line2D([], [], marker="o", linestyle="", color=ABU[0], markersize=7, label="Rekomendasi utama"),
         plt.Line2D([], [], marker="^", linestyle="", markerfacecolor=ABU[3], markeredgecolor=ABU[0], markersize=7,
                    label="Topik teknik sipil dan arsitektur"),
         plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=ABU[2], markersize=5,
                    label="Topik lain"),
         plt.Line2D([], [], linestyle="--", color=ABU[2], label="Median jumlah dosen")]
    ax.legend(handles=h, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7.5)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "gambar_5_1.png", facecolor="white")
    plt.close(fig)
    print("  gambar:", OUT / "gambar_5_1.png")
    s = d[d["topik"].isin(SIPIL_ARSITEKTUR)]
    print(f"  topik sipil/arsitektur: jumlah dosen {int(s['sdm'].min())}–{int(s['sdm'].max())}, "
          f"{(s['p_keunikan'] >= 0.75).sum()} dari {len(s)} di kuartil keunikan teratas")


def koma(x):
    return f"{x:g}".replace(".", ",")


if __name__ == "__main__":
    main()