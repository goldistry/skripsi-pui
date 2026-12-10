"""
app/analysis/image_bab4.py   (HANYA MEMBACA, tidak mengubah data apa pun)
v1.4b (13 Nov 2026): label T5 dipindah ke kanan bawah (sebelumnya tertutup latar label T10);
v1.4 (13 Nov 2026): label 4.2 diberi latar putih (tidak tertimpa garis batas); kotak legenda 4.1 diperbesar
v1.3 (13 Nov 2026): Gambar 4.2 diberi garis batas lima besar + nama kuadran netral + garis penunjuk label;
      Gambar 4.3 urut sesuai persentase lalu peringkat utama, nilai 0% ditulis; Gambar 4.4 nama skenario = Tabel 4.9
v1.2 (13 Nov 2026): nama topik panjang dipecah dua baris (tidak dipotong); Monte Carlo < 0,5% ditulis "<1%"
v1.1 (13 Nov 2026): menggantikan gambar_bab4.py
  - gaya sama dengan image_bab3.py v1.5: abu-abu + arsiran (pedoman 2.7 b), desimal koma, tanpa judul di dalam gambar
  - Gambar 4.1: tiap kriteria punya arsiran sendiri, bobot ditulis di legenda, garis batas lima rekomendasi
  - Gambar 4.2: rekomendasi utama diberi label tebal
  - Gambar 4.3: persentase ditulis di ujung batang, nama rekomendasi utama ditebalkan
  - Gambar 4.4: daerah "di luar lima besar" diarsir supaya langsung terlihat skenario yang menggeser kandidat

Jalankan dari folder analysis:  python image_bab4.py
Input : data/topik/skor_topik.csv (hasil score_topics.py, model E5, run 12 Nov 2026 18:43)
Output: data/review/bab4/gambar/gambar_4_1.png ... gambar_4_4.png

Gambar 4.4 memakai peringkat per skenario yang ditulis di bawah (sama dengan Tabel 4.9 / sheet T4.13).
Kalau score_topics.py dijalankan ulang dan hasilnya berubah, perbarui PERINGKAT_SKENARIO.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "topik").exists():
            return p
    raise SystemExit(f"Tidak menemukan folder data/topik di atas {start}")


BASE = find_base_dir(Path(__file__).resolve())
SKOR = BASE / "data" / "topik" / "skor_topik.csv"
OUT = BASE / "data" / "review" / "bab4" / "gambar"

DPI = 300
ABU = ["#262626", "#5e5e5e", "#969696", "#c8c8c8", "#e8e8e8"]
GARIS = ABU[0]
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": DPI,
    "hatch.linewidth": 0.6,
})

# Bobot global AHP (Tabel 4.6). Urutan = kekuatan internal dulu, lalu peluang eksternal.
BOBOT = {"p_sdm": 0.4384, "p_kum": 0.1130, "p_sitasi": 0.0486,
         "p_keunikan": 0.2390, "p_tren": 0.1181, "p_prioritas": 0.0429}
assert abs(sum(BOBOT.values()) - 1) < 1e-3
LABEL = {"p_sdm": "Kekuatan SDM", "p_kum": "Angka Kredit", "p_sitasi": "Sitasi",
         "p_keunikan": "Keunikan", "p_tren": "Tren Minat Riset", "p_prioritas": "Prioritas Nasional"}
# (warna isi, arsiran): internal = gelap/padat, eksternal = terang/berarsir
GAYA = {"p_sdm": (ABU[0], None), "p_kum": (ABU[1], "//"), "p_sitasi": (ABU[2], ".."),
        "p_keunikan": (ABU[3], "xx"), "p_tren": (ABU[4], "\\\\"), "p_prioritas": ("white", "--")}


def koma(x, d=1) -> str:
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


KOMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def potong(t, n=46):
    return t if len(t) <= n else t[: n - 1] + "…"


def bungkus(t, n=48):
    """Nama topik sampai n huruf tetap satu baris; yang lebih panjang dipecah jadi dua baris seimbang (v1.2)."""
    import textwrap
    if len(t) <= n:
        return t
    baris = textwrap.wrap(t, len(t) // 2 + 6)
    return "\n".join(baris[:2]) if len(baris) <= 2 else baris[0] + "\n" + potong(" ".join(baris[1:]), n)


def simpan(fig, nama):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / nama, facecolor="white")
    plt.close(fig)
    print("  gambar:", nama)


def muat() -> pd.DataFrame:
    d = pd.read_csv(SKOR).sort_values("peringkat").reset_index(drop=True)
    d["label"] = "T" + d["topik"].astype(str) + " " + d["nama"].astype(str)
    d["campuran"] = d["campuran"].astype(str).str.lower().isin(["ya", "true", "1"])
    return d


def lima_rekomendasi(d) -> list:
    return d[~d["campuran"]].head(5)["topik"].tolist()


# ─────────────────────────────────────────────
# Gambar 4.1 Skor akhir dan komposisi kriteria sepuluh topik teratas
# ─────────────────────────────────────────────
def gambar_4_1(d):
    t10 = d.head(10).iloc[::-1].reset_index(drop=True)
    lima = lima_rekomendasi(d)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    kiri = np.zeros(len(t10))
    for k, w in BOBOT.items():
        warna, arsir = GAYA[k]
        nilai = (t10[k] * w).to_numpy()
        ax.barh(range(len(t10)), nilai, left=kiri, color=warna, edgecolor=GARIS, linewidth=0.5, hatch=arsir,
                label=f"{LABEL[k]} ({koma(w, 3)})")
        kiri += nilai
    for y, (s, x) in enumerate(zip(t10["skor_ahp"], kiri)):
        ax.text(x + 0.01, y, koma(s, 3), va="center", fontsize=8)
    ax.set_yticks(range(len(t10)), [bungkus(x) for x in t10["label"]])
    for tk, top in zip(ax.get_yticklabels(), t10["topik"]):
        if top in lima:
            tk.set_fontweight("bold")
    # garis batas lima rekomendasi utama (sepuluh teratas tidak memuat topik campuran)
    n_luar = sum(1 for t in t10["topik"] if t not in lima)
    ax.axhline(n_luar - 0.5, color=ABU[1], linestyle="--", linewidth=0.8)
    ax.text(0.99, n_luar - 0.45, "rekomendasi utama ↑", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=7.5, color=ABU[1])
    ax.set_xlabel("Skor akhir = jumlah (bobot × persentil) keenam kriteria; bobot ditulis di legenda")
    ax.set_xlim(0, 1.0)
    ax.xaxis.set_major_formatter(KOMA)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.12), fontsize=7.5,
              handlelength=3.0, handleheight=1.5)   # kotak legenda besar supaya arsiran terbaca
    simpan(fig, "gambar_4_1.png")


# ─────────────────────────────────────────────
# Gambar 4.2 Peta kuadran
# ─────────────────────────────────────────────
GESER = {5: (6, -13), 22: (-26, -18), 17: (-24, 7), 16: (9, -15), 28: (-8, 8), 30: (9, -15)}   # diberi garis penunjuk   # hindari label bertumpuk


def gambar_4_2(d):
    lima = lima_rekomendasi(d)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    mx, my = d["internal_X"].median(), d["eksternal_Y"].median()
    ax.axvline(mx, color=ABU[2], linestyle="--", linewidth=0.8)
    ax.axhline(my, color=ABU[2], linestyle="--", linewidth=0.8)
    for _, r in d.iterrows():
        utama = r["topik"] in lima
        if utama:
            ax.scatter(r["internal_X"], r["eksternal_Y"], s=50, color=ABU[0], zorder=5)
        elif r["campuran"]:
            ax.scatter(r["internal_X"], r["eksternal_Y"], s=30, marker="x", color=ABU[1], zorder=5)
        else:
            ax.scatter(r["internal_X"], r["eksternal_Y"], s=26, facecolor="white", edgecolor=ABU[1], zorder=5)
        geser = r["topik"] in GESER
        ax.annotate(f"T{r['topik']}", (r["internal_X"], r["eksternal_Y"]), xytext=GESER.get(r["topik"], (3, 3)),
                    textcoords="offset points", fontsize=8 if utama else 7, fontweight="bold" if utama else "normal",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85), zorder=4,
                    arrowprops=dict(arrowstyle="-", color=ABU[2], lw=0.5, shrinkA=0, shrinkB=3) if geser else None)
    # garis batas lima besar: skor akhir = wI*X + wE*Y, jadi titik di kanan atas garis = masuk lima besar
    wI = BOBOT["p_sdm"] + BOBOT["p_kum"] + BOBOT["p_sitasi"]
    wE = 1 - wI
    selisih = (wI * d["internal_X"] + wE * d["eksternal_Y"] - d["skor_ahp"]).abs().max()
    bukan_campuran = d[~d["campuran"]].reset_index(drop=True)
    c = (bukan_campuran.loc[4, "skor_ahp"] + bukan_campuran.loc[5, "skor_ahp"]) / 2
    ada_garis = selisih < 0.01
    if ada_garis:
        xs = np.linspace(0, 1.02, 200)
        ax.plot(xs, (c - wI * xs) / wE, color=ABU[0], linewidth=0.9, linestyle=(0, (5, 2, 1, 2)), zorder=2)
    else:
        print(f"  PERINGATAN 4.2: skor_ahp != {wI:.2f}X + {wE:.2f}Y (selisih maks {selisih:.3f}); garis batas tidak digambar")
    for teks, x, y, ha, va in [("Peluang tinggi, SDM terbatas", 0.01, 0.99, "left", "top"),
                               ("Kuat di kedua sisi", 0.99, 0.99, "right", "top"),
                               ("Lemah di kedua sisi", 0.01, 0.01, "left", "bottom"),
                               ("SDM kuat, peluang terbatas", 0.99, 0.01, "right", "bottom")]:
        ax.text(x, y, teks, transform=ax.transAxes, ha=ha, va=va, fontsize=8.5, style="italic", color=ABU[1])
    ax.set_xlabel("Kekuatan internal (SDM, angka kredit, sitasi) →")
    ax.set_ylabel("Peluang eksternal (keunikan, tren, prioritas nasional) →")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(KOMA)
    ax.yaxis.set_major_formatter(KOMA)
    h = [plt.Line2D([], [], marker="o", linestyle="", color=ABU[0], label="Rekomendasi utama"),
         plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=ABU[1], label="Topik lain"),
         plt.Line2D([], [], marker="x", linestyle="", color=ABU[1], label="Topik campuran"),
         plt.Line2D([], [], linestyle="--", color=ABU[2], label="Median")]
    if ada_garis:
        h.append(plt.Line2D([], [], linestyle=(0, (5, 2, 1, 2)), color=ABU[0],
                            label="Batas lima besar (titik di kanan atas garis = lima besar)"))
    ax.legend(handles=h, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=7.5)
    simpan(fig, "gambar_4_2.png")


# ─────────────────────────────────────────────
# Gambar 4.3 Frekuensi masuk lima besar pada simulasi Monte Carlo
# ─────────────────────────────────────────────
def gambar_4_3(d):
    lima = lima_rekomendasi(d)
    m = d[(d["mc_top5_sekitar_pakar"] > 0.01) | (d["mc_top5_bobot_bebas"] > 0.10)].copy()
    # urut: persentase bobot sekitar pakar (dibulatkan seperti label); bila sama, peringkat utama lebih tinggi di atas
    m["_pct"] = (m["mc_top5_sekitar_pakar"] * 100).round()
    m = m.sort_values(["_pct", "peringkat"], ascending=[True, False]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 0.40 * len(m) + 1.0))
    y = np.arange(len(m))
    tg = 0.38
    b1 = ax.barh(y + tg / 2, m["mc_top5_sekitar_pakar"] * 100, height=tg, color=ABU[0], edgecolor=GARIS,
                 linewidth=0.4, label="Bobot di sekitar penilaian pakar")
    b2 = ax.barh(y - tg / 2, m["mc_top5_bobot_bebas"] * 100, height=tg, color=ABU[4], edgecolor=GARIS,
                 linewidth=0.4, hatch="//", label="Bobot bebas")
    for bars in (b1, b2):
        for b in bars:
            w = b.get_width()             # 0 ditulis "0%" supaya tidak dikira data hilang; di bawah 0,5% ditulis "<1%"
            teks = "0%" if w == 0 else (f"{w:.0f}%" if w >= 0.5 else "<1%")
            ax.text(w + 1, b.get_y() + b.get_height() / 2, teks, va="center", fontsize=6.5)
    ax.set_yticks(y, [bungkus(x) for x in m["label"]])
    for tk, top in zip(ax.get_yticklabels(), m["topik"]):
        if top in lima:
            tk.set_fontweight("bold")
    ax.set_xlabel("Persentase dari 10.000 simulasi yang menempatkan topik di lima besar")
    ax.set_xlim(0, 112)
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    simpan(fig, "gambar_4_3.png")


# ─────────────────────────────────────────────
# Gambar 4.4 Peringkat lima rekomendasi pada setiap skenario (run 12 Nov 2026 18:43, = Tabel 4.9)
# ─────────────────────────────────────────────
SKENARIO = ["Skor utama", "SDM ≥ 2 paper", "Prioritas cosine tertinggi", "Prioritas teks topik saja", "PUI nama saja",
            "Tanpa sitasi", "Tren Indonesia", "Dengan PkM", "Termasuk paper 2026", "Tanpa jurnal internal UKP",
            "Sitasi diganti h-index topik", "h-index ditambahkan",
            "Mutu = rata-rata angka kredit per paper", "Mutu = porsi paper Q1–Q2"]   # sama persis dengan Tabel 4.9
PERINGKAT_SKENARIO = {               # urutan sesuai SKENARIO
    "T1": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    "T4": [2, 2, 2, 2, 3, 2, 2, 2, 2, 2, 2, 2, 3, 3],
    "T6": [3, 3, 3, 3, 4, 3, 3, 3, 4, 8, 3, 3, 7, 7],
    "T7": [4, 5, 5, 4, 5, 4, 4, 4, 3, 3, 5, 4, 6, 4],
    "T0": [5, 4, 4, 5, 2, 5, 8, 5, 8, 5, 4, 5, 8, 8],
}
GAYA_GARIS = {"T1": ("o", "-", ABU[0]), "T4": ("s", "-", ABU[1]), "T6": ("^", "--", ABU[0]),
              "T7": ("D", ":", ABU[1]), "T0": ("v", "-.", ABU[2])}


def gambar_4_4(d):
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    x = np.arange(len(SKENARIO))
    ax.axhspan(5.5, 8.7, color=ABU[4], zorder=0)
    ax.text(-0.4, 8.45, "di luar lima besar", fontsize=7.5, color=ABU[1], ha="left", va="bottom")
    for t, pr in PERINGKAT_SKENARIO.items():
        mk, ls, c = GAYA_GARIS[t]
        nama = d.loc[d["topik"] == int(t[1:]), "nama"]
        nama = nama.iloc[0] if len(nama) else ""
        ax.plot(x, pr, marker=mk, linestyle=ls, color=c, markersize=5, linewidth=1, label=potong(f"{t} {nama}", 52),
                zorder=3)
    ax.set_xticks(x, SKENARIO, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylim(8.7, 0.4)
    ax.set_yticks(range(1, 9))
    ax.set_ylabel("Peringkat (1 = teratas)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.68), ncol=2, fontsize=7.5)
    simpan(fig, "gambar_4_4.png")


def main():
    d = muat()
    print(f"skor_topik.csv: {len(d)} topik (harus 34); lima rekomendasi: {lima_rekomendasi(d)}")
    gambar_4_1(d)
    gambar_4_2(d)
    gambar_4_3(d)
    gambar_4_4(d)
    print(f"Gambar: {OUT}")


if __name__ == "__main__":
    main()