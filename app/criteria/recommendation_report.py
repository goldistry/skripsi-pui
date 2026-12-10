"""
app/criteria/recommendation_report.py   v1.2.0
(jalankan SETELAH score_topics.py untuk model yang sama; mode banding opsional tapi disarankan)

Riwayat:
  v1.1.5 (12 Nov 2026) kolaborasi lintas prodi dihitung per kelompok prodi; S1-S3 sejenis digabung.
  v1.2.0 (13 Nov 2026) untuk Lampiran buku:
    - nama kuadran netral (Kuat di kedua sisi / SDM kuat, peluang terbatas / Peluang tinggi, SDM terbatas /
      Lemah di kedua sisi). Nama lama di skor_topik.csv diterjemahkan otomatis, jadi skor tidak perlu diulang;
      urutan topik insight tidak lagi bergantung pada urutan abjad nama kuadran;
    - porsi paper Scopus Q1-Q2 per topik + median semua topik (sama dengan Tabel 5.1, cek_mutu_publikasi.py);
    - istilah buku: kelompok prodi (bukan rumpun), UKP, "minimal" (bukan >=), en dash, antartopik;
    - judul "Laporan Rekomendasi", huruf Calibri 11 (pedoman), judul bagian 11 pt tebal;
    - tidak ada halaman kosong setelah topik terakhir.

PROFIL TOPIK + LAPORAN REKOMENDASI + GAMBAR PENDAMPING.
Semua isi laporan diambil dari data dengan templat tetap (tidak ada teks bebas), sehingga bisa dibuat ulang.

Isi laporan per topik:
  1. Identitas      : nama, bidang, kata kunci c-TF-IDF, deskripsi (Gemini, ditinjau peneliti), 3 judul khas
  2. Skor           : peringkat, skor AHP, nilai mentah + persentil tiap kriteria, Monte Carlo, kuadran
  3. SDM dan publikasi: jumlah dosen (minimal 1 dan 2 paper), 3 dosen dengan paper terbanyak, konsentrasi,
                      prodi asal, kolaborasi lintas kelompok prodi, kategori indeks, porsi Scopus Q1-Q2,
                      porsi jurnal internal UKP, paper per tahun 2021-2025 + kemiringan
  4. Posisi luar    : 3 PUI terdekat, 3 topik prioritas nasional terdekat
  5. Kekokohan      : pasangan SPECTER2, Jaccard, status, topik SPECTER2 'anak'
  6. Catatan analisis (opsional, dari catatan_analisis_laporan.csv)
Paper yang dihitung = paper riset (bukan PkM / dikecualikan) bertopik, terbit 2021-2025 (sama dengan skor).

Topik yang dimuat: 5 rekomendasi utama + topik insight (kuadran "Kuat di kedua sisi" / "Peluang tinggi, SDM
terbatas" di luar 5 besar, dan topik campuran yang masuk 5 besar). Argumen semua=1 -> semua topik.

Input : <folder topik>/skor_topik.csv, dokumen_topik.csv, nama_topik.csv, (kekokohan.csv), (catatan_analisis_laporan.csv)
Output: <folder topik>/recommendation_report.docx, profil_topik.csv,
        gambar_kuadran.png, gambar_montecarlo.png, gambar_komponen_skor.png
        (gambar di buku tetap dari image_bab4.py; tiga gambar ini hanya pendamping)
Perlu : pip install python-docx

Jalankan:  python recommendation_report.py              (model FINAL, e5q)
           python recommendation_report.py semua=1
           python recommendation_report.py model=specter2
"""

import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "topic_modeling"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import topic_modeling as tm_mod  # noqa: E402
import score_topics as st  # noqa: E402  (aturan & bobot yang sama)

FONT, UKURAN = "Calibri", 11
LABEL_INDEKS = ["Scopus Q1-Q2", "Scopus Q3-Q4", "SINTA S1-S2", "SINTA S3-S4", "SINTA S5-S6",
                "Jurnal tak berperingkat", "Prosiding", "Lainnya"]   # kunci kolom profil_topik.csv (tetap)

# Nama kuadran untuk buku. Kunci = nama lama yang mungkin masih ada di skor_topik.csv.
KUADRAN_BARU = {"Unggulan": "Kuat di kedua sisi",
                "Kuat tetapi jenuh": "SDM kuat, peluang terbatas",
                "Potensi berkembang": "Peluang tinggi, SDM terbatas",
                "Lainnya": "Lemah di kedua sisi"}
K_KUAT, K_SDM, K_PELUANG, K_LEMAH = KUADRAN_BARU.values()
URUTAN_INSIGHT = {K_KUAT: 0, K_PELUANG: 1}   # topik insight: kuadran kuat dulu, lalu peluang tinggi


def tampil(x) -> str:
    """Rentang angka dengan en dash untuk teks laporan (Q1-Q2 -> Q1–Q2, 2021-2025 -> 2021–2025)."""
    return re.sub(r"(?<=[\dQS])-(?=[\dQS])", "–", str(x))


# ─────────────────────────────────────────────
# PROFIL
# ─────────────────────────────────────────────
def kategori(r) -> str:
    tipe = r["tipe_norm"].strip().lower()
    q, s = r["scopus_tier_akhir"].strip(), r["sinta_tier_historis"].strip()
    if tipe == "conference-paper":
        return "Prosiding"
    if tipe not in st.JENIS_ARTIKEL and tipe != "book-chapter":
        return "Lainnya"
    if q in ("Q1", "Q2"):
        return "Scopus Q1-Q2"
    if q in ("Q3", "Q4"):
        return "Scopus Q3-Q4"
    if s in ("S1", "S2"):
        return "SINTA S1-S2"
    if s in ("S3", "S4"):
        return "SINTA S3-S4"
    if s in ("S5", "S6"):
        return "SINTA S5-S6"
    return "Jurnal tak berperingkat" if tipe in st.JENIS_ARTIKEL else "Lainnya"


def pisah(x) -> list:
    return [p.strip() for p in re.split(r"[;|]", str(x)) if p.strip()]


# Kelompok prodi untuk ukuran KOLABORASI (sama dengan app/analysis/image_bab3.py). Program S1 di bawah satu prodi
# dan jenjang S2/S3 bidang yang sama dihitung satu kelompok; unit yang tidak ada di daftar = kelompok sendiri.
RUMPUN = {**{u: "Manajemen" for u in ("Business Management", "Finance And Investment", "Branding and Digital Marketing",
                                      "International Business Management", "Hotel Management", "Creative Tourism",
                                      "Magister Manajemen", "Doktor Ilmu Manajemen")},
          **{u: "Akuntansi" for u in ("Business Accounting", "Tax Accounting", "International Business Accounting")},
          "Magister Teknik Industri": "Teknik Industri", "Sastra Inggris": "Sastra", "Magister Sastra": "Sastra"}


def rumpun(unit: str) -> str:
    u = re.sub(r"^Program (Studi )?", "", re.sub(r"\s+", " ", str(unit)).strip())
    return RUMPUN.get(u, u)


def profil(dok: pd.DataFrame, topik: list) -> pd.DataFrame:
    r = st.paper_riset(dok)
    r = r[r["tahun"].isin([str(t) for t in st.TAHUN])].copy()
    r["t"] = r["topik"].astype(int)
    r["kat"] = r.apply(kategori, axis=1)
    # Q1-Q2 dihitung dari kuartil saja (semua jenis terbitan), sama dengan cek_mutu_publikasi.py / Tabel 5.1
    r["q12"] = r["scopus_tier_akhir"].astype(str).str.strip().str.upper().isin(["Q1", "Q2"])
    rows = []
    for t in topik:
        g = r[r["t"] == t]
        n = len(g)
        dos = g["dosen_cocok"].map(pisah).explode().dropna()
        vc = dos.value_counts()
        prodi = g["prodi"].map(pisah)
        pr_vc = prodi.explode().dropna().value_counts()
        th = g["tahun"].astype(int).value_counts().reindex(st.TAHUN, fill_value=0)
        x = np.array(st.TAHUN, float)
        slope = float(np.polyfit(x - x.mean(), th.to_numpy(float), 1)[0]) if n else 0.0
        kat = g["kat"].value_counts()
        rows.append({
            "topik": t, "n_paper": n,
            "n_dosen_min1": int((vc >= 1).sum()), "n_dosen_min2": int((vc >= 2).sum()),
            "dosen_teratas": "; ".join(f"{d} ({k})" for d, k in vc.head(3).items()),
            "porsi_dosen_teratas_pct": round(100 * vc.iloc[0] / n, 1) if n else 0.0,
            "prodi_teratas": "; ".join(f"{p} ({k})" for p, k in pr_vc.head(3).items()),
            "kolaborasi_lintas_prodi_pct": round(100 * (prodi.map(lambda p: len({rumpun(u) for u in p})) >= 2).mean(), 1)
            if n else 0.0,
            "n_q1q2": int(g["q12"].sum()),
            "q1q2_pct": round(100 * g["q12"].mean(), 1) if n else 0.0,
            "jurnal_internal_petra_pct": round(100 * st.benar(g["jurnal_internal_petra"]).mean(), 1)
            if n and "jurnal_internal_petra" in g else np.nan,
            **{f"paper_{y}": int(th[y]) for y in st.TAHUN},
            "kemiringan_paper_per_tahun": round(slope, 2),
            **{f"indeks_{k}": int(kat.get(k, 0)) for k in LABEL_INDEKS},
        })
    return pd.DataFrame(rows).set_index("topik")


# ─────────────────────────────────────────────
# GAMBAR (polos, pendamping; gambar buku dari image_bab4.py)
# ─────────────────────────────────────────────
def gambar(sk: pd.DataFrame, utama: list, d: Path, w: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9})

    # kuadran
    fig, ax = plt.subplots(figsize=(7, 6))
    xm, ym = sk["internal_X"].median(), sk["eksternal_Y"].median()
    for t, r in sk.iterrows():
        mk = "s" if t in utama else ("^" if r["campuran"] == "ya" else "o")
        ax.scatter(r["internal_X"], r["eksternal_Y"], marker=mk, s=46 if t in utama else 26,
                   facecolor="black" if t in utama else "white", edgecolor="black", linewidth=0.8, zorder=3)
        ax.annotate(f"T{t}", (r["internal_X"], r["eksternal_Y"]), xytext=(3, 3), textcoords="offset points",
                    fontsize=7)
    ax.axvline(xm, ls="--", lw=0.7, color="gray")
    ax.axhline(ym, ls="--", lw=0.7, color="gray")
    kw = dict(fontsize=8, color="dimgray", transform=ax.transAxes)
    ax.text(0.98, 0.98, K_KUAT, ha="right", va="top", **kw)
    ax.text(0.02, 0.98, K_PELUANG, ha="left", va="top", **kw)
    ax.text(0.98, 0.02, K_SDM, ha="right", va="bottom", **kw)
    ax.text(0.02, 0.02, K_LEMAH, ha="left", va="bottom", **kw)
    ax.set_xlabel("Kekuatan internal (SDM, angka kredit, sitasi)")
    ax.set_ylabel("Peluang eksternal (keunikan, tren, prioritas nasional)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="s", ls="", mfc="black", mec="black", label="Rekomendasi utama"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec="black", label="Topik lain"),
                       Line2D([], [], marker="^", ls="", mfc="white", mec="black", label="Topik campuran")],
              loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(d / "gambar_kuadran.png", dpi=300)
    plt.close(fig)

    # Monte Carlo
    m = sk[(sk["mc_top5_sekitar_pakar"] > 0) | (sk["mc_top5_bobot_bebas"] >= 0.10)]
    m = m.sort_values("mc_top5_sekitar_pakar")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(m) + 1.2))
    y = np.arange(len(m))
    ax.barh(y + 0.18, 100 * m["mc_top5_sekitar_pakar"], height=0.36, color="black", label="Bobot di sekitar penilaian pakar")
    ax.barh(y - 0.18, 100 * m["mc_top5_bobot_bebas"], height=0.36, color="white", edgecolor="black",
            label="Bobot bebas")
    ax.set_yticks(y)
    ax.set_yticklabels([f"T{t} {n[:40]}" for t, n in zip(m.index, m["nama"])], fontsize=8)
    ax.set_xlabel("Persentase simulasi masuk 5 besar (%)")
    ax.set_xlim(0, 100)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(d / "gambar_montecarlo.png", dpi=300)
    plt.close(fig)

    # komponen skor 10 besar
    top = sk.sort_values("peringkat").head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    kiri = np.zeros(len(top))
    arsir = {"sdm": "", "kum": "///", "sitasi": "...", "keunikan": "xxx", "tren": "\\\\\\", "prioritas": "---"}
    abu = {"sdm": "0.25", "kum": "0.45", "sitasi": "0.65", "keunikan": "0.85", "tren": "white", "prioritas": "white"}
    for k in ["sdm", "kum", "sitasi", "keunikan", "tren", "prioritas"]:
        v = w[k] * top[f"p_{k}"].to_numpy()
        ax.barh(np.arange(len(top)), v, left=kiri, color=abu[k], edgecolor="black", hatch=arsir[k], linewidth=0.5,
                label=st.NAMA_KRIT[k])
        kiri += v
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels([f"T{t} {n[:38]}" for t, n in zip(top.index, top["nama"])], fontsize=8)
    ax.set_xlabel("Skor AHP (kontribusi tiap kriteria)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(d / "gambar_komponen_skor.png", dpi=300)
    plt.close(fig)


# ─────────────────────────────────────────────
# DOCX
# ─────────────────────────────────────────────
def tabel(doc, baris: list, lebar=(5.0, 11.0)):
    from docx.shared import Cm
    tb = doc.add_table(rows=0, cols=2)
    tb.style = "Table Grid"
    tb.autofit = False
    for a, b in baris:
        c = tb.add_row().cells
        c[0].text, c[1].text = tampil(a), tampil(b)
        c[0].width, c[1].width = Cm(lebar[0]), Cm(lebar[1])
    for i, lb in enumerate(lebar):
        tb.columns[i].width = Cm(lb)
    doc.add_paragraph()


def fmt(x, n=3):
    return "-" if pd.isna(x) else f"{x:.{n}f}".replace(".", ",")


def bagian_topik(doc, t, r, p, nm, kk, catatan, w, n_topik, med_q12, halaman_baru):
    from docx.enum.text import WD_BREAK
    doc.add_heading(f"T{t} {r['nama']}", level=2)
    doc.add_paragraph(f"Peringkat {int(r['peringkat'])} dari {n_topik} topik | skor AHP {fmt(r['skor_ahp'])} | "
                      f"kuadran {r['kuadran']}" + (" | topik campuran" if r["campuran"] == "ya" else ""))

    doc.add_heading("1. Identitas topik", level=3)
    judul = " | ".join(pisah(nm.get("judul_khas", ""))[:3])
    tabel(doc, [("Bidang (pengelompokan)", r.get("bidang", "-") or "-"),
                ("Kata kunci", nm.get("kata_kunci", "")),
                ("Deskripsi (Gemini, ditinjau peneliti)", nm.get("deskripsi_en", "")),
                ("Contoh judul", judul)])

    doc.add_heading("2. Skor per kriteria", level=3)
    baris = [("Kriteria (bobot)", "Nilai | persentil")]
    mentah = {"keunikan": f"1 − cosine maksimum terhadap PUI = {fmt(r['keunikan'])}",
              "tren": f"pertumbuhan porsi global {fmt(100 * r['tren'], 1)}% per tahun "
                      f"(cakupan OpenAlex {fmt(r['tren_cakupan_pct'], 1)}%)",
              "prioritas": f"rata-rata 3 cosine tertinggi = {fmt(r['prioritas'])}",
              "sdm": f"{int(r['sdm'])} dosen dengan minimal {st.MIN_PAPER_SDM} paper",
              "kum": f"{fmt(r['kum'], 1)} angka kredit per tahun",
              "sitasi": f"persentil sitasi {fmt(r['sitasi'])} (disesuaikan ke rata-rata kampus; data tersedia untuk "
                        f"{fmt(r['sitasi_cakupan_pct'], 1)}% paper)"}
    for k in st.KRIT:
        baris.append((f"{st.NAMA_KRIT[k]} ({fmt(w[k], 3)})", f"{mentah[k]} | {fmt(r[f'p_{k}'], 2)}"))
    baris.append(("Monte Carlo bobot (masuk 5 besar)",
                  f"bobot sekitar penilaian pakar {100 * r['mc_top5_sekitar_pakar']:.0f}%; "
                  f"bobot bebas {100 * r['mc_top5_bobot_bebas']:.0f}%"))
    tabel(doc, baris)

    doc.add_heading("3. Sumber daya dan publikasi (paper riset 2021–2025)", level=3)
    th = ", ".join(f"{y}: {int(p[f'paper_{y}'])}" for y in st.TAHUN)
    arah = "naik" if p["kemiringan_paper_per_tahun"] > 0.5 else ("turun" if p["kemiringan_paper_per_tahun"] < -0.5
                                                                 else "datar")
    idx = ", ".join(f"{k} {int(p[f'indeks_{k}'])}" for k in LABEL_INDEKS if p[f"indeks_{k}"] > 0)
    tabel(doc, [("Jumlah paper", int(p["n_paper"])),
                ("Jumlah dosen", f"{int(p['n_dosen_min1'])} dosen (minimal 1 paper); "
                                 f"{int(p['n_dosen_min2'])} dosen (minimal 2 paper)"),
                ("Dosen dengan paper terbanyak", p["dosen_teratas"]),
                ("Konsentrasi", f"dosen teratas terlibat di {fmt(p['porsi_dosen_teratas_pct'], 1)}% paper"),
                ("Program studi asal", p["prodi_teratas"]),
                ("Kolaborasi lintas kelompok prodi", f"{fmt(p['kolaborasi_lintas_prodi_pct'], 1)}% paper"),
                ("Kategori indeks (prosiding dihitung terpisah)", idx),
                ("Paper Scopus Q1-Q2 (semua jenis terbitan)", f"{fmt(p['q1q2_pct'], 1)}% ({int(p['n_q1q2'])} paper); "
                                       f"median {n_topik} topik {fmt(med_q12, 1)}%; tidak diskor"),
                ("h-index topik (Google Scholar)", f"{int(r['h_index'])} (tidak diskor; diuji sebagai skenario)"
                 if "h_index" in r and not pd.isna(r["h_index"]) else "-"),
                ("Jurnal internal UKP", f"{fmt(p['jurnal_internal_petra_pct'], 1)}% paper"),
                ("Paper per tahun", f"{th} (kemiringan {fmt(p['kemiringan_paper_per_tahun'], 2)} paper/tahun, {arah})")])

    doc.add_heading("4. Posisi terhadap PUI dan prioritas nasional", level=3)
    koma = lambda x: re.sub(r"(\d)\.(\d)", r"\1,\2", x)  # noqa: E731  desimal gaya Indonesia
    tabel(doc, [("PUI terdekat (cosine)", "\n".join(koma(x) for x in r["pui_terdekat"].split(" | "))),
                ("Prioritas nasional terdekat", "\n".join(koma(x) for x in r["prioritas_terdekat"].split(" | ")))])

    doc.add_heading("5. Kekokohan lintas model embedding", level=3)
    if kk is not None:
        st_ = kk.get("status_25", "-")
        pas = (f"SPECTER2 T{int(float(kk['topik_s2']))}, Jaccard {fmt(float(kk['jaccard']), 2)}, peringkat "
               f"{int(float(kk['peringkat_s2']))}" if str(kk.get("peringkat_s2", "")) not in ("", "nan")
               else kk.get("keterangan_pasangan", "-"))
        tabel(doc, [("Status (kuartil atas)", st_), ("Pasangan SPECTER2", pas),
                    ("Topik SPECTER2 di dalam topik ini", kk.get("anak_s2", "") or "-"),
                    ("Status pada batas 10% / 50%", f"{kk.get('status_10', '-')} / {kk.get('status_50', '-')}")])
    else:
        doc.add_paragraph("Belum tersedia (jalankan score_topics.py banding).")

    doc.add_heading("6. Catatan pemeriksaan", level=3)
    par = doc.add_paragraph(catatan or "-")
    if halaman_baru:
        par.add_run().add_break(WD_BREAK.PAGE)


def main():
    from docx import Document
    from docx.shared import Pt
    arg = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    model = arg.get("model", tm_mod.MODEL_FINAL)
    d = tm_mod.dir_hasil(model)
    for f in ("skor_topik.csv", "dokumen_topik.csv", "nama_topik.csv"):
        if not (d / f).exists():
            raise SystemExit(f"{d / f} belum ada -> jalankan score_topics.py dulu.")
    sk = st.baca_csv(d / "skor_topik.csv")
    sk["topik"] = sk["topik"].astype(int)
    sk = sk.set_index("topik")
    num = [c for c in sk.columns if c not in ("nama", "campuran", "bidang", "kuadran", "pui_terdekat",
                                              "prioritas_terdekat")]
    sk[num] = sk[num].apply(pd.to_numeric, errors="coerce")
    sk["kuadran"] = sk["kuadran"].astype(str).str.strip().replace(KUADRAN_BARU)
    asing = set(sk["kuadran"]) - set(KUADRAN_BARU.values())
    if asing:
        raise SystemExit(f"Nama kuadran tidak dikenal di skor_topik.csv: {asing}. Tambahkan ke KUADRAN_BARU.")
    nm = st.baca_csv(d / "nama_topik.csv")
    nm = nm.set_index(nm["topik"].astype(int))
    dok = st.baca_csv(d / "dokumen_topik.csv")
    prof = profil(dok, sk.index.tolist())
    prof.to_csv(d / "profil_topik.csv", encoding="utf-8-sig")
    med_q12 = prof["q1q2_pct"].median()

    kk = None
    if model == "e5q" and (d / "kekokohan.csv").exists():
        kk = st.baca_csv(d / "kekokohan.csv")
        kk = kk.set_index(kk["topik"].astype(int))
    cat = {}
    if (d / "catatan_analisis_laporan.csv").exists():
        c = st.baca_csv(d / "catatan_analisis_laporan.csv")
        cat = dict(zip(c["topik"].astype(int), c["catatan"]))

    utama = st.lima_besar(sk["skor_ahp"], sk["campuran"])
    batas = sk.loc[utama[-1], "peringkat"]
    camp5 = sk[(sk["campuran"] == "ya") & (sk["peringkat"] <= batas)].index.tolist()
    insight = sk[~sk.index.isin(utama) & sk["kuadran"].isin(list(URUTAN_INSIGHT))].copy()
    insight["_urut"] = insight["kuadran"].map(URUTAN_INSIGHT)
    insight = insight.sort_values(["_urut", "eksternal_Y"], ascending=[True, False]).index.tolist()
    if arg.get("semua") == "1":
        urutan = [("Semua topik", sk.sort_values("peringkat").index.tolist())]
    else:
        urutan = [("Rekomendasi utama", utama), ("Topik campuran di 5 besar", camp5),
                  (f"Topik di kuadran {K_KUAT} dan {K_PELUANG} di luar rekomendasi utama (bukan rekomendasi)",
                   insight)]

    w = st.bobot_global()
    gambar(sk, utama, d, w)

    doc = Document()
    gaya = doc.styles["Normal"]
    gaya.font.name, gaya.font.size = FONT, Pt(UKURAN)
    from docx.oxml.ns import qn
    from docx.shared import RGBColor
    gaya.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    for nmst in ("Heading 1", "Heading 2", "Heading 3"):
        g = doc.styles[nmst]
        g.font.name, g.font.size, g.font.bold = FONT, Pt(UKURAN), True
        g.font.color.rgb = RGBColor(0, 0, 0)
        rf = g.element.rPr.rFonts
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            rf.attrib.pop(qn(a), None)
    doc.add_heading("Laporan Rekomendasi Kandidat PUI-PT Universitas Kristen Petra", level=1)
    doc.add_paragraph(f"Model embedding {model}; {len(sk)} topik; dibuat {datetime.now():%d-%m-%Y} dari "
                      f"skor_topik.csv. Nilai persentil 0 sampai 1 dihitung antartopik; bobot dari AHP.")
    semua_t = [t for _, daftar in urutan for t in daftar]
    for judul, daftar in urutan:
        if not daftar:
            continue
        doc.add_heading(judul, level=1)
        for t in daftar:
            bagian_topik(doc, t, sk.loc[t], prof.loc[t], nm.loc[t].to_dict() if t in nm.index else {},
                         kk.loc[t].to_dict() if kk is not None and t in kk.index else None, cat.get(t, ""), w,
                         len(sk), med_q12, halaman_baru=(t != semua_t[-1]))
    f = d / "recommendation_report.docx"
    doc.save(f)
    print(f"Laporan rekomendasi: {len(semua_t)} topik -> {f}\nProfil semua topik -> {d / 'profil_topik.csv'}\n"
          f"Gambar -> gambar_kuadran.png, gambar_montecarlo.png, gambar_komponen_skor.png")
    print("Rekomendasi utama: " + ", ".join(f"T{t}" for t in utama)
          + (f" | campuran di 5 besar: {', '.join(f'T{t}' for t in camp5)}" if camp5 else "")
          + f" | insight: {len(insight)} topik")
    print("Kuadran:", sk["kuadran"].value_counts().to_dict())
    print(f"Cek Q1–Q2 (harus sama dengan Tabel 5.1; median {med_q12:.1f}%): "
          + ", ".join(f"T{t} {prof.loc[t, 'q1q2_pct']:.1f}%" for t in utama))


if __name__ == "__main__":
    main()