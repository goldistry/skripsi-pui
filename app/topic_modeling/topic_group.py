"""
app/topic_modeling/topic_group.py   v1.0 (11 Nov 2026)
(sefolder dengan topic_modeling.py; jalankan SETELAH nama_topik.csv diisi peneliti)

Pengelompokan topik ke BIDANG (dua tingkat: bidang -> topik) secara otomatis dari kemiripan centroid topik.
Topik TIDAK dipecah/digabung; topik tetap unit peringkat AHP, bidang = konteks pembacaan kandidat PUI.

ATURAN (ditetapkan 11 Nov 2026 SEBELUM hasil dilihat; dicatat di KEPUTUSAN_10NOV2026.md):
  - Input  : centroid_topik_<model>.npy (rata-rata embedding paper pembentuk, ruang penuh 768 d, dinormalisasi)
  - Jarak  : cosine antar-centroid (1 - cos)
  - Klaster: hierarki aglomeratif, average linkage (UPGMA; Sokal & Michener 1958); semua topik bobot sama,
             topik campuran ikut (ditandai)
  - k      : silhouette tertinggi (Rousseeuw 1987, jarak cosine) pada K_MIN..K_MAX = 5..12;
             seri (dibulatkan 4 desimal) -> k terkecil. Kurva k = 2..15 dilaporkan apa adanya.
  - Bidang berisi 1 topik dibiarkan (tidak dipaksa gabung).
  - Kecocokan pohon: korelasi kofenetik (Sokal & Rohlf 1962).

Input : <folder topik>/centroid_topik_<model>.npy (+ _ids.csv), nama_topik.csv (diisi peneliti), dokumen_topik.csv
        folder topik: e5q -> data/topik/ ; specter2 -> data/topik/final_specter2/   (dir_hasil di topic_modeling.py)
Output (folder topik yang sama):
  bidang_topik.csv      per topik: bidang, nama, jumlah paper, campuran, kemiripan ke pusat bidang
  bidang_ringkas.csv    per bidang: jumlah topik/paper, daftar topik, prodi teratas, kolom nama_bidang (isi peneliti)
  bidang_silhouette.csv kurva silhouette k = 2..15 (+ k terpilih)
  bidang_dendrogram.png pohon topik, warna = bidang terpilih
  aturan_bidang.txt     aturan di atas + waktu jalan

Jalankan:  python topic_group.py                 (model FINAL di topic_modeling.py, saat ini e5q)
           python topic_group.py model=specter2
           python topic_group.py k=8             (HANYA uji sensitivitas; dicetak sebagai penyimpangan aturan)
"""

import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import topic_modeling as tm_mod  # noqa: E402  dir_hasil(), MODEL_FINAL

# ─────────────────────────────────────────────
# ATURAN (jangan diubah setelah hasil dilihat)
# ─────────────────────────────────────────────
K_MIN, K_MAX = 5, 12          # rentang pemilihan k
K_KURVA = (2, 15)             # kurva yang dilaporkan
LINKAGE = "average"
DESIMAL_SERI = 4
N_PRODI = 3


# ─────────────────────────────────────────────
# BACA DATA
# ─────────────────────────────────────────────
def baca_csv(p: Path) -> pd.DataFrame:
    """Tahan pemisah koma/titik koma dan BOM (file bisa disimpan ulang dari Excel)."""
    return pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig", dtype=str, keep_default_na=False)


def nama_akhir(df: pd.DataFrame) -> pd.Series:
    """nama_final kalau terisi, kalau kosong nama_usulan_id."""
    nf = df["nama_final"].str.strip() if "nama_final" in df else pd.Series("", index=df.index)
    return nf.where(nf != "", df["nama_usulan_id"].str.strip())


def muat(model: str):
    d = tm_mod.dir_hasil(model)
    f_c, f_id = d / f"centroid_topik_{model}.npy", d / f"centroid_topik_{model}_ids.csv"
    f_nama, f_dok = d / "nama_topik.csv", d / "dokumen_topik.csv"
    for f in (f_c, f_id, f_nama, f_dok):
        if not f.exists():
            raise SystemExit(f"{f} tidak ada.")
    C = np.load(f_c).astype(np.float64)
    ids = pd.read_csv(f_id)["topik"].astype(int).tolist()
    if len(ids) != len(C):
        raise SystemExit("centroid dan _ids.csv tidak sama panjang.")
    C = C / np.linalg.norm(C, axis=1, keepdims=True)

    nm = baca_csv(f_nama)
    nm["topik"] = nm["topik"].astype(int)
    if "embedding" in nm and nm["embedding"].str.strip().ne("").any():
        lain = set(nm["embedding"].str.strip()) - {"", model}
        if lain:
            raise SystemExit(f"nama_topik.csv berisi embedding {lain}, bukan {model} -> file salah folder?")
    hilang = sorted(set(ids) - set(nm["topik"]))
    if hilang:
        raise SystemExit(f"nama_topik.csv tidak memuat topik {hilang} -> cek file.")
    nm["nama"] = nama_akhir(nm)
    kosong = nm.loc[nm["topik"].isin(ids) & (nm["nama"] == ""), "topik"].tolist()
    if kosong:
        raise SystemExit(f"Nama kosong untuk topik {kosong}.")
    camp = nm["campuran_final"].str.strip().str.lower() if "campuran_final" in nm else pd.Series("", index=nm.index)
    if camp.eq("").any():
        print(f"[!] campuran_final kosong untuk topik {nm.loc[camp.eq(''), 'topik'].tolist()} -> dianggap 'tidak'")
    nm["campuran"] = camp.replace("", "tidak")
    nm = nm.set_index("topik").loc[ids]

    dok = baca_csv(f_dok)
    dok = dok[dok["topik"].str.strip().isin([str(t) for t in ids])]
    return d, C, ids, nm, dok


def prodi_teratas(dok_bidang: pd.DataFrame) -> str:
    if "prodi" not in dok_bidang:
        return ""
    s = dok_bidang["prodi"].map(lambda x: [p.strip() for p in re.split(r"[;|]", str(x)) if p.strip()]).explode()
    vc = s.dropna().value_counts()
    tot = len(dok_bidang)
    return "; ".join(f"{p} ({n / tot:.0%})" for p, n in vc.head(N_PRODI).items())


# ─────────────────────────────────────────────
# KLASTER
# ─────────────────────────────────────────────
def kelompokkan(C: np.ndarray):
    from scipy.cluster.hierarchy import cophenet, fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_score

    D = np.clip(1.0 - C @ C.T, 0.0, None)
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    dv = squareform(D, checks=False)
    Z = linkage(dv, method=LINKAGE)
    r_kof = float(cophenet(Z, dv)[0])

    n = len(C)
    kurva = []
    for k in range(K_KURVA[0], min(K_KURVA[1], n - 1) + 1):
        lab = fcluster(Z, t=k, criterion="maxclust")
        k_nyata = len(set(lab))
        sil = float(silhouette_score(D, lab, metric="precomputed")) if 2 <= k_nyata <= n - 1 else np.nan
        tunggal = int((pd.Series(lab).value_counts() == 1).sum())
        kurva.append({"k": k, "k_nyata": k_nyata, "silhouette": sil, "bidang_1_topik": tunggal})
    kurva = pd.DataFrame(kurva)
    return D, Z, r_kof, kurva


def pilih_k(kurva: pd.DataFrame) -> int:
    calon = kurva[(kurva["k"] >= K_MIN) & (kurva["k"] <= K_MAX) & kurva["silhouette"].notna()].copy()
    if calon.empty:
        raise SystemExit("Tidak ada k yang bisa dinilai di rentang aturan.")
    calon["s"] = calon["silhouette"].round(DESIMAL_SERI)
    return int(calon.loc[calon["s"] == calon["s"].max(), "k"].min())


def label_bidang(Z, k: int) -> np.ndarray:
    """Nomor bidang B1.. diurut dari jumlah topik terbanyak (seri -> nomor klaster scipy)."""
    from scipy.cluster.hierarchy import fcluster
    lab = fcluster(Z, t=k, criterion="maxclust")
    vc = pd.Series(lab).value_counts()
    urut = sorted(vc.index, key=lambda c: (-vc[c], c))
    peta = {c: i + 1 for i, c in enumerate(urut)}
    return np.array([peta[c] for c in lab])


# ─────────────────────────────────────────────
# OUTPUT
# ─────────────────────────────────────────────
def dendrogram(Z, k: int, label: list, f: Path, judul: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram as dg

    n = len(label)
    batas = Z[-(k - 1), 2] if k > 1 else Z[-1, 2] + 1
    fig, ax = plt.subplots(figsize=(10, max(6, 0.28 * n)))
    dg(Z, labels=label, orientation="right", color_threshold=batas - 1e-9, above_threshold_color="#999999",
       leaf_font_size=8, ax=ax)
    ax.axvline(batas - 1e-9, ls="--", lw=0.8, color="#555555")
    ax.set_xlabel("jarak cosine (average linkage)")
    ax.set_title(judul, fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(f, dpi=200)
    plt.close(fig)


def main():
    arg = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    model = arg.get("model", tm_mod.MODEL_FINAL)
    d, C, ids, nm, dok = muat(model)
    n = len(ids)
    print(f"Model {model}: {n} topik | folder {d}")

    aturan = (f"ATURAN pengelompokan bidang (ditetapkan 11 Nov 2026 sebelum hasil dilihat)\n"
              f"jarak cosine antar-centroid | linkage {LINKAGE} | k = silhouette tertinggi pada {K_MIN}-{K_MAX}, "
              f"seri ({DESIMAL_SERI} desimal) -> k terkecil | bidang 1 topik dibiarkan\n"
              f"dijalankan {datetime.now():%Y-%m-%d %H:%M} | model {model} | {n} topik\n")
    (d / "aturan_bidang.txt").write_text(aturan, encoding="utf-8")

    D, Z, r_kof, kurva = kelompokkan(C)
    k_aturan = pilih_k(kurva)
    k = int(arg["k"]) if "k" in arg else k_aturan
    if k != k_aturan:
        print(f"[!] k={k} dipaksa lewat argumen (aturan memilih k={k_aturan}) -> HANYA uji sensitivitas.")
    kurva["terpilih"] = np.where(kurva["k"] == k_aturan, "aturan", "")
    kurva.round(4).to_csv(d / "bidang_silhouette.csv", index=False, encoding="utf-8-sig")

    print(f"Korelasi kofenetik: {r_kof:.3f}  (>= 0,75 lazim dianggap pohon mewakili jarak asli)")
    print("Kurva silhouette (* = rentang aturan):")
    for r in kurva.itertuples():
        tanda = "*" if K_MIN <= r.k <= K_MAX else " "
        pilih = "  <- terpilih" if r.k == k_aturan else ""
        print(f"  {tanda} k={r.k:>2}  silhouette {r.silhouette:.4f}  bidang 1 topik: {r.bidang_1_topik}{pilih}")
    k_global = int(kurva.loc[kurva["silhouette"].idxmax(), "k"])
    if not (K_MIN <= k_global <= K_MAX):
        print(f"[i] silhouette tertinggi di seluruh kurva ada di k={k_global} (di luar rentang) -> laporkan apa adanya.")

    lab = label_bidang(Z, k)
    jml = dok.groupby(dok["topik"].str.strip().astype(int)).size()
    rows = []
    for i, t in enumerate(ids):
        anggota = np.where(lab == lab[i])[0]
        pusat = C[anggota].mean(axis=0)
        pusat /= np.linalg.norm(pusat)
        rows.append({"bidang": f"B{lab[i]}", "topik": t, "nama": nm.loc[t, "nama"],
                     "jumlah_paper": int(jml.get(t, 0)), "campuran": nm.loc[t, "campuran"],
                     "cos_ke_pusat_bidang": round(float(C[i] @ pusat), 4)})
    bt = pd.DataFrame(rows).sort_values(["bidang", "cos_ke_pusat_bidang"], ascending=[True, False],
                                        key=lambda s: s.str[1:].astype(int) if s.name == "bidang" else s)
    bt.to_csv(d / "bidang_topik.csv", index=False, encoding="utf-8-sig")

    ring = []
    for b, g in bt.groupby("bidang", sort=False):
        dok_b = dok[dok["topik"].str.strip().astype(int).isin(g["topik"])]
        ring.append({"bidang": b, "nama_bidang": "", "jumlah_topik": len(g), "jumlah_paper": int(g["jumlah_paper"].sum()),
                     "topik_campuran": int((g["campuran"] == "ya").sum()),
                     "topik": " | ".join(f"T{t} {nmt}" for t, nmt in zip(g["topik"], g["nama"])),
                     "prodi_teratas": prodi_teratas(dok_b)})
    ring = pd.DataFrame(ring)
    ring.to_csv(d / "bidang_ringkas.csv", index=False, encoding="utf-8-sig")

    label = [f"T{t} {nm.loc[t, 'nama'][:45]}" + (" [campuran]" if nm.loc[t, "campuran"] == "ya" else "") for t in ids]
    dendrogram(Z, k, label, d / "bidang_dendrogram.png",
               f"{model}: {n} topik -> {k} bidang (silhouette {kurva.set_index('k').loc[k, 'silhouette']:.3f}, "
               f"kofenetik {r_kof:.3f})")

    print(f"\nk = {k}: {k} bidang")
    for r in ring.itertuples():
        print(f"\n{r.bidang} ({r.jumlah_topik} topik, {r.jumlah_paper} paper) | prodi: {r.prodi_teratas}")
        for s in r.topik.split(" | "):
            print(f"    {s}")
    print(f"\nOutput: {d}\\bidang_topik.csv, bidang_ringkas.csv (isi kolom nama_bidang), bidang_silhouette.csv, "
          f"bidang_dendrogram.png, aturan_bidang.txt")


if __name__ == "__main__":
    main()