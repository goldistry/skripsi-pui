"""
app/topic_modeling/grid_embedding.py   v3.0 (26 Okt 2026)
(sefolder dengan topic_modeling.py & compare_embedding.py; hanya membaca + menulis laporan, korpus TIDAK diubah)

TAHAP 1 uji embedding: HITUNG SEMUA KOMBINASI SEKALI dan simpan. Tidak ada keputusan di skrip ini;
pembacaan hasilnya ada di analisis_embedding.py (MODE "seleksi", "eksplorasi", "kurva_k").

Model (kode dari compare_embedding.MODEL):
  MODEL_MANUAL   : specter2 (khusus paper ilmiah) dan e5q (e5-base-v2 awalan 'query: ', umum) -> dinilai manual
  MODEL_OTOMATIS : mpnet, bge, scincl, e5 (e5-base-v2 awalan 'passage: ', pembanding pengaruh awalan)
                   -> hanya metrik otomatis
Teks sama untuk semua model: judul EN + abstrak EN bersih, hanya paper pembentuk topik.

UMAP (sama untuk semua model; terbaik dipilih PER MODEL di tahap analisis):
  n_neighbors 10/15/30/50 x n_components 5/10/20/32/50 = 20 ruang per model; min_dist 0, cosine, seed 42.
  UMAP mencari tetangga dgn cosine di ruang 768 d; peta hasilnya ruang euclidean biasa, jadi klaster di peta
  UMAP memakai euclidean (susunan bawaan BERTopic).

Di setiap ruang UMAP:
  K-Means++ : k = 5..60 -> inertia (kurva elbow) -> titik siku dgn Kneedle (Satopaa dkk., 2011; paket 'kneed'
              kalau ada, kalau tidak dihitung dgn rumus intinya) -> kandidat k* - 5, k*, k* + 5.
              Untuk kandidat: silhouette & Davies-Bouldin di ruang UMAP dan di ruang embedding asli.
              (Kurva silhouette/DB untuk SEMUA k: analisis_embedding.py MODE "kurva_k".)
  HDBSCAN   : 13 konfigurasi (= topic_modeling.HDBSCAN_GRID) -> relative validity (versi cepat DBCV dari library
              hdbscan), jumlah topik, % outlier, % topik terbesar, silhouette & DB tanpa outlier (UMAP & asli).
  Ruang asli: silhouette pakai cosine langsung; Davies-Bouldin hanya mengenal euclidean, jadi dihitung pada vektor
              yang dinormalisasi panjang 1 (untuk vektor panjang 1: euclidean^2 = 2 - 2 cosine -> urutan jarak sama
              dgn cosine). Skor ruang asli sebanding antar-setting UMAP dalam SATU model, tidak antar-model.
Per model (khusus embedding, tanpa klaster):
  knn_prodi_sama : porsi 10 tetangga terdekat (cosine) yang berbagi minimal satu prodi; knn_prodi_acak = porsi
                   yang sama untuk pasangan ACAK (patokan). Rasio keduanya = seberapa jauh di atas kebetulan.
  sebaran cosine pasangan acak (ruang 'padat' atau tidak).

Pengaman cache (v3.0): setiap model dicatat SIDIK embedding-nya (md5 isi matriks) di _cache/sidik_embedding.json.
  Kalau embedding berubah (teks/korpus/awalan berubah, walau jumlah dokumen sama), cache grid & UMAP model itu
  dipindah ke _cache/_usang/<waktu>/ (tidak dihapus) dan dihitung ulang.

Output: data/topik/grid_embedding/
  grid_semua.csv       1 baris = model x UMAP x konfigurasi klaster (K-Means: semua k, kandidat ditandai)
  model_info.csv       knn_prodi_sama, knn_prodi_acak, cosine acak, jumlah dokumen, sidik per model
  plot/elbow_<model>.png  kurva elbow 20 setting UMAP (titik siku ditandai; hanya K-Means, HDBSCAN tidak punya k)
  _cache/              hasil per ruang (jalan ulang melewati yang sudah ada)
  log_grid.txt         semua yang tercetak + versi pustaka
Jalankan dari folder app\\topic_modeling\\:  python grid_embedding.py
"""

import hashlib
import json
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

import compare_embedding as ce
import topic_modeling as tm_mod

# ─────────────────────────────────────────────
# PENGATURAN
# ─────────────────────────────────────────────
MODEL_MANUAL = ["specter2", "e5q"]
MODEL_OTOMATIS = ["mpnet", "bge", "scincl", "e5"]   # [] kalau tidak mau; e5 = awalan passage (pembanding)
UMAP_NN = [10, 15, 30, 50]
UMAP_DIM = [5, 10, 20, 32, 50]
K_RANGE = list(range(5, 61))
K_LANGKAH = 5                              # kandidat k* - 5, k*, k* + 5
HDBSCAN_GRID = tm_mod.HDBSCAN_GRID
K_TETANGGA = 10
N_PASANGAN_ACAK = 5000

DIR_OUT = tm_mod.OUT_DIR / "grid_embedding"
DIR_CACHE = DIR_OUT / "_cache"
DIR_PLOT = DIR_OUT / "plot"


def semua_model():
    return MODEL_MANUAL + [m for m in MODEL_OTOMATIS if m not in MODEL_MANUAL]


def sidik_embedding(E: np.ndarray) -> str:
    """Sidik isi embedding (md5 dari bytes matriks float32). Berubah kalau teks, korpus, atau model berubah."""
    return hashlib.md5(np.ascontiguousarray(E, dtype=np.float32).tobytes()).hexdigest()[:16]


def versi_pustaka() -> str:
    """Versi pustaka yang memengaruhi hasil (dicatat di log supaya bisa direplikasi)."""
    hasil = []
    for nama in ("numpy", "sklearn", "umap", "hdbscan", "bertopic", "gensim", "torch", "transformers"):
        try:
            mod = __import__(nama)
            hasil.append(f"{nama} {getattr(mod, '__version__', '?')}")
        except Exception:
            hasil.append(f"{nama} -")
    return ", ".join(hasil)


def cek_sidik(kode: str, E: np.ndarray) -> str:
    """Bandingkan sidik embedding dgn catatan. Pertama kali: dicatat. Berbeda: cache grid & UMAP model ini
    dipindah ke _cache/_usang/<waktu>/ supaya dihitung ulang (tidak dihapus)."""
    DIR_CACHE.mkdir(parents=True, exist_ok=True)
    f = DIR_CACHE / "sidik_embedding.json"
    catatan = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    sd = sidik_embedding(E)
    lama = catatan.get(kode, {}).get("sidik")
    if lama is not None and lama != sd:
        tujuan = DIR_CACHE / "_usang" / datetime.now().strftime("%Y%m%d_%H%M%S")
        tujuan.mkdir(parents=True, exist_ok=True)
        pindah = list(DIR_CACHE.glob(f"grid_{kode}_nn*.csv")) + list(ce.DIR_EMB.glob(f"umap_{kode}_nn*.npy"))
        for p in pindah:
            shutil.move(str(p), str(tujuan / p.name))
        print(f"  [!] embedding {kode} BERUBAH sejak run sebelumnya -> {len(pindah)} file cache dipindah ke {tujuan}")
        if kode == "specter2":
            print("  [!] cache UMAP utama topic_modeling (data/embedding/umap_dok_*.npy) juga basi -> hapus/pindahkan "
                  "manual sebelum menjalankan topic_modeling.py.")
    elif lama is None:
        print(f"  [i] sidik embedding {kode} dicatat pertama kali ({sd}); cache yang sudah ada dianggap cocok.")
    catatan[kode] = {"sidik": sd, "n_dokumen": int(len(E)), "dicatat": datetime.now().strftime("%Y-%m-%d %H:%M")}
    f.write_text(json.dumps(catatan, indent=2), encoding="utf-8")
    return sd


# ─────────────────────────────────────────────
# DATA & RUANG
# ─────────────────────────────────────────────
def siapkan():
    df, E_spec, layak, docs = tm_mod.muat_data()
    df_l = df.loc[layak].reset_index(drop=True)
    return df, E_spec, layak, docs, df_l


def embedding(kode, E_spec, layak, df_l):
    if kode == "specter2":
        return E_spec[layak]
    m = {x["kode"]: x for x in ce.MODEL}[kode]
    return ce.embedding_model(df_l, m)


def umap_ruang(E: np.ndarray, kode: str, nn: int, dim: int, seed: int = None) -> np.ndarray:
    """seed None / 42 = ruang utama (nama cache lama, tidak berubah); seed lain dipakai uji noise seed."""
    seed = tm_mod.SEED if seed is None else int(seed)
    # ruang yang PERSIS sama dengan topic_modeling.py -> pakai cache-nya
    if (kode == "specter2" and seed == tm_mod.SEED and nn == tm_mod.UMAP_PARAMS["n_neighbors"]
            and dim == tm_mod.UMAP_PARAMS["n_components"]):
        return tm_mod.umap_reduce(E, dim, "dok")
    from umap import UMAP
    ce.DIR_EMB.mkdir(parents=True, exist_ok=True)
    akhiran = "" if seed == tm_mod.SEED else f"_s{seed}"
    f = ce.DIR_EMB / f"umap_{kode}_nn{nn}_d{dim}{akhiran}_{len(E)}.npy"
    if f.exists():
        return np.load(f)
    t0 = time.time()
    R = UMAP(**dict(tm_mod.UMAP_PARAMS, n_neighbors=nn, n_components=dim, random_state=seed)).fit_transform(E)
    np.save(f, R)
    print(f"    UMAP {kode} nn={nn} d={dim} seed={seed}: {time.time() - t0:.0f} dtk")
    return R


# ─────────────────────────────────────────────
# UKURAN
# ─────────────────────────────────────────────
def skor_internal(X, lab, metric):
    ada = lab != -1
    if len(set(lab[ada])) < 2:
        return np.nan, np.nan
    s = silhouette_score(X[ada], lab[ada], metric=metric)
    d = davies_bouldin_score(X[ada], lab[ada])
    return round(float(s), 4), round(float(d), 4)


def titik_siku(ks, inertia):
    """Kneedle: kurva menurun & cembung -> titik dgn selisih terbesar thd garis diagonal (sumbu dinormalisasi)."""
    ks, inertia = np.asarray(ks, float), np.asarray(inertia, float)
    try:
        from kneed import KneeLocator
        kl = KneeLocator(ks, inertia, curve="convex", direction="decreasing")
        if kl.knee is not None:
            return int(kl.knee), "kneed"
    except ImportError:
        pass
    x = (ks - ks.min()) / (ks.max() - ks.min())
    y = (inertia - inertia.min()) / (inertia.max() - inertia.min())
    return int(ks[np.argmin(x + y)]), "kneedle-inti"


def kandidat_k(k_siku):
    return sorted({min(max(k, K_RANGE[0]), K_RANGE[-1]) for k in (k_siku - K_LANGKAH, k_siku, k_siku + K_LANGKAH)})


def label_klaster(R, cfg):
    if cfg["metode"] == "hdbscan":
        from hdbscan import HDBSCAN
        h = HDBSCAN(min_cluster_size=cfg["min_cluster_size"], min_samples=cfg.get("min_samples"),
                    metric="euclidean", cluster_selection_method=cfg.get("seleksi", "eom"),
                    gen_min_span_tree=True).fit(R)
        try:
            rv = float(h.relative_validity_)
        except Exception:      # mis. hanya 1 klaster
            rv = np.nan
        return h.labels_, rv, np.nan
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=cfg["k"], n_init=10, random_state=tm_mod.SEED).fit(R)
    return km.labels_, np.nan, float(km.inertia_)


def baris(kode, nn, dim, cfg, lab, rv, inertia, R=None, E=None, En=None, ukur=True):
    ada = lab != -1
    uk = pd.Series(lab[ada]).value_counts()
    r = {"model": kode, "umap_nn": nn, "umap_dim": dim, "metode": cfg["metode"],
         "konfigurasi": tm_mod.nama_cfg(cfg), "k": cfg.get("k", np.nan),
         "min_cluster_size": cfg.get("min_cluster_size", np.nan), "min_samples": cfg.get("min_samples"),
         "seleksi": cfg.get("seleksi", "eom") if cfg["metode"] == "hdbscan" else "",
         "n_topik": int(len(uk)), "outlier_pct": round(100 * (1 - ada.mean()), 1),
         "topik_terbesar_pct": round(100 * uk.max() / len(lab), 1) if len(uk) else np.nan,
         "inertia": inertia, "rel_validity": round(rv, 4) if not np.isnan(rv) else np.nan,
         "sil_umap": np.nan, "db_umap": np.nan, "sil_asli": np.nan, "db_asli": np.nan}
    if ukur:
        r["sil_umap"], r["db_umap"] = skor_internal(R, lab, "euclidean")
        r["sil_asli"], _ = skor_internal(E, lab, "cosine")
        _, r["db_asli"] = skor_internal(En, lab, "euclidean")
    return r


def hitung_ruang(kode, nn, dim, E, En) -> pd.DataFrame:
    f = DIR_CACHE / f"grid_{kode}_nn{nn}_d{dim}_{len(E)}.csv"
    if f.exists():
        return pd.read_csv(f)
    R = umap_ruang(E, kode, nn, dim)
    rows = []
    # K-Means: kurva elbow dulu (inertia semua k), lalu ukuran lengkap hanya utk kandidat
    lab_k = {}
    for k in K_RANGE:
        lab, _, inert = label_klaster(R, dict(metode="kmeans", k=k))
        lab_k[k] = (lab, inert)
    k_siku, cara = titik_siku(K_RANGE, [lab_k[k][1] for k in K_RANGE])
    kand = kandidat_k(k_siku)
    for k in K_RANGE:
        lab, inert = lab_k[k]
        r = baris(kode, nn, dim, dict(metode="kmeans", k=k), lab, np.nan, inert, R, E, En, ukur=k in kand)
        r.update({"k_siku": k_siku, "cara_siku": cara, "kandidat_kmeans": k in kand})
        rows.append(r)
    for g in HDBSCAN_GRID:
        cfg = dict(metode="hdbscan", **g)
        lab, rv, _ = label_klaster(R, cfg)
        r = baris(kode, nn, dim, cfg, lab, rv, np.nan, R, E, En)
        r.update({"k_siku": np.nan, "cara_siku": "", "kandidat_kmeans": False})
        rows.append(r)
    g = pd.DataFrame(rows)
    DIR_CACHE.mkdir(parents=True, exist_ok=True)
    g.to_csv(f, index=False, encoding="utf-8-sig")
    return g


def info_model(kode, E, prodi) -> dict:
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(E), N_PASANGAN_ACAK), rng.integers(0, len(E), N_PASANGAN_ACAK)
    ok = i != j
    c = (En[i[ok]] * En[j[ok]]).sum(1)
    knn = acak = np.nan
    if prodi is not None:
        himp = [set(p.strip() for p in str(s).replace("|", ";").split(";") if p.strip()) for s in prodi]
        # 11 tetangga: yang pertama selalu paper itu sendiri -> dibuang
        idx = NearestNeighbors(n_neighbors=K_TETANGGA + 1, metric="cosine").fit(E).kneighbors(
            E, return_distance=False)[:, 1:]
        sk = [np.mean([bool(himp[a] & himp[b]) for b in t]) for a, t in enumerate(idx) if himp[a]]
        knn = round(float(np.mean(sk)), 3) if sk else np.nan
        # patokan: pasangan ACAK (tanpa melihat embedding) yang berbagi prodi
        pas = [(a, b) for a, b in zip(i[ok], j[ok]) if himp[a] and himp[b]]
        acak = round(float(np.mean([bool(himp[a] & himp[b]) for a, b in pas])), 3) if pas else np.nan
    return {"model": kode, "dinilai_manual": kode in MODEL_MANUAL, "n_dokumen": len(E), "knn_prodi_sama": knn,
            "knn_prodi_acak": acak,
            "knn_prodi_rasio": round(knn / acak, 2) if acak and not np.isnan(acak) and acak > 0 else np.nan,
            "cos_acak_rata2": round(float(c.mean()), 3), "cos_acak_p5": round(float(np.percentile(c, 5)), 3),
            "cos_acak_p95": round(float(np.percentile(c, 95)), 3)}


def plot_elbow(kode, g: pd.DataFrame):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    DIR_PLOT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(len(UMAP_NN), len(UMAP_DIM), figsize=(3.2 * len(UMAP_DIM), 2.6 * len(UMAP_NN)),
                           squeeze=False)
    for a, nn in enumerate(UMAP_NN):
        for b, dim in enumerate(UMAP_DIM):
            s = g[(g["metode"] == "kmeans") & (g["umap_nn"] == nn) & (g["umap_dim"] == dim)].sort_values("k")
            if s.empty:
                continue
            ax[a, b].plot(s["k"], s["inertia"], lw=1.2)
            ks = int(s["k_siku"].iloc[0])
            ax[a, b].axvline(ks, ls="--", lw=1)
            ax[a, b].set_title(f"nn={nn}, dim={dim}, k*={ks}", fontsize=9)
            ax[a, b].tick_params(labelsize=7)
    fig.suptitle(f"Elbow K-Means: {kode} (inertia vs k)")
    fig.tight_layout()
    fig.savefig(DIR_PLOT / f"elbow_{kode}.png", dpi=110)
    plt.close(fig)


def main():
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = ce.Tee(DIR_OUT / "log_grid.txt")
    print(f"Versi pustaka: {versi_pustaka()}")
    df, E_spec, layak, docs, df_l = siapkan()
    model_ada = {m["kode"] for m in ce.MODEL}
    salah = [k for k in semua_model() if k not in model_ada]
    if salah:
        raise SystemExit(f"Kode model tidak dikenal: {salah} (lihat compare_embedding.MODEL)")
    n_ruang = len(semua_model()) * len(UMAP_NN) * len(UMAP_DIM)
    print(f"Dokumen pembentuk topik: {len(docs)} | model: {semua_model()} | {n_ruang} ruang UMAP | "
          f"K-Means k {K_RANGE[0]}-{K_RANGE[-1]} + {len(HDBSCAN_GRID)} konfigurasi HDBSCAN per ruang")
    blok, info = [], []
    for kode in semua_model():
        print("\n" + "=" * 90 + f"\n{kode} ({'manual' if kode in MODEL_MANUAL else 'otomatis'})\n" + "=" * 90)
        E = embedding(kode, E_spec, layak, df_l)
        En = E / np.linalg.norm(E, axis=1, keepdims=True)
        sd = cek_sidik(kode, E)
        info.append({**info_model(kode, E, df_l["prodi"] if "prodi" in df_l.columns else None), "sidik": sd})
        print(f"  {info[-1]}")
        g_model = []
        for nn in UMAP_NN:
            for dim in UMAP_DIM:
                t0 = time.time()
                g = hitung_ruang(kode, nn, dim, E, En)
                g_model.append(g)
                hb = g[g["metode"] == "hdbscan"]
                print(f"  nn={nn:>2} d={dim:>2}: k*={int(g['k_siku'].dropna().iloc[0])} | HDBSCAN topik "
                      f"{hb['n_topik'].min()}-{hb['n_topik'].max()}, rel_validity maks {hb['rel_validity'].max():.3f}"
                      f" ({time.time() - t0:.0f} dtk)")
        gm = pd.concat(g_model, ignore_index=True)
        plot_elbow(kode, gm)
        blok.append(gm)
    pd.concat(blok, ignore_index=True).to_csv(DIR_OUT / "grid_semua.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(info).to_csv(DIR_OUT / "model_info.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(info)[["model", "knn_prodi_sama", "knn_prodi_acak", "knn_prodi_rasio", "cos_acak_rata2"]]
          .to_string(index=False))
    print(f"\nSelesai. Output: {DIR_OUT}\nLangkah berikutnya: analisis_embedding.py MODE 'seleksi' "
          f"(lalu 'eksplorasi' / 'kurva_k' sebagai pelengkap).")


if __name__ == "__main__":
    np.random.seed(tm_mod.SEED)
    main()