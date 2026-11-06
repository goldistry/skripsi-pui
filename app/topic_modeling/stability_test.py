"""
app/topic_modeling/uji_stabilitas.py   (taruh SEFOLDER dengan topic_modeling.py; hanya membaca + menulis laporan)

Uji sensitivitas & stabilitas konfigurasi topik FINAL (dari topic_modeling.py):
"Kalau parameter UMAP / seed / min_cluster_size diubah, apakah topik-topiknya tetap muncul?"

Varian yang dicoba (masing-masing UMAP dihitung ulang, lalu HDBSCAN dgn konfigurasi FINAL):
  A. n_neighbors   : 10, 30               (n_components 5, seed 42)
  B. n_components  : 10                   (n_neighbors 15, seed 42)
  C. seed UMAP     : 7, 2024              (parameter bawaan)
  D. min_cluster_size: 15, 30             (UMAP bawaan; min_samples tetap)
  -> 7 varian (varian yang sama persis dgn baseline dilewati)
Baseline = UMAP bawaan (15, 5, seed 42) + FINAL.

Ukuran:
  - per varian : jumlah topik, % outlier, ARI & AMI terhadap baseline (seberapa mirip pembagian dokumennya)
  - per TOPIK baseline: Jaccard terbaik dgn topik mana pun di tiap varian; topik dianggap STABIL di satu varian
    kalau Jaccard >= 0.5. Laporan: rata-rata Jaccard & % varian di mana topik itu stabil.
Yang dibandingkan adalah hasil klaster MENTAH (sebelum outlier ditempel), supaya murni efek parameter.

Output: data/topik/stabilitas_varian.csv, data/topik/stabilitas_topik.csv
Waktu: ~7 kali UMAP (masing-masing ~30-60 dtk di laptop) -> ~10 menit. UMAP di-cache, jalan ulang lebih cepat.
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

import topic_modeling as tm_mod

JACCARD_STABIL = 0.5
N_NEIGHBORS = [10, 15, 30]
N_COMPONENTS = [5, 10]
SEEDS = [42, 7, 2024]
MCS = [15, 20, 30]
UMAP_BAWAAN = dict(n_neighbors=15, n_components=5, seed=42)


def umap_cache(E: np.ndarray, n_neighbors: int, n_components: int, seed: int) -> np.ndarray:
    from umap import UMAP
    path = tm_mod.BASE_DIR / "data" / "embedding" / f"umap_stab_{n_neighbors}_{n_components}_{seed}_{len(E)}.npy"
    if path.exists():
        return np.load(path)
    t0 = time.time()
    R = UMAP(n_neighbors=n_neighbors, n_components=n_components, min_dist=0.0, metric="cosine",
             random_state=seed).fit_transform(E)
    np.save(path, R)
    print(f"    UMAP nn={n_neighbors} dim={n_components} seed={seed}: {time.time() - t0:.0f} dtk")
    return R


def klaster(R: np.ndarray, cfg: dict) -> np.ndarray:
    return np.asarray(tm_mod.buat_klaster(cfg).fit_predict(R))


def himpunan_topik(labels: np.ndarray) -> dict:
    return {t: set(np.where(labels == t)[0]) for t in set(labels) if t != -1}


def jaccard_terbaik(A: set, kandidat: dict) -> float:
    return max((len(A & B) / len(A | B) for B in kandidat.values()), default=0.0)


def main():
    df, E, layak, docs = tm_mod.muat_data()
    E_l = E[layak]
    cfg = dict(tm_mod.FINAL)
    print(f"Konfigurasi FINAL: {cfg} | dokumen pembentuk topik: {len(E_l)}")

    # baseline + kata kunci tiap topik (BERTopic penuh sekali saja)
    R0 = umap_cache(E_l, **{"n_neighbors": 15, "n_components": 5, "seed": 42})
    tm0, lab0 = tm_mod.jalankan_bertopic(docs, R0, cfg)
    lab0 = np.asarray(lab0)
    top0 = himpunan_topik(lab0)
    print(f"Baseline: {len(top0)} topik | outlier {100 * (lab0 == -1).mean():.1f}%")

    varian = []
    for nn in N_NEIGHBORS:
        varian.append(("n_neighbors", f"nn={nn}", dict(n_neighbors=nn, n_components=5, seed=42), cfg))
    for nc in N_COMPONENTS:
        varian.append(("n_components", f"dim={nc}", dict(n_neighbors=15, n_components=nc, seed=42), cfg))
    for sd in SEEDS:
        varian.append(("seed", f"seed={sd}", dict(n_neighbors=15, n_components=5, seed=sd), cfg))
    for m in MCS:
        varian.append(("min_cluster_size", f"mcs={m}", dict(UMAP_BAWAAN), dict(cfg, min_cluster_size=m)))

    # varian yang identik dgn baseline dilewati (hasilnya pasti sama -> tidak informatif, menggelembungkan % stabil)
    varian = [v for v in varian if not (v[2] == UMAP_BAWAAN and v[3] == cfg)]
    print(f"Varian diuji: {len(varian)}")
    rows, jac = [], {t: [] for t in top0}
    for kelompok, nama, up, c in varian:
        print(f"[{kelompok}] {nama}")
        R = umap_cache(E_l, up["n_neighbors"], up["n_components"], up["seed"])
        lab = klaster(R, c)
        tv = himpunan_topik(lab)
        keduanya = (lab0 != -1) & (lab != -1)
        r = {"kelompok": kelompok, "varian": nama, "n_topik": len(tv),
             "outlier_pct": round(100 * (lab == -1).mean(), 1),
             "ARI_semua": round(adjusted_rand_score(lab0, lab), 3),
             "AMI_semua": round(adjusted_mutual_info_score(lab0, lab), 3),
             "ARI_tanpa_outlier": round(adjusted_rand_score(lab0[keduanya], lab[keduanya]), 3) if keduanya.sum() else np.nan}
        stabil = 0
        for t, A in top0.items():
            j = jaccard_terbaik(A, tv)
            jac[t].append(j)
            stabil += j >= JACCARD_STABIL
        r["topik_baseline_stabil"] = f"{stabil}/{len(top0)}"
        rows.append(r)
        print(f"    topik {r['n_topik']} | outlier {r['outlier_pct']}% | ARI {r['ARI_semua']} | AMI {r['AMI_semua']} "
              f"| topik baseline stabil {r['topik_baseline_stabil']}")

    hasil = pd.DataFrame(rows)
    umap_saja = (hasil["kelompok"] != "min_cluster_size").to_numpy()
    per_topik = []
    for t, A in sorted(top0.items(), key=lambda x: -len(x[1])):
        j = np.array(jac[t])
        # stabilitas thd UMAP & seed saja: varian min_cluster_size dipisah, karena mcs=30 MUSTAHIL mempertahankan
        # topik < 30 paper (pasti tergabung) -> itu efek definisi, bukan ketidakstabilan
        j_umap = j[umap_saja]
        kata = ", ".join(w for w, _ in (tm0.get_topic(int(t)) or [])[:6])
        per_topik.append({"topik": int(t), "jumlah": len(A), "kata_kunci": kata,
                          "jaccard_rata2": round(float(j.mean()), 3), "jaccard_min": round(float(j.min()), 3),
                          "pct_stabil_umap_seed": round(100 * float((j_umap >= JACCARD_STABIL).mean()), 0),
                          "pct_varian_stabil": round(100 * float((j >= JACCARD_STABIL).mean()), 0)})
    pt = pd.DataFrame(per_topik)

    tm_mod.OUT_DIR.mkdir(parents=True, exist_ok=True)
    hasil.to_csv(tm_mod.OUT_DIR / "stabilitas_varian.csv", index=False, encoding="utf-8-sig")
    pt.to_csv(tm_mod.OUT_DIR / "stabilitas_topik.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print("\n" + "=" * 90 + "\nRINGKASAN PER VARIAN\n" + "=" * 90)
    print(hasil.to_string(index=False))
    print("\n" + "=" * 90 + f"\nSTABILITAS PER TOPIK BASELINE (stabil = Jaccard >= {JACCARD_STABIL})\n" + "=" * 90)
    print(pt.to_string(index=False))
    for kol, ket in (("pct_stabil_umap_seed", "thd UMAP & seed"), ("pct_varian_stabil", "thd semua varian")):
        print(f"Topik STABIL {ket} (>= 80%): {int((pt[kol] >= 80).sum())} dari {len(pt)} | "
              f"tidak stabil (< 50%): {int((pt[kol] < 50).sum())}")
    print(f"Output: {tm_mod.OUT_DIR / 'stabilitas_varian.csv'}\n        {tm_mod.OUT_DIR / 'stabilitas_topik.csv'}")


if __name__ == "__main__":
    np.random.seed(tm_mod.SEED)
    main()