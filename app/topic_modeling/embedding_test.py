"""
app/topic_modeling/uji_embedding.py   (taruh SEFOLDER dengan topic_modeling.py & compare_embedding.py;
                                       hanya membaca + menulis laporan, korpus TIDAK diubah)

Uji kualitas embedding (arahan pembimbing, 11 Okt 2026): SPECTER2 vs satu model umum (all-mpnet-base-v2),
klasterisasi HDBSCAN dengan parameter yang SAMA untuk kedua model.

Desain: 2 model x 2 ruang x 2 konfigurasi HDBSCAN = 8 hasil
  ruang       : "768d"  = langsung di embedding, vektor dinormalisasi panjang 1 (euclidean ~ cosine)
                "umap5" = UMAP konfigurasi bawaan BERTopic (n_neighbors 15, 5 d, min_dist 0, cosine, seed 42)
  konfigurasi : "default" = parameter bawaan library hdbscan (min_cluster_size 5, min_samples = mcs, eom)
                "mcs20"   = min_cluster_size 20, min_samples 5 (skala fokus riset yang dipakai di skripsi)
Ukuran per hasil:
  - jumlah topik, % outlier, % topik terbesar, ukuran median
  - DBCV (Moulavi et al., 2014; hdbscan.validity.validity_index), dihitung di ruang tempat klaster dibentuk,
    HANYA untuk ruang umap5: di 768 d rumus jarak inti DBCV (pangkat d) meluap/overflow -> tidak valid.
    Outlier ikut menurunkan skor. Perbandingan antar-model paling layak di ruang umap5 (skala ruang setara);
    di ruang 768d hanya dilaporkan.
  - C_v, NPMI, diversity (teks & tokenisasi sama dgn topic_modeling.py -> sebanding antar-model)
Ukuran per model (khusus embedding, tanpa klaster):
  - knn_prodi_sama : rata-rata porsi 10 tetangga terdekat (cosine, ruang asli) yang berbagi minimal satu prodi.
    Berbasis PERINGKAT, jadi sebanding antar-model. Prodi bukan topik -> pemeriksaan kewajaran, bukan penentu.
Baca manual BUTA: file intip diberi nama "Model A"/"Model B" (acak, seed tetap); kuncinya di kunci_model.txt.
  Buka kunci SETELAH selesai menilai.

Output: data/topik/uji_embedding/
  hasil.csv, ringkasan.txt (berisi nama model -> buka setelah menilai intip, kalau mau benar-benar buta)
  intip_<A|B>_<ruang>_<konfigurasi>.csv   (kata kunci, prodi teratas, 3 judul terdekat centroid)
  kunci_model.txt
Jalankan dari folder app\\topic_modeling\\:  python uji_embedding.py
"""

import random
import sys
import time

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import compare_embedding as ce
import topic_modeling as tm_mod

MODEL_DIPAKAI = ["specter2", "mpnet"]          # kode dari compare_embedding.MODEL
KONFIG = {
    "default": dict(metode="hdbscan", min_cluster_size=5, min_samples=None),
    "mcs20": dict(metode="hdbscan", min_cluster_size=20, min_samples=5),
}
UMAP_BERTOPIC = dict(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine")   # + random_state=SEED
HITUNG_DBCV = True
DBCV_DIM_MAKS = 50          # DBCV tidak dihitung di ruang > 50 d (overflow numerik, lihat dbcv())
K_TETANGGA = 10
SEED_BUTA = 2026
DIR_OUT = tm_mod.OUT_DIR / "uji_embedding"


def umap5(E: np.ndarray, kode: str) -> np.ndarray:
    if kode == "specter2":
        return tm_mod.umap_reduce(E, 5, "dok")        # sama persis dgn model sekarang (parameter = UMAP_BERTOPIC)
    from umap import UMAP
    ce.DIR_EMB.mkdir(parents=True, exist_ok=True)
    f = ce.DIR_EMB / f"umap_{kode}_nn15_d5_{len(E)}.npy"
    if f.exists():
        return np.load(f)
    t0 = time.time()
    R = UMAP(**UMAP_BERTOPIC, random_state=tm_mod.SEED).fit_transform(E)
    np.save(f, R)
    print(f"  UMAP {kode}: {time.time() - t0:.0f} dtk")
    return R


def dbcv(X: np.ndarray, lab: np.ndarray) -> float:
    if not HITUNG_DBCV or len(set(lab) - {-1}) < 2:
        return np.nan
    if X.shape[1] > DBCV_DIM_MAKS:
        # Rumus jarak inti DBCV memangkatkan (1/jarak) dengan jumlah dimensi d. Di 768 d hasilnya meluap
        # (overflow) -> nilai DBCV tidak valid. Karena itu DBCV hanya dihitung di ruang berdimensi rendah (UMAP).
        return np.nan
    from hdbscan.validity import validity_index
    try:
        return round(float(validity_index(X.astype(np.float64), lab, metric="euclidean")), 4)
    except Exception as e:          # mis. titik kembar persis -> pembagian nol
        print(f"    [!] DBCV gagal: {e}")
        return np.nan


def knn_prodi(E: np.ndarray, prodi: pd.Series) -> float:
    himp = [set(p.strip() for p in str(s).replace("|", ";").split(";") if p.strip()) for s in prodi]
    nn = NearestNeighbors(n_neighbors=K_TETANGGA + 1, metric="cosine").fit(E)
    idx = nn.kneighbors(E, return_distance=False)[:, 1:]
    skor = [np.mean([bool(himp[i] & himp[j]) for j in tetangga]) for i, tetangga in enumerate(idx) if himp[i]]
    return round(float(np.mean(skor)), 3) if skor else np.nan


def intip(tm, topics, E, df_l, judul) -> pd.DataFrame:
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    rows = []
    for t in sorted(set(topics) - {-1}):
        ang = np.where(topics == t)[0]
        c = En[ang].mean(0)
        c /= np.linalg.norm(c)
        dekat = ang[np.argsort(-(En[ang] @ c))[:3]]
        prodi = ""
        if "prodi" in df_l.columns:
            p = df_l.loc[ang, "prodi"].str.replace("|", ";", regex=False).str.split(";").explode().str.strip()
            prodi = ", ".join(f"{k} ({v})" for k, v in p[p != ""].value_counts().head(3).items())
        rows.append({"topik": int(t), "jumlah": len(ang),
                     "kata_kunci": ", ".join(w for w, _ in (tm.get_topic(int(t)) or [])[:tm_mod.TOP_N_WORDS]),
                     "prodi_teratas": prodi, "contoh_judul": " | ".join(judul.iloc[dekat].astype(str)),
                     "penilaian (1-3)": "", "catatan": ""})
    return pd.DataFrame(rows)


def main():
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = ce.Tee(DIR_OUT / "ringkasan.txt")
    df, E_spec, layak, docs = tm_mod.muat_data()
    df_l = df.loc[layak].reset_index(drop=True)
    judul = df_l["title_en"].where(df_l["title_en"] != "", df_l.get("judul", ""))
    model = {m["kode"]: m for m in ce.MODEL}

    # label buta (acak tapi tetap antar-run)
    huruf = ["A", "B", "C", "D", "E"][:len(MODEL_DIPAKAI)]
    acak = MODEL_DIPAKAI[:]
    random.Random(SEED_BUTA).shuffle(acak)
    label = dict(zip(acak, huruf))
    with open(DIR_OUT / "kunci_model.txt", "w", encoding="utf-8") as f:
        for k, h in sorted(label.items(), key=lambda x: x[1]):
            f.write(f"Model {h} = {k} ({model[k]['nama']})\n")

    penilai = tm_mod.Penilai(docs)
    rows = []
    for kode in MODEL_DIPAKAI:
        print("\n" + "=" * 100 + f"\n{kode} (Model {label[kode]})\n" + "=" * 100)
        E = E_spec[layak] if kode == "specter2" else ce.embedding_model(df_l, model[kode])
        k_prodi = knn_prodi(E, df_l["prodi"]) if "prodi" in df_l.columns else np.nan
        print(f"  knn_prodi_sama (10 tetangga, ruang asli): {k_prodi}")
        ruang = {"768d": E / np.linalg.norm(E, axis=1, keepdims=True), "umap5": umap5(E, kode)}
        for nama_r, X in ruang.items():
            for nama_k, cfg in KONFIG.items():
                t0 = time.time()
                tm, topics = tm_mod.jalankan_bertopic(docs, X, cfg)
                m = tm_mod.metrik(tm, topics, X, penilai)
                t1 = time.time()
                skor_dbcv = dbcv(X, topics)
                rows.append({"model": kode, "label_buta": label[kode], "ruang": nama_r, "konfigurasi": nama_k,
                             **{k: m.get(k) for k in ("n_topik", "outlier_pct", "topik_terbesar_pct",
                                                       "ukuran_median", "c_v", "c_npmi", "diversity")},
                             "dbcv": skor_dbcv, "knn_prodi_sama": k_prodi,
                             "detik_klaster": round(t1 - t0), "detik_dbcv": round(time.time() - t1)})
                print(f"  {nama_r:6s} {nama_k:8s} topik={m['n_topik']:4d} outlier={m['outlier_pct']:5.1f}% "
                      f"terbesar={m['topik_terbesar_pct']}% DBCV={skor_dbcv} c_v={m['c_v']} npmi={m['c_npmi']} "
                      f"({t1 - t0:.0f}+{time.time() - t1:.0f} dtk)")
                intip(tm, topics, E, df_l, judul).to_csv(
                    DIR_OUT / f"intip_{label[kode]}_{nama_r}_{nama_k}.csv", index=False, encoding="utf-8-sig")

    hasil = pd.DataFrame(rows)
    hasil.to_csv(DIR_OUT / "hasil.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print("\n" + "=" * 100 + "\nRINGKASAN UJI EMBEDDING\n" + "=" * 100)
    print(hasil.drop(columns=["detik_klaster", "detik_dbcv"]).to_string(index=False))
    print("\nCara membaca:")
    print("  - DBCV: bandingkan antar-model di ruang umap5 (skala setara); di 768d hanya dilaporkan.")
    print("  - C_v/NPMI/diversity: sebanding antar-model; baca bersama jumlah topik (C_v memihak topik sedikit).")
    print("  - knn_prodi_sama: khusus embedding, sebanding antar-model; prodi bukan topik.")
    print("  - Penentu utama: baca intip_A_*.csv dan intip_B_*.csv, isi kolom 'penilaian (1-3)', baru buka "
          "kunci_model.txt.")
    print(f"Output: {DIR_OUT}")


if __name__ == "__main__":
    np.random.seed(tm_mod.SEED)
    main()