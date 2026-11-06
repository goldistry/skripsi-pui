"""
app/topic_modeling/compare_embedding.py   v3.0 (26 Okt 2026)
(taruh SEFOLDER dengan topic_modeling.py; hanya membaca + menulis laporan, korpus TIDAK diubah)

Dua peran:
  1. PUSTAKA untuk grid_embedding.py & analisis_embedding.py: daftar model (MODEL), pembuatan embedding dengan cache
     per teks (embedding_model), UMAP ber-cache (umap_model), dan Tee (cetak ke layar + file).
  2. UJI KEKOKOHAN TOPIK LINTAS MODEL (kalau dijalankan langsung): semua model aktif diperlakukan SAMA PERSIS
     (teks sama, UMAP topic_modeling.UMAP_PARAMS, konfigurasi klaster topic_modeling.FINAL), lalu dicek topik FINAL
     SPECTER2 mana yang juga muncul di model lain. Topik yang muncul di semua model = topik kuat, bukan artefak satu
     model. Skrip ini TIDAK memilih model (pemilihan model ada di analisis_embedding.py MODE "seleksi").

Yang dilaporkan (semua pada konfigurasi YANG SAMA untuk semua model, supaya granularitas setara):
  - per konfigurasi di GRID: jumlah topik, % outlier, c_v, NPMI (tabel pivot)
  - pada konfigurasi FINAL: metrik, stabilitas seed UMAP (AMI & % topik muncul ulang), % outlier paper Informatika,
    sebaran cosine pasangan acak
  - AMI antar-model (konfigurasi FINAL)
  - tiap topik SPECTER2 FINAL: sama / tergabung utuh / terpecah di model lain (Jaccard terbaik + porsi)
  (v3.0: aturan lama "konfigurasi terbaik = C_v tertinggi" DIHAPUS karena C_v memihak topik sedikit; stabilitas lama
   juga dibandingkan di konfigurasi yang berbeda-beda per model -> tidak adil.)

Model:
  specter2  : embedding yang sudah ada (data/embedding/specter2.npy, adapter proximity), tidak dihitung ulang
  e5q       : intfloat/e5-base-v2 (umum; mean pooling, awalan 'query: ' = anjuran E5 untuk tugas simetris seperti
              clustering; 'passage: ' hanya untuk sisi dokumen pada pencarian. Perlu dicek di kartu model HF.)
  scincl    : malteos/scincl (khusus paper ilmiah, berbasis sitasi; CLS, judul[SEP]abstrak)
  mpnet     : sentence-transformers/all-mpnet-base-v2 (umum; mean pooling; batas 384 token)
  bge       : BAAI/bge-base-en-v1.5 (umum; CLS)
  e5        : e5-base-v2 awalan 'passage: ' (versi awal, pembanding pengaruh awalan)  [tidak aktif di uji ini]
  me5_asli  : multilingual-e5-base pada teks BAHASA ASLI (menguji pengaruh terjemahan)  [tidak aktif]
Unduhan pertama ~420-450 MB per model, disimpan di cache HuggingFace. Tidak perlu HF_TOKEN.

Cache: embedding -> data/embedding/banding/<kode>.npy (+ _hash.csv, dipakai ulang kalau teksnya sama)
       UMAP      -> data/embedding/banding/umap_<kode>_nn<nn>_d<dim>[_s<seed>]_<n>.npy (nama SAMA dgn grid_embedding)
Output: data/topik/banding_embedding/
          grid_semua.csv, ringkasan_model.csv, ami_antar_model.csv, topik_lintas_model.csv,
          topik_<kode>.csv (isi topik konfigurasi FINAL), label_per_model.csv, ringkasan.txt
"""

import hashlib
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score

import topic_modeling as tm_mod

# ─────────────────────────────────────────────
# PENGATURAN
# ─────────────────────────────────────────────
MODEL = [
    dict(kode="specter2", nama="SPECTER2 proximity (dipakai sekarang)", aktif=True),
    dict(kode="scincl", nama="SciNCL", hf="malteos/scincl", pooling="cls", gabung="sep", maks=512, aktif=True),
    dict(kode="mpnet", nama="all-mpnet-base-v2", hf="sentence-transformers/all-mpnet-base-v2", pooling="mean",
         gabung="titik", maks=384, aktif=True),
    dict(kode="bge", nama="bge-base-en-v1.5", hf="BAAI/bge-base-en-v1.5", pooling="cls", gabung="titik", maks=512,
         aktif=True),
    dict(kode="e5q", nama="e5-base-v2 (awalan query:)", hf="intfloat/e5-base-v2", pooling="mean", gabung="titik",
         maks=512, awalan="query: ", aktif=True),
    dict(kode="e5", nama="e5-base-v2 (awalan passage:, versi awal)", hf="intfloat/e5-base-v2", pooling="mean",
         gabung="titik", maks=512, awalan="passage: ", aktif=False),
    dict(kode="me5_asli", nama="multilingual-e5-base (teks ASLI)", hf="intfloat/multilingual-e5-base",
         pooling="mean", gabung="titik", maks=512, awalan="query: ", teks="asli", aktif=False),
]

# grid yang sama utk semua model (mencakup konfigurasi FINAL kita: mcs 20, ms 5)
GRID = [dict(metode="hdbscan", min_cluster_size=m, min_samples=s) for m in (15, 20, 30) for s in (None, 5)]
SEED_STAB = [7, 2024]
JACCARD_STABIL = 0.5
ISI_GABUNG = 0.6     # >= 60% paper satu topik masuk ke satu topik model lain -> dianggap 'tergabung' (utuh)
BATCH = 16
PRODI_CEK = r"informatika"          # % outlier khusus paper prodi ini (dugaan: paper ML terapan terpencar)
N_PASANGAN_ACAK = 5000

DIR_EMB = tm_mod.BASE_DIR / "data" / "embedding" / "banding"
DIR_OUT = tm_mod.OUT_DIR / "banding_embedding"


class Tee:
    """Cetak ke layar sekaligus simpan ke ringkasan.txt."""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def rapikan(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


# ─────────────────────────────────────────────
# EMBEDDING
# ─────────────────────────────────────────────
def teks_model(df_l: pd.DataFrame, m: dict) -> list:
    if m.get("teks") == "asli":
        pasangan = [(rapikan(j), rapikan(a)) for j, a in zip(df_l["judul"], df_l["abstract"])]
    else:
        pasangan = [(rapikan(j).rstrip("."), rapikan(a)) for j, a in zip(df_l["title_en"], df_l["abstract_en_bersih"])]
    # SciNCL (spt SPECTER): judul + token [SEP] + abstrak, tanpa spasi (sesuai kartu model); model lain: "judul. abstrak"
    sambung = "[SEP]" if m.get("gabung") == "sep" else ". "
    return [m.get("awalan", "") + (j + sambung + a if a else j) for j, a in pasangan]


def hitung_embedding(teks: list, m: dict) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(m["hf"])
    mdl = AutoModel.from_pretrained(m["hf"]).to(dev).eval()
    print(f"  {m['hf']} dimuat di {dev}")
    hasil, t0 = [], time.time()
    for i in range(0, len(teks), BATCH):
        x = tok(teks[i:i + BATCH], padding=True, truncation=True, max_length=m["maks"], return_tensors="pt").to(dev)
        with torch.no_grad():
            h = mdl(**x).last_hidden_state
        if m["pooling"] == "cls":
            v = h[:, 0]
        else:   # mean pooling (abaikan padding)
            mask = x["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        hasil.append(v.cpu().numpy().astype(np.float32))
        s = min(i + BATCH, len(teks))
        if s % (BATCH * 20) == 0 or s == len(teks):
            print(f"    {s}/{len(teks)} ({time.time() - t0:.0f} dtk)")
    return np.vstack(hasil)


def embedding_model(df_l: pd.DataFrame, m: dict) -> np.ndarray:
    """Cache per teks (hash): jalan ulang tidak menghitung ulang."""
    DIR_EMB.mkdir(parents=True, exist_ok=True)
    f_npy, f_hash = DIR_EMB / f"{m['kode']}.npy", DIR_EMB / f"{m['kode']}_hash.csv"
    teks = teks_model(df_l, m)
    hashes = [hashlib.md5(t.encode("utf-8")).hexdigest() for t in teks]
    lama = {}
    if f_npy.exists() and f_hash.exists():
        e = np.load(f_npy)
        h = pd.read_csv(f_hash, dtype=str)["hash"].tolist()
        lama = {k: e[i] for i, k in enumerate(h) if i < len(e)}
    perlu = [i for i, h in enumerate(hashes) if h not in lama]
    if perlu:
        print(f"  perlu di-embed: {len(perlu)} (cache {len(lama)})")
        baru = hitung_embedding([teks[i] for i in perlu], m)
        for k, i in enumerate(perlu):
            lama[hashes[i]] = baru[k]
    E = np.vstack([lama[h] for h in hashes]).astype(np.float32)
    np.save(f_npy, E)
    pd.DataFrame({"hash": hashes}).to_csv(f_hash, index=False)
    return E


def nama_umap(kode: str, nn: int, dim: int, seed: int, n: int):
    """Nama cache UMAP, SAMA dengan grid_embedding.umap_ruang (supaya peta yang sama tidak dihitung dua kali)."""
    akhiran = "" if seed == tm_mod.SEED else f"_s{seed}"
    return DIR_EMB / f"umap_{kode}_nn{nn}_d{dim}{akhiran}_{n}.npy"


def umap_model(E: np.ndarray, kode: str, seed: int) -> np.ndarray:
    nn, dim = tm_mod.UMAP_PARAMS["n_neighbors"], tm_mod.UMAP_PARAMS["n_components"]
    if kode == "specter2" and seed == tm_mod.SEED:
        return tm_mod.umap_reduce(E, dim, "dok")      # cache yg sama dgn model final -> label identik dgn final
    from umap import UMAP
    DIR_EMB.mkdir(parents=True, exist_ok=True)
    f = nama_umap(kode, nn, dim, seed, len(E))
    f_lama = DIR_EMB / f"umap_{kode}_{seed}_{len(E)}.npy"          # nama lama (sebelum v3.0)
    for kand in (f, f_lama):
        if kand.exists():
            return np.load(kand)
    t0 = time.time()
    R = UMAP(**dict(tm_mod.UMAP_PARAMS, random_state=seed)).fit_transform(E)
    np.save(f, R)
    print(f"  UMAP {kode} seed={seed}: {time.time() - t0:.0f} dtk")
    return R


# ─────────────────────────────────────────────
# UKURAN
# ─────────────────────────────────────────────
def himpunan(lab: np.ndarray) -> dict:
    return {t: set(np.where(lab == t)[0]) for t in set(lab.tolist()) if t != -1}


def jaccard_terbaik(A: set, kandidat: dict) -> float:
    return max((len(A & B) / len(A | B) for B in kandidat.values()), default=0.0)


def kompresi_cosine(E: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    i = rng.integers(0, len(E), N_PASANGAN_ACAK)
    j = rng.integers(0, len(E), N_PASANGAN_ACAK)
    ok = i != j
    c = (En[i[ok]] * En[j[ok]]).sum(1)
    return {"cos_acak_rata2": round(float(c.mean()), 3), "cos_acak_p5": round(float(np.percentile(c, 5)), 3),
            "cos_acak_p95": round(float(np.percentile(c, 95)), 3)}


def isi_topik(tm, topics: np.ndarray, judul: pd.Series) -> pd.DataFrame:
    rows = []
    for t, n in pd.Series(topics[topics != -1]).value_counts().items():
        idx = np.where(topics == t)[0][:3]
        rows.append({"topik": int(t), "jumlah": int(n),
                     "kata_kunci": ", ".join(w for w, _ in (tm.get_topic(int(t)) or [])[:8]),
                     "contoh_judul": " || ".join(judul.iloc[idx].str[:90])})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# UTAMA
# ─────────────────────────────────────────────
def stabilitas_seed(E, kode, cfg, topics):
    """% topik yang muncul ulang (Jaccard >= 0,5) dan AMI terhadap seed utama, rata-rata SEED_STAB."""
    top0, stab, ami = himpunan(topics), [], []
    for sd in SEED_STAB:
        lab = np.asarray(tm_mod.buat_klaster(cfg).fit_predict(umap_model(E, kode, sd)))
        tv = himpunan(lab)
        stab.append(np.mean([jaccard_terbaik(A, tv) >= JACCARD_STABIL for A in top0.values()]) if top0 else np.nan)
        ami.append(adjusted_mutual_info_score(topics, lab))
    return round(100 * float(np.mean(stab)), 0), round(float(np.mean(ami)), 3)


def main():
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(DIR_OUT / "ringkasan.txt")

    df, E_spec, layak, docs = tm_mod.muat_data()
    df_l = df.loc[layak].reset_index(drop=True)
    judul = df_l["title_en"].where(df_l["title_en"] != "", df_l.get("judul", ""))
    penilai = tm_mod.Penilai(docs)
    aktif = [m for m in MODEL if m["aktif"]]
    if any(m.get("teks") == "asli" for m in aktif) and not {"judul", "abstract"} <= set(df_l.columns):
        raise SystemExit("Kolom judul/abstract (teks asli) tidak ada di corpus -> matikan me5_asli.")
    prodi_cek = df_l["prodi"].str.contains(PRODI_CEK, case=False, regex=True).to_numpy() \
        if "prodi" in df_l.columns else None
    final = dict(tm_mod.FINAL)
    if final.get("metode") != "hdbscan":
        raise SystemExit("Uji kekokohan ini disusun untuk FINAL berbasis HDBSCAN (lihat topic_modeling.FINAL).")
    grid_cfg = GRID + ([final] if final not in GRID else [])
    print(f"Model aktif: {', '.join(m['kode'] for m in aktif)} | UMAP {tm_mod.UMAP_PARAMS} | "
          f"konfigurasi FINAL {tm_mod.nama_cfg(final)} | dokumen {len(docs)}")

    grid_rows, ring_rows, label_final = [], [], {}
    tm_final = {}
    for m in aktif:
        print("\n" + "=" * 100 + f"\n{m['kode']}: {m['nama']}\n" + "=" * 100)
        t0 = time.time()
        E = E_spec[layak] if m["kode"] == "specter2" else embedding_model(df_l, m)
        print(f"  embedding {E.shape} ({time.time() - t0:.0f} dtk)")
        R = umap_model(E, m["kode"], tm_mod.SEED)
        for cfg in grid_cfg:
            tm, topics = tm_mod.jalankan_bertopic(docs, R, cfg)
            mt = tm_mod.metrik(tm, topics, R, penilai)
            nama = tm_mod.nama_cfg(cfg)
            grid_rows.append({"model": m["kode"], "konfigurasi": nama, **mt})
            print(f"  {nama:26s} topik={mt['n_topik']:3d} outlier={mt['outlier_pct']:5.1f}% "
                  f"terbesar={mt['topik_terbesar_pct']:4.1f}% c_v={mt['c_v']} npmi={mt['c_npmi']} "
                  f"div={mt['diversity']}")
            if cfg == final:
                label_final[m["kode"]] = topics
                tm_final[m["kode"]] = tm
                r = {"model": m["kode"], "nama": m["nama"], "konfigurasi": nama,
                     **{k: mt.get(k) for k in ("n_topik", "outlier_pct", "topik_terbesar_pct", "c_v", "c_npmi",
                                               "diversity")}}
                if prodi_cek is not None and prodi_cek.any():
                    r["outlier_pct_" + PRODI_CEK] = round(100 * float((topics[prodi_cek] == -1).mean()), 1)
                r["pct_topik_stabil_seed"], r["AMI_seed_rata2"] = stabilitas_seed(E, m["kode"], cfg, topics)
                r.update(kompresi_cosine(E))
                r["detik_total"] = round(time.time() - t0, 0)
                ring_rows.append(r)
                isi_topik(tm, topics, judul).to_csv(DIR_OUT / f"topik_{m['kode']}.csv", index=False,
                                                    encoding="utf-8-sig")
                print(f"  -> FINAL {nama}: stabil seed {r['pct_topik_stabil_seed']:.0f}% | AMI seed "
                      f"{r['AMI_seed_rata2']} | cos acak {r['cos_acak_rata2']} (p5-p95 {r['cos_acak_p5']}-"
                      f"{r['cos_acak_p95']})")

    grid = pd.DataFrame(grid_rows)
    ring = pd.DataFrame(ring_rows)
    grid.to_csv(DIR_OUT / "grid_semua.csv", index=False, encoding="utf-8-sig")
    ring.to_csv(DIR_OUT / "ringkasan_model.csv", index=False, encoding="utf-8-sig")

    kode = list(label_final)
    A = pd.DataFrame([[round(adjusted_mutual_info_score(label_final[a], label_final[b]), 3) for b in kode]
                      for a in kode], index=kode, columns=kode)
    A.to_csv(DIR_OUT / "ami_antar_model.csv", encoding="utf-8-sig")
    lab_df = pd.DataFrame({"paper_id": df_l["paper_id"], "judul": judul})
    for k_, v in label_final.items():
        lab_df[f"{k_}_final"] = v
    lab_df.to_csv(DIR_OUT / "label_per_model.csv", index=False, encoding="utf-8-sig")

    # topik SPECTER2 FINAL: muncul juga di model lain? (semua model memakai konfigurasi FINAL -> granularitas setara)
    #   sama      : ada topik dgn Jaccard >= 0.5
    #   tergabung : Jaccard < 0.5 tapi >= ISI_GABUNG paper-nya masuk SATU topik (utuh, digabung dgn topik lain)
    #   terpecah  : paper-nya tersebar ke beberapa topik / jadi outlier -> topik ini bergantung pada model
    lintas = None
    if "specter2" in label_final and len(label_final) > 1:
        lab_ref, tm_ref = label_final["specter2"], tm_final["specter2"]
        lain = [k_ for k_ in label_final if k_ != "specter2"]
        rows = []
        for t, S in sorted(himpunan(lab_ref).items(), key=lambda x: -len(x[1])):
            row = {"topik_final": int(t), "jumlah": len(S),
                   "kata_kunci": ", ".join(w for w, _ in (tm_ref.get_topic(int(t)) or [])[:6])}
            n_sama = n_utuh = 0
            for k_ in lain:
                lab_k, tm_k = label_final[k_], tm_final[k_]
                j = jaccard_terbaik(S, himpunan(lab_k))
                isi = pd.Series(lab_k[list(S)])
                vc = isi[isi != -1].value_counts()
                porsi = float(vc.iloc[0] / len(S)) if len(vc) else 0.0
                status = "sama" if j >= JACCARD_STABIL else "tergabung" if porsi >= ISI_GABUNG else "terpecah"
                n_sama += status == "sama"
                n_utuh += status in ("sama", "tergabung")
                row[f"jaccard_{k_}"] = round(j, 2)
                row[f"porsi_satu_topik_{k_}"] = round(porsi, 2)
                row[f"outlier_{k_}"] = round(float((isi == -1).mean()), 2)
                row[f"status_{k_}"] = status
                row[f"ke_topik_{k_}"] = (", ".join(w for w, _ in (tm_k.get_topic(int(vc.index[0])) or [])[:4])
                                         if len(vc) and status == "tergabung" else "")
            row["n_model_sama"] = n_sama
            row["n_model_utuh"] = n_utuh
            rows.append(row)
        lintas = pd.DataFrame(rows)
        lintas.to_csv(DIR_OUT / "topik_lintas_model.csv", index=False, encoding="utf-8-sig")

    pv = grid.pivot_table(index="konfigurasi", columns="model", values=["n_topik", "outlier_pct", "c_v", "c_npmi"],
                          aggfunc="first")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 100 + f"\nRINGKASAN PER MODEL (semua pada konfigurasi FINAL {tm_mod.nama_cfg(final)})\n" + "=" * 100)
    print(ring.drop(columns=["nama", "detik_total"]).to_string(index=False))
    print("Catatan: c_v/NPMI/diversity sebanding (teks & tokenisasi sama) TETAPI dibaca bersama jumlah topik "
          "(C_v naik kalau topik sedikit). Pemilihan model ada di analisis_embedding.py, bukan di sini.")
    print("\nPERBANDINGAN PADA KONFIGURASI YANG SAMA")
    for ukuran in ("n_topik", "outlier_pct", "c_v", "c_npmi"):
        print(f"-- {ukuran}")
        print(pv[ukuran][[k_ for k_ in kode if k_ in pv[ukuran].columns]].to_string())
    print("\nAMI ANTAR-MODEL pada konfigurasi FINAL (1 = pembagian dokumen identik, ~0 = tidak berhubungan)")
    print(A.to_string())
    if lintas is not None:
        lain = [k_ for k_ in label_final if k_ != "specter2"]
        print(f"\nTOPIK SPECTER2 FINAL DI MODEL LAIN (Jaccard terbaik; >= {JACCARD_STABIL} dianggap topik yang sama)")
        ringkas = lintas[["topik_final", "jumlah"]].copy()
        ringkas["kata_kunci"] = lintas["kata_kunci"].str[:45]
        for k_ in lain:
            ringkas[k_] = [f"{st[:4]} {j:.2f}" + (f" -> {ke[:30]}" if ke else "")
                           for st, j, ke in zip(lintas[f"status_{k_}"], lintas[f"jaccard_{k_}"],
                                                lintas[f"ke_topik_{k_}"])]
        ringkas["sama"] = lintas["n_model_sama"]
        ringkas["utuh"] = lintas["n_model_utuh"]
        print(ringkas.to_string(index=False))
        print(f"(sama = Jaccard >= {JACCARD_STABIL}; terg = tergabung utuh ke topik lebih besar (>= "
              f"{ISI_GABUNG:.0%} paper di satu topik); terp = terpecah/jadi outlier)")
        print(f"Topik SAMA di semua {len(lain)} model lain: {int((lintas['n_model_sama'] == len(lain)).sum())} dari "
              f"{len(lintas)} | UTUH di semua: {int((lintas['n_model_utuh'] == len(lain)).sum())} | "
              f"terpecah di semua: {int((lintas['n_model_utuh'] == 0).sum())}")
    elif "specter2" not in label_final:
        print("\n[i] specter2 tidak aktif -> perbandingan topik lintas model dilewati.")
    print(f"\nOutput: {DIR_OUT}")


if __name__ == "__main__":
    np.random.seed(tm_mod.SEED)
    main()