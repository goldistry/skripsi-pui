"""
app/topic_modeling/tahap_c.py   v1.5 (10 Nov 2026: + ruang=e5 -> tahap C diulang di ruang E5, folder tahapC_e5;
                                v1.4: + banding=embedding -> SPECTER2 vs E5 dinilai buta, folder tahapE;
                                v1.3: file validasi peneliti dicari otomatis; v1.1: tanpa keputusan_tahapB.txt)
(sefolder dengan topic_modeling.py, embedding_analysis.py, grid_embedding.py, compare_embedding.py, nilai_ai.py)

TAHAP C: HDBSCAN vs K-Means pada JUMLAH TOPIK YANG SAMA, di ruang yang SAMA (SPECTER2 -> UMAP nn15 d50, seed 42),
pada kondisi AKHIR: outlier HDBSCAN sudah ditempel ke topik terdekat dengan batas P10 (sama dengan MODE final di
topic_modeling.py), karena K-Means memang memasukkan semua paper ke topik.
  HDBSCAN = FINAL di topic_modeling.py (hasil tahap B).
  K-Means = k-means++ (n_init 10) dengan k = jumlah topik HDBSCAN di seed 42.

URUTAN
  1. python tahap_c.py jalankan
       -> aturan_tahapC.txt (ditulis SEBELUM hasil), metrik otomatis, uji 5 seed, file penilaian buta
          (topik kedua metode dicampur acak dalam satu file, tanpa kode metode dan tanpa jumlah paper).
  2. Penilai AI (rubrik sama dengan uji embedding):
       python nilai_ai.py folder=tahapC                     -> Gemini, hasil di tahapC/penilai_<model>/
       Claude (chat): beri file tahapC/sesi1/nilai_topik.xlsx + prompt penilaian yang sama seperti uji embedding,
       lalu simpan hasilnya sebagai tahapC/penilai_claude/nilai_topik.csv (kolom id, nilai, catatan; semua baris).
  3. python tahap_c.py validasi
       -> tahapC/validasi/nilai_topik.*: sampel acak berimbang (N_VALIDASI_PER_METODE topik per metode) untuk
          dinilai PENELITI dengan rubrik yang sama, TANPA membuka hasil penilai AI.
  4. python tahap_c.py cek      -> cek format semua file penilai (kunci tetap tertutup).
  5. python tahap_c.py rekap    -> buka kunci: skor per metode, kesepakatan penilai, keputusan sesuai aturan.

BANDING EMBEDDING (v1.4, saran pembimbing 9-10 Nov): tambahkan  banding=embedding  di SEMUA perintah, folder tahapE/.
  SPECTER2 = konfigurasi FINAL (UMAP nn15 d50, HDBSCAN mcs10 ms5) vs E5 = KONFIG_E5 (perwakilan E5 terbaik dari
  tuning_e5q), masing-masing di ruangnya sendiri, kondisi AKHIR (outlier ditempel batas P10 di ruang embedding
  masing-masing). Penilaian buta, rubrik, penilai, dan aturan seri SAMA dengan tahap C; seri -> SPECTER2.
    python tahap_c.py jalankan banding=embedding
    python nilai_ai.py folder=tahapE          (+ Claude chat -> tahapE/penilai_claude/nilai_topik.csv)
    python tahap_c.py validasi banding=embedding  -> isi tahapE/validasi/nilai_topik
    python tahap_c.py cek banding=embedding   -> python tahap_c.py rekap banding=embedding

TAHAP C DI RUANG E5 (v1.5, menindaklanjuti rekap tahapE 10 Nov 2026: E5 lebih baik, aturan_tahapE butir 5):
  tambahkan  ruang=e5  di SEMUA perintah, folder tahapC_e5/. Hasil tahap C SPECTER2 di tahapC/ dan banding di
  tahapE/ TIDAK disentuh (kode menolak jalan kalau folder tujuan bukan tahapC_e5).
  HDBSCAN = KONFIG_E5 (ruang E5 UMAP nn15 d32, seed 42); K-Means k = jumlah topik HDBSCAN-E5 seed 42, ruang sama;
  outlier ditempel batas P10 di ruang E5 asli (sama dengan tahapE). Rubrik, penilai, aturan seri SAMA; seri -> HDBSCAN.
    python tahap_c.py jalankan ruang=e5
    python nilai_ai.py folder=tahapC_e5       (+ Claude CHAT BARU -> tahapC_e5/penilai_claude/nilai_topik.csv)
    python tahap_c.py validasi ruang=e5   -> isi tahapC_e5/validasi/nilai_topik
    python tahap_c.py cek ruang=e5        -> python tahap_c.py rekap ruang=e5

OUTPUT (data/topik/tahapC/; banding=embedding -> data/topik/tahapE/; ruang=e5 -> data/topik/tahapC_e5/)
  aturan_tahapC.txt      aturan keputusan (bertanggal, ditulis sebelum hasil)
  tahapC_metrik.csv      metrik otomatis seed 42: HDBSCAN sebelum tempel, HDBSCAN akhir, K-Means
  tahapC_seed.csv        konsistensi antar-seed UMAP per metode (AMI, % topik muncul ulang, jumlah topik)
  tahapC_label.csv       label tiap paper pembentuk topik (paper_id, hdbscan_awal, hdbscan_akhir, kmeans)
  sesi1/nilai_topik.*    file buta untuk penilai
  _kunci_sendiri/        kunci metode (JANGAN dibuka sebelum rekap)
  rekap_penilaian.csv, rekap_kesepakatan.csv, rekap_keputusan.csv   (setelah rekap)
"""

import hashlib
import json
import os
import shutil
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score

import embedding_analysis as ea
import compare_embedding as ce
import grid_embedding as ge
import topic_modeling as tm

# ─────────────────────────────────────────────
# PENGATURAN
# ─────────────────────────────────────────────
MODE = "jalankan"                    # "jalankan" -> nilai_ai.py folder=tahapC (+ Claude) -> "validasi" -> "cek" -> "rekap"
N_VALIDASI_PER_METODE = 10           # sampel validasi peneliti: sekian topik per metode (berimbang)
TIMPA = False                        # True = buat ulang file buta walau sudah ada (yang lama diarsipkan, tidak dihapus)
SEEDS = [tm.SEED] + list(ea.SEED_TAMBAHAN)          # 42 + 4 seed lain (sama dengan tahap A/B)
JACCARD = ce.JACCARD_STABIL                         # 0,5: topik dianggap muncul ulang
SERI_RATA2, SERI_PCT1 = ea.SERI_RATA2, ea.SERI_PCT1  # 0,20 dan 5 poin (sama dengan uji embedding)
ALPHA_LEMAH = 0.4
METODE_ACUAN = "HDBSCAN"             # pemenang kalau seri
METODE_LAWAN = "K-Means"
BANDING = "algoritma"                # "algoritma" (HDBSCAN vs K-Means, tahapC) | "embedding" (SPECTER2 vs E5, tahapE)
RUANG = "specter2"                   # v1.5: ruang tahap C: "specter2" (tahapC/) | "e5" (tahapC_e5/)
# v1.4: perwakilan E5 = konfigurasi E5 terbaik (isi topik) dari daftar pendek tuning_e5q + uji mcs (10 Nov 2026)
KONFIG_E5 = ("e5q", 15, 32, dict(metode="hdbscan", min_cluster_size=15, min_samples=5))

DIR_C = tm.OUT_DIR / "tahapC"
DIR_KUNCI = DIR_C / "_kunci_sendiri"     # nama sama dgn uji embedding supaya nilai_ai.py bisa membaca
PAKSA = False
# v1.3: nilai peneliti = sampel validasi (id V..). Dicari di validasi/nilai_topik; kalau di sana kosong dan file
# berid V.. tersimpan di sesi1/nilai_topik.csv, file itu yang dipakai (tidak perlu dipindah).


def nama_k(k: int) -> dict:
    return dict(metode="kmeans", k=int(k))


def nama_folder() -> str:
    return DIR_C.name


# ─────────────────────────────────────────────
# ATURAN (ditulis sebelum hasil)
# ─────────────────────────────────────────────
def tulis_aturan_embedding():
    f = DIR_C / "aturan_tahapE.txt"
    if f.exists():
        return
    nn, dim = tm.UMAP_FINAL
    k5, nn5, d5, c5 = KONFIG_E5
    teks = (
        f"Aturan banding embedding (SPECTER2 vs E5, penilaian buta), ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil.\n\n"
        f"Latar: saran pembimbing (9 Nov 2026) - E5 dibawa sampai tuning HDBSCAN dengan grid yang sama; perbandingan isi\n"
        f"sebelumnya hanya dibaca tidak buta, jadi diulang dengan penilaian buta seperti tahap A dan C.\n"
        f"1. SPECTER2 = UMAP nn{nn} d{dim} + {tm.nama_cfg(tm.FINAL)} (keputusan tahap B, uji dimensi, uji mcs).\n"
        f"   E5 ({k5}) = UMAP nn{nn5} d{d5} + {tm.nama_cfg(c5)} (perwakilan E5: dipilih dari daftar pendek\n"
        f"   tuning_e5q lewat isi topik, jumlah topik setara dengan SPECTER2). Seed {tm.SEED}.\n"
        f"2. Kondisi akhir: outlier masing-masing ditempel ke topik terdekat bila kemiripan cosine (ruang embedding\n"
        f"   masing-masing) >= persentil {tm.PERSENTIL_AUTO} kemiripan anggota asli ke centroid topiknya.\n"
        f"3. Penentu = penilaian buta per topik, rubrik 1/2/3 sama dengan uji embedding & tahap C. Topik kedua embedding\n"
        f"   dicampur acak dalam satu file, tanpa kode embedding dan tanpa jumlah paper. Penilai: Gemini (nilai_ai.py),\n"
        f"   Claude (chat baru), validasi peneliti {2 * N_VALIDASI_PER_METODE} topik ({N_VALIDASI_PER_METODE} per embedding)\n"
        f"   tanpa melihat nilai AI. Skor = rata-rata antar-penilai AI dari rata-rata nilai terbobot jumlah paper dan\n"
        f"   % topik bernilai 1.\n"
        f"4. SERI kalau |selisih rata-rata| < {SERI_RATA2} DAN |selisih % nilai 1| < {SERI_PCT1:g} poin -> SPECTER2\n"
        f"   (aturan seri tahap A: model khusus teks ilmiah). Arah lain sama dengan tahap C butir 4. Alpha ordinal\n"
        f"   semua penilai < {ALPHA_LEMAH} -> dianggap seri.\n"
        f"5. Kalau E5 lebih baik: tahap C, model final, dan penamaan topik diulang dengan E5 (dibahas dulu dengan\n"
        f"   pembimbing). Metrik otomatis & konsistensi {len(SEEDS)} seed dilaporkan, tidak menentukan.\n"
        f"6. Hasil yang sudah keluar tidak diulang dengan pengaturan lain untuk mendapat hasil berbeda.\n")
    f.write_text(teks, encoding="utf-8")
    print(f"Aturan ditulis: {f}")


def tulis_aturan():
    f = DIR_C / "aturan_tahapC.txt"
    if f.exists():
        return
    nn, dim = tm.UMAP_FINAL
    teks = (
        f"Aturan tahap C (HDBSCAN vs K-Means), ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil keluar.\n\n"
        f"1. Ruang: SPECTER2 -> UMAP nn{nn} d{dim} (sama dengan tahap B), seed {tm.SEED}.\n"
        f"   HDBSCAN = {tm.nama_cfg(tm.FINAL)} (keputusan tahap B).\n"
        f"   K-Means = k-means++ (n_init 10), k = jumlah topik HDBSCAN di seed {tm.SEED}.\n"
        f"2. Kondisi akhir: outlier HDBSCAN ditempel ke topik terdekat bila kemiripan cosine (ruang SPECTER2 768 d)\n"
        f"   >= persentil {tm.PERSENTIL_AUTO} kemiripan anggota asli ke centroid topiknya (sama dengan MODE final).\n"
        f"   Sisanya tetap tanpa topik dan persentasenya dilaporkan. K-Means memasukkan semua paper ke topik.\n"
        f"3. Penentu = penilaian buta per topik dengan rubrik 1/2/3 yang sama dengan uji embedding. Topik kedua metode\n"
        f"   dicampur acak dalam satu file, tanpa kode metode dan tanpa jumlah paper.\n"
        f"   Penilai: penilai AI (Gemini lewat nilai_ai.py; Claude lewat chat) + validasi peneliti pada\n"
        f"   {2 * N_VALIDASI_PER_METODE} topik acak ({N_VALIDASI_PER_METODE} per metode) tanpa melihat nilai AI.\n"
        f"   Skor per metode = rata-rata antar-penilai AI dari: rata-rata nilai terbobot jumlah paper, dan % topik\n"
        f"   bernilai 1. Sampel validasi hanya untuk kesepakatan, bukan skor.\n"
        f"4. SERI kalau |selisih rata-rata| < {SERI_RATA2} DAN |selisih % nilai 1| < {SERI_PCT1:g} poin -> {METODE_ACUAN}\n"
        f"   (bisa membiarkan paper yang tidak cocok ke topik mana pun tetap tanpa topik, sehingga topik tidak\n"
        f"   tercampur paper yang dipaksa masuk).\n"
        f"   - rata-rata lebih tinggi >= {SERI_RATA2} -> metode itu lebih baik, kecuali % nilai 1-nya juga lebih tinggi\n"
        f"     >= {SERI_PCT1:g} poin (bertentangan -> dibahas dengan pembimbing);\n"
        f"   - rata-rata seri tetapi % nilai 1 lebih rendah >= {SERI_PCT1:g} poin -> metode itu lebih baik.\n"
        f"   Krippendorff's alpha ordinal semua penilai (AI + validasi) < {ALPHA_LEMAH} -> kesepakatan lemah, hasil\n"
        f"   dianggap seri.\n"
        f"5. Metrik otomatis (C_v, NPMI, diversity, silhouette, ukuran topik, kohesi) dan konsistensi {len(SEEDS)} seed UMAP\n"
        f"   (AMI terhadap seed {tm.SEED}; % topik muncul ulang = Jaccard >= {JACCARD}) DILAPORKAN, tidak menentukan:\n"
        f"   C_v cenderung lebih tinggi untuk topik lebar, silhouette memihak klaster bulat (bentuk K-Means), dan K-Means\n"
        f"   dengan k tetap tidak setara dengan HDBSCAN yang jumlah topiknya ikut berubah antar-seed.\n"
        f"   Di uji seed, paper yang tetap tanpa topik dihitung sebagai satu label (sama dengan tahap B); K-Means\n"
        f"   memakai random_state = seed itu.\n"
        f"6. Hasil yang sudah keluar tidak diulang dengan pengaturan lain untuk mendapat hasil berbeda.\n")
    f.write_text(teks, encoding="utf-8")
    print(f"Aturan ditulis: {f}")


def tulis_aturan_e5():
    """v1.5: aturan tahap C di ruang E5 (folder tahapC_e5)."""
    f = DIR_C / "aturan_tahapC.txt"
    if f.exists():
        return
    k5, nn5, d5, c5 = KONFIG_E5
    teks = (
        f"Aturan tahap C DI RUANG E5 (HDBSCAN vs K-Means), ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil keluar.\n\n"
        f"Latar: rekap banding embedding (tahapE, 10 Nov 2026) -> E5 lebih baik menurut aturan_tahapE.txt; butir 5 aturan\n"
        f"itu mewajibkan tahap C diulang dengan E5. Hasil tahap C di ruang SPECTER2 (folder tahapC/) disimpan apa adanya\n"
        f"dan dilaporkan sebagai riwayat; tidak diubah dan tidak dipakai untuk keputusan ini.\n"
        f"1. Ruang: E5 ({k5}) -> UMAP nn{nn5} d{d5} (sama dengan tahapE), seed {tm.SEED}.\n"
        f"   HDBSCAN = {tm.nama_cfg(c5)} (perwakilan E5 di tahapE).\n"
        f"   K-Means = k-means++ (n_init 10), k = jumlah topik HDBSCAN-E5 di seed {tm.SEED}, ruang yang sama.\n"
        f"2. Kondisi akhir: outlier HDBSCAN ditempel ke topik terdekat bila kemiripan cosine (ruang E5 asli, sama dengan\n"
        f"   tahapE) >= persentil {tm.PERSENTIL_AUTO} kemiripan anggota asli ke centroid topiknya. Sisanya tetap tanpa topik\n"
        f"   dan persentasenya dilaporkan. K-Means memasukkan semua paper ke topik.\n"
        f"3. Penentu = penilaian buta per topik dengan rubrik 1/2/3 yang sama dengan uji embedding, tahap C, dan tahapE.\n"
        f"   Topik kedua metode dicampur acak dalam satu file, tanpa kode metode dan tanpa jumlah paper.\n"
        f"   Penilai: Gemini (nilai_ai.py), Claude (chat BARU yang belum pernah melihat file tahapE), validasi peneliti\n"
        f"   {2 * N_VALIDASI_PER_METODE} topik ({N_VALIDASI_PER_METODE} per metode) tanpa melihat nilai AI.\n"
        f"   Skor per metode = rata-rata antar-penilai AI dari rata-rata nilai terbobot jumlah paper dan % topik bernilai 1.\n"
        f"   Keterbatasan yang dicatat sejak awal: topik HDBSCAN-E5 sudah pernah dinilai di tahapE, sehingga peneliti\n"
        f"   mungkin mengenali sebagian topik; ini dilaporkan, tidak mengubah prosedur.\n"
        f"4. SERI kalau |selisih rata-rata| < {SERI_RATA2} DAN |selisih % nilai 1| < {SERI_PCT1:g} poin -> HDBSCAN\n"
        f"   (alasan sama dengan tahap C). Arah lain dan aturan alpha < {ALPHA_LEMAH} sama dengan tahap C butir 4.\n"
        f"5. Metrik otomatis dan konsistensi {len(SEEDS)} seed UMAP dilaporkan, tidak menentukan (alasan sama dengan\n"
        f"   tahap C butir 5). Silhouette/kohesi dihitung di ruang E5 asli; tidak dibandingkan dengan angka SPECTER2.\n"
        f"6. Hasil yang sudah keluar tidak diulang dengan pengaturan lain untuk mendapat hasil berbeda. Pilihan embedding\n"
        f"   (E5) tidak dibuka ulang di tahap ini.\n")
    f.write_text(teks, encoding="utf-8")
    print(f"Aturan ditulis: {f}")


# ─────────────────────────────────────────────
# UKURAN
# ─────────────────────────────────────────────
def ukur(model, lab, R, E, penilai) -> dict:
    """metrik() topic_modeling + ukuran topik terkecil, silhouette di ruang embedding asli E (cosine), dan kohesi
    (median kemiripan paper ke centroid topiknya sendiri, ruang E). Catatan: kolom bernama 'sil_specter2' karena
    riwayat; nilainya dihitung di ruang E yang diberikan (SPECTER2 di tahapC, embedding masing-masing di tahapE/E5)."""
    m = tm.metrik(model, lab, R, penilai)
    ada = lab != -1
    uk = pd.Series(lab[ada]).value_counts()
    m["ukuran_min"] = int(uk.min()) if len(uk) else 0
    m["sil_specter2"] = round(float(silhouette_score(E[ada], lab[ada], metric="cosine")), 4) if len(uk) >= 2 else np.nan
    ids, C = tm.centroid(E, lab)
    pos = {t: j for j, t in enumerate(ids)}
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    idx = np.where(ada)[0]
    s = np.einsum("ij,ij->i", En[idx], C[[pos[t] for t in lab[idx]]])
    m["kohesi_median"] = round(float(np.median(s)), 4)
    return m


def cek_tahap_b(lab):
    """Pastikan label HDBSCAN seed 42 sama dengan label yang dipilih di tahap B."""
    nn, dim = tm.UMAP_FINAL
    f = ge.DIR_OUT / "tuning" / "_label" / f"{ea._nama_b(nn, dim, tm.FINAL)}_s{tm.SEED}.npy"
    if not f.exists():
        print(f"[i] Label tahap B tidak ditemukan ({f.name}); pemeriksaan kesamaan dilewati.")
        return
    lama = np.load(f)
    if len(lama) != len(lab):
        print(f"[!] Jumlah paper beda dengan tahap B ({len(lama)} vs {len(lab)}) -> korpus berubah? Cek dulu.")
        return
    ami = adjusted_mutual_info_score(lama, lab)
    if ami >= 0.999:
        print(f"Label HDBSCAN sama dengan tahap B (AMI {ami:.3f}).")
    else:
        print(f"[!] Label HDBSCAN BERBEDA dengan tahap B (AMI {ami:.3f}). Cek versi pustaka / korpus sebelum lanjut.")


def cek_tahap_e(lab, paper_ids):
    """v1.5: pastikan label HDBSCAN-E5 seed 42 sama dengan label E5 yang dinilai di tahapE (sebelum tempel)."""
    f = tm.OUT_DIR / "tahapE" / "tahapE_label.csv"
    if not f.exists():
        print(f"[i] {f} tidak ditemukan; pemeriksaan kesamaan dengan tahapE dilewati.")
        return
    t = pd.read_csv(f, dtype={"paper_id": str})
    if "e5_awal" not in t.columns or len(t) != len(lab):
        print(f"[!] tahapE_label.csv tidak cocok (kolom/jumlah paper: {len(t)} vs {len(lab)}) -> korpus berubah? Cek dulu.")
        return
    if not (t["paper_id"].astype(str).values == pd.Series(paper_ids).astype(str).values).all():
        print("[!] Urutan paper_id beda dengan tahapE -> cek korpus sebelum lanjut.")
        return
    ami = adjusted_mutual_info_score(t["e5_awal"].values, lab)
    if ami >= 0.999:
        print(f"Label HDBSCAN-E5 sama dengan yang dinilai di tahapE (AMI {ami:.3f}).")
    else:
        print(f"[!] Label HDBSCAN-E5 BERBEDA dengan tahapE (AMI {ami:.3f}). Cek versi pustaka / korpus sebelum lanjut.")


def tempel_akhir(E, lab0, cetak=True):
    ids, C = tm.centroid(E, lab0)
    batas = tm.hitung_batas(E, lab0, ids, C, cetak=cetak)
    lab, via, _ = tm.tempel_outlier(E, lab0, ids, C, batas, cetak=cetak)
    return lab, via, batas


def uji_seed(E, ref: dict, k: int, ruang_seed=None, cfg=None) -> pd.DataFrame:
    """ref: metode -> label seed 42 (kondisi akhir). Untuk seed lain: UMAP seed itu -> HDBSCAN cfg -> tempel
    outlier (batas P10 dihitung ulang) | K-Means k sama, random_state = seed.
    v1.5: ruang_seed(sd) -> ruang UMAP seed sd; default ruang FINAL SPECTER2, cfg default tm.FINAL."""
    from sklearn.cluster import KMeans
    if ruang_seed is None:
        ruang_seed = lambda sd: tm.ruang_final(E, sd)  # noqa: E731
    if cfg is None:
        cfg = tm.FINAL
    lab = {m: {tm.SEED: v} for m, v in ref.items()}
    for sd in SEEDS[1:]:
        R = ruang_seed(sd)
        lab0 = np.asarray(tm.buat_klaster(cfg).fit_predict(R))
        lab["HDBSCAN"][sd], _, _ = tempel_akhir(E, lab0, cetak=False)
        lab["K-Means"][sd] = KMeans(n_clusters=k, n_init=10, random_state=sd).fit_predict(R)
        print(f"  seed {sd}: HDBSCAN {len(set(lab0) - {-1})} topik, K-Means {k} topik")
    rows = []
    for metode, per in lab.items():
        acuan = per[tm.SEED]
        top0 = ce.himpunan(acuan)
        for sd, l in per.items():
            ada = l != -1
            tv = ce.himpunan(l)
            rows.append({"metode": metode, "seed": sd, "n_topik": len(tv),
                         "tanpa_topik_pct": round(100 * (1 - ada.mean()), 1),
                         "topik_terbesar_pct": round(100 * pd.Series(l[ada]).value_counts().max() / len(l), 1),
                         "ami_vs_seed42": np.nan if sd == tm.SEED else round(adjusted_mutual_info_score(acuan, l), 4),
                         "pct_topik_muncul_ulang": np.nan if sd == tm.SEED else
                         round(100 * float(np.mean([ce.jaccard_terbaik(A, tv) >= JACCARD for A in top0.values()])), 1)})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# FILE BUTA
# ─────────────────────────────────────────────
PETUNJUK_C = """PETUNJUK PENILAIAN TAHAP C (baca dulu)

File sesi1/nilai_topik (.xlsx disarankan; .csv kalau tidak punya Excel) berisi SEMUA topik dari DUA hasil
pengelompokan, dicampur acak. Satu baris = satu topik. Kolom 'id' hanya nomor acak. Jangan berusaha menebak topik
berasal dari hasil yang mana. Dua baris yang mirip sekali itu wajar: nilai masing-masing apa adanya.

Rubrik, kolom, dan kasus khusus SAMA PERSIS dengan penilaian uji embedding:
  3 = satu fokus riset yang jelas dan bisa diberi nama singkat
  2 = sebagian besar nyambung, tetapi ada campuran
  1 = campur aduk / tidak bisa diberi nama
  -> beri bobot lebih pada judul_acak (gambaran isi topik yang SEBENARNYA).
  -> Topik nyambung tapi terasa 'lebih bagus dipisah': bisa diberi nama singkat TANPA "dan" -> 3; hanya bisa
     dengan "X dan Y" karena bidangnya berbeda -> 2. Topik luas tetapi satu bidang bukan campuran.
  -> Kata kunci aneh / terlalu spesifik: nilai tetap berdasarkan judul; turunkan hanya kalau kata itu menandai
     sekelompok judul yang fokusnya berbeda.

Peneliti: yang dinilai peneliti hanya file validasi/nilai_topik (dibuat  python tahap_c.py validasi).
  - Isi validasi SEBELUM membuka hasil penilai AI (folder penilai_*).
  - Jangan membuka folder _kunci_sendiri sebelum rekap.
  - Jangan mengubah, menghapus, atau mengurutkan ulang baris; jangan mengubah kolom selain nilai/catatan.
"""


def sidik_label(*labs) -> str:
    return hashlib.md5(b"".join(np.asarray(x, dtype=np.int64).tobytes() for x in labs)).hexdigest()[:16]


def ada_penilaian() -> bool:
    folds = ea.folder_ai(DIR_C) + [DIR_C / "validasi"]
    return any(ea._file_nilai(f) is not None and ea.ada_nilai(ea._file_nilai(f)) for f in folds if f.exists())


def arsipkan_buta():
    lama = [p for p in [DIR_KUNCI, DIR_C / "sesi1", DIR_C / "validasi", DIR_C / "aturan_tambahan_ai.txt",
                        DIR_C / "PETUNJUK_TAHAP_C.txt"] + ea.folder_ai(DIR_C) if p.exists()]
    tujuan = DIR_C / "_arsip" / datetime.now().strftime("%Y%m%d_%H%M%S")
    tujuan.mkdir(parents=True, exist_ok=True)
    for p in lama:
        shutil.move(str(p), str(tujuan / p.name))
    print(f"[i] File buta & penilaian lama dipindah ke {tujuan} (tidak dihapus).")


def buat_file_buta(ktx, bagian: dict, sidik: str):
    """bagian: metode -> (kode embedding, model BERTopic, label akhir)."""
    if DIR_KUNCI.exists():
        info = json.loads((DIR_KUNCI / "info.json").read_text(encoding="utf-8"))
        if info.get("sidik_label") == sidik and not TIMPA:
            print("File buta sudah ada dan labelnya sama -> tidak dibuat ulang.")
            return
        if not TIMPA:
            raise SystemExit("Label berubah sejak file buta dibuat (kode/korpus/pustaka berubah?). Penilaian lama tidak "
                             "cocok lagi. Kalau memang mau membuat ulang: TIMPA = True (yang lama diarsipkan).")
        arsipkan_buta()
    acak = int.from_bytes(os.urandom(4), "little")            # tidak bisa direka ulang oleh penilai
    rng = np.random.default_rng(acak)
    kode = ["A", "B"]
    rng.shuffle(kode)
    kunci = dict(zip(kode, bagian.keys()))
    pool = pd.concat([ea.intip(ktx, emb, model, lab).assign(kode=kd)
                      for kd, (emb, model, lab) in zip(kode, bagian.values())], ignore_index=True)
    pool["prodi_teratas"] = pool["prodi_teratas"].str.replace(r"\s*\(\d+\)", "", regex=True)   # angka = ukuran
    tampil, peta = ea._tabel_sesi(pool, "C", rng)
    DIR_KUNCI.mkdir(parents=True, exist_ok=True)
    (DIR_C / "sesi1").mkdir(parents=True, exist_ok=True)
    pool.drop(columns=["nilai", "catatan"], errors="ignore").to_csv(DIR_KUNCI / "gabungan.csv", index=False,
                                                                    encoding="utf-8-sig")
    peta.to_csv(DIR_KUNCI / "peta_sesi1.csv", index=False, encoding="utf-8-sig")
    (DIR_KUNCI / "kunci_metode.json").write_text(json.dumps(kunci, indent=2), encoding="utf-8")
    (DIR_KUNCI / "info.json").write_text(json.dumps({
        "dibuat_sesi1": datetime.now().isoformat(timespec="seconds"), "seed": acak, "sidik_label": sidik,
        "n_topik_per_kode": {k: int(v) for k, v in pool["kode"].value_counts().items()}}, indent=2), encoding="utf-8")
    ea.simpan_tabel(tampil, DIR_C / "sesi1" / "nilai_topik")
    (DIR_C / "PETUNJUK_TAHAP_C.txt").write_text(PETUNJUK_C, encoding="utf-8")
    print(f"File buta dibuat: {DIR_C / 'sesi1'} ({len(tampil)} topik dari 2 hasil, dicampur acak).")


# ─────────────────────────────────────────────
# MODE: JALANKAN
# ─────────────────────────────────────────────
def jalankan():
    DIR_C.mkdir(parents=True, exist_ok=True)
    sys.stdout = ce.Tee(DIR_C / f"log_jalankan_{datetime.now():%Y%m%d_%H%M}.txt")
    print(f"TAHAP C | {ge.versi_pustaka()}")
    tulis_aturan()
    ktx = ea.Konteks()
    E = ktx.E(ge.MODEL_MANUAL[0])
    nn, dim = tm.UMAP_FINAL
    R = tm.ruang_final(E)
    print(f"Ruang: SPECTER2 -> UMAP nn{nn} d{dim} (seed {tm.SEED}) | {len(ktx.docs)} paper pembentuk topik")

    # HDBSCAN: label awal -> tempel outlier -> label diperbarui
    model_h, lab_h0 = tm.jalankan_bertopic(ktx.docs, R, tm.FINAL)
    lab_h0 = np.asarray(lab_h0)
    cek_tahap_b(lab_h0)
    m_h0 = ukur(model_h, lab_h0, R, E, ktx.penilai)
    lab_h, via, batas = tempel_akhir(E, lab_h0)
    tm.perbarui_label(model_h, ktx.docs, lab_h)
    m_h = ukur(model_h, lab_h, R, E, ktx.penilai)
    k = int(m_h0["n_topik"])

    # K-Means, k sama, ruang sama
    model_k, lab_k = tm.jalankan_bertopic(ktx.docs, R, nama_k(k))
    lab_k = np.asarray(lab_k)
    m_k = ukur(model_k, lab_k, R, E, ktx.penilai)

    kol = ["n_topik", "outlier_pct", "topik_terbesar_pct", "ukuran_min", "ukuran_median", "c_v", "c_npmi",
           "diversity", "silhouette", "sil_specter2", "kohesi_median", "topik_label_dobel"]
    met = pd.DataFrame([{"versi": f"HDBSCAN sebelum tempel ({tm.nama_cfg(tm.FINAL)})", **{c: m_h0.get(c) for c in kol}},
                        {"versi": "HDBSCAN akhir (outlier ditempel)", **{c: m_h.get(c) for c in kol}},
                        {"versi": f"K-Means k={k}", **{c: m_k.get(c) for c in kol}}])
    met = met.rename(columns={"outlier_pct": "tanpa_topik_pct", "silhouette": "sil_umap"})
    met.to_csv(DIR_C / "tahapC_metrik.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"paper_id": ktx.df_l["paper_id"].values, "hdbscan_awal": lab_h0, "hdbscan_akhir": lab_h,
                  "hdbscan_via": via, "kmeans": lab_k}).to_csv(DIR_C / "tahapC_label.csv", index=False,
                                                                encoding="utf-8-sig")

    print(f"\nUJI {len(SEEDS)} SEED UMAP (label saja):")
    st = uji_seed(E, {"HDBSCAN": lab_h, "K-Means": lab_k}, k)
    st.to_csv(DIR_C / "tahapC_seed.csv", index=False, encoding="utf-8-sig")
    rs = st[st["seed"] != tm.SEED].groupby("metode").agg(
        ami_rata2=("ami_vs_seed42", "mean"), muncul_ulang_rata2_pct=("pct_topik_muncul_ulang", "mean"),
        n_topik_min=("n_topik", "min"), n_topik_maks=("n_topik", "max"),
        tanpa_topik_maks_pct=("tanpa_topik_pct", "max")).round(3).reset_index()

    buat_file_buta(ktx, {"HDBSCAN": (ge.MODEL_MANUAL[0], model_h, lab_h), "K-Means": (ge.MODEL_MANUAL[0], model_k, lab_k)},
                   sidik_label(lab_h, lab_k))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 100)
    print(f"METRIK OTOMATIS (seed {tm.SEED}; DILAPORKAN, bukan penentu - lihat aturan_tahapC.txt butir 5)")
    print("=" * 100)
    print(met.to_string(index=False))
    print(f"\nBatas tempel outlier (P{tm.PERSENTIL_AUTO}) = {batas:.3f}")
    print("\nKONSISTENSI ANTAR-SEED (rata-rata 4 seed lain terhadap seed 42):")
    print(rs.to_string(index=False))
    print("\nBERIKUTNYA (kunci metode tetap tertutup):\n"
          "  1. python nilai_ai.py folder=tahapC\n"
          "  2. Claude chat -> simpan di tahapC/penilai_claude/nilai_topik.csv\n"
          "  3. python tahap_c.py validasi  -> isi tahapC/validasi/nilai_topik SEBELUM membuka hasil AI\n"
          "  4. python tahap_c.py cek  -> python tahap_c.py rekap")


def jalankan_e5():
    """v1.5: tahap C di ruang E5 (KONFIG_E5), folder tahapC_e5. Folder tahapC/ (SPECTER2) tidak disentuh."""
    if DIR_C.name != "tahapC_e5" or DIR_C == tm.OUT_DIR / "tahapC":
        raise SystemExit(f"Pengaman: tahap C E5 hanya boleh menulis ke tahapC_e5 (sekarang: {DIR_C}).")
    DIR_C.mkdir(parents=True, exist_ok=True)
    sys.stdout = ce.Tee(DIR_C / f"log_jalankan_{datetime.now():%Y%m%d_%H%M}.txt")
    print(f"TAHAP C (RUANG E5) | {ge.versi_pustaka()}")
    tulis_aturan_e5()
    emb, nn5, d5, cfg = KONFIG_E5
    ktx = ea.Konteks()
    E = ktx.E(emb)
    R = ktx.R(emb, nn5, d5)
    print(f"Ruang: {emb} -> UMAP nn{nn5} d{d5} (seed {tm.SEED}) | {len(ktx.docs)} paper pembentuk topik")

    # HDBSCAN-E5: label awal -> tempel outlier (ruang E5 asli) -> label diperbarui
    model_h, lab_h0 = tm.jalankan_bertopic(ktx.docs, R, cfg)
    lab_h0 = np.asarray(lab_h0)
    cek_tahap_e(lab_h0, ktx.df_l["paper_id"].values)
    m_h0 = ukur(model_h, lab_h0, R, E, ktx.penilai)
    lab_h, via, batas = tempel_akhir(E, lab_h0)
    tm.perbarui_label(model_h, ktx.docs, lab_h)
    m_h = ukur(model_h, lab_h, R, E, ktx.penilai)
    k = int(m_h0["n_topik"])

    # K-Means, k sama, ruang E5 yang sama
    model_k, lab_k = tm.jalankan_bertopic(ktx.docs, R, nama_k(k))
    lab_k = np.asarray(lab_k)
    m_k = ukur(model_k, lab_k, R, E, ktx.penilai)

    kol = ["n_topik", "outlier_pct", "topik_terbesar_pct", "ukuran_min", "ukuran_median", "c_v", "c_npmi",
           "diversity", "silhouette", "sil_specter2", "kohesi_median", "topik_label_dobel"]
    met = pd.DataFrame([{"versi": f"HDBSCAN-E5 sebelum tempel ({tm.nama_cfg(cfg)})", **{c: m_h0.get(c) for c in kol}},
                        {"versi": f"HDBSCAN-E5 akhir (batas P{tm.PERSENTIL_AUTO} = {batas:.3f})",
                         **{c: m_h.get(c) for c in kol}},
                        {"versi": f"K-Means-E5 k={k}", **{c: m_k.get(c) for c in kol}}])
    met = met.rename(columns={"outlier_pct": "tanpa_topik_pct", "silhouette": "sil_umap", "sil_specter2": "sil_e5"})
    met.to_csv(DIR_C / "tahapC_metrik.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"paper_id": ktx.df_l["paper_id"].values, "hdbscan_awal": lab_h0, "hdbscan_akhir": lab_h,
                  "hdbscan_via": via, "kmeans": lab_k}).to_csv(DIR_C / "tahapC_label.csv", index=False,
                                                                encoding="utf-8-sig")

    print(f"\nUJI {len(SEEDS)} SEED UMAP (ruang E5, label saja):")
    st = uji_seed(E, {"HDBSCAN": lab_h, "K-Means": lab_k}, k,
                  ruang_seed=lambda sd: ktx.R(emb, nn5, d5, sd), cfg=cfg)
    st.to_csv(DIR_C / "tahapC_seed.csv", index=False, encoding="utf-8-sig")
    rs = st[st["seed"] != tm.SEED].groupby("metode").agg(
        ami_rata2=("ami_vs_seed42", "mean"), muncul_ulang_rata2_pct=("pct_topik_muncul_ulang", "mean"),
        n_topik_min=("n_topik", "min"), n_topik_maks=("n_topik", "max"),
        tanpa_topik_maks_pct=("tanpa_topik_pct", "max")).round(3).reset_index()

    buat_file_buta(ktx, {"HDBSCAN": (emb, model_h, lab_h), "K-Means": (emb, model_k, lab_k)},
                   sidik_label(lab_h, lab_k))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 100)
    print(f"METRIK OTOMATIS (ruang E5, seed {tm.SEED}; DILAPORKAN, bukan penentu - aturan_tahapC.txt butir 5)")
    print("=" * 100)
    print(met.to_string(index=False))
    print(f"\nBatas tempel outlier (P{tm.PERSENTIL_AUTO}) = {batas:.3f}")
    print("\nKONSISTENSI ANTAR-SEED (rata-rata 4 seed lain terhadap seed 42):")
    print(rs.to_string(index=False))
    print("\nBERIKUTNYA (kunci metode tetap tertutup):\n"
          "  1. python nilai_ai.py folder=tahapC_e5\n"
          "  2. Claude CHAT BARU -> simpan di tahapC_e5/penilai_claude/nilai_topik.csv\n"
          "  3. python tahap_c.py validasi ruang=e5  -> isi tahapC_e5/validasi/nilai_topik SEBELUM membuka hasil AI\n"
          "  4. python tahap_c.py cek ruang=e5  -> python tahap_c.py rekap ruang=e5")


def jalankan_embedding():
    """v1.4: SPECTER2 (FINAL) vs E5 (KONFIG_E5), masing-masing di ruangnya sendiri, kondisi akhir."""
    DIR_C.mkdir(parents=True, exist_ok=True)
    sys.stdout = ce.Tee(DIR_C / f"log_jalankan_{datetime.now():%Y%m%d_%H%M}.txt")
    print(f"BANDING EMBEDDING | {ge.versi_pustaka()}")
    tulis_aturan_embedding()
    ktx = ea.Konteks()
    nn, dim = tm.UMAP_FINAL
    konfig = {"SPECTER2": (ge.MODEL_MANUAL[0], nn, dim, tm.FINAL), "E5": KONFIG_E5}
    kol = ["n_topik", "outlier_pct", "topik_terbesar_pct", "ukuran_min", "ukuran_median", "c_v", "c_npmi",
           "diversity", "silhouette", "sil_specter2", "kohesi_median", "topik_label_dobel"]
    met, label, bagian, seed_rows = [], {}, {}, []
    for nama, (emb, n_, d_, cfg) in konfig.items():
        E = ktx.E(emb)
        R = ktx.R(emb, n_, d_)
        print(f"\n{nama}: {emb} -> UMAP nn{n_} d{d_} -> {tm.nama_cfg(cfg)}")
        model, lab0 = tm.jalankan_bertopic(ktx.docs, R, cfg)
        lab0 = np.asarray(lab0)
        if nama == "SPECTER2":
            cek_tahap_b(lab0)
        m0 = ukur(model, lab0, R, E, ktx.penilai)
        lab, via, batas = tempel_akhir(E, lab0)
        tm.perbarui_label(model, ktx.docs, lab)
        m = ukur(model, lab, R, E, ktx.penilai)
        met += [{"versi": f"{nama} sebelum tempel", **{c: m0.get(c) for c in kol}},
                {"versi": f"{nama} akhir (batas P{tm.PERSENTIL_AUTO} = {batas:.3f})", **{c: m.get(c) for c in kol}}]
        label[f"{nama.lower()}_awal"], label[f"{nama.lower()}_akhir"] = lab0, lab
        bagian[nama] = (emb, model, lab)
        top0 = ce.himpunan(lab)
        for sd in SEEDS[1:]:                                   # konsistensi antar-seed (kondisi akhir)
            l0 = np.asarray(tm.buat_klaster(cfg).fit_predict(ktx.R(emb, n_, d_, sd)))
            l, _, _ = tempel_akhir(E, l0, cetak=False)
            tv = ce.himpunan(l)
            seed_rows.append({"metode": nama, "seed": sd, "n_topik": len(tv),
                              "tanpa_topik_pct": round(100 * float((l == -1).mean()), 1),
                              "ami_vs_seed42": round(adjusted_mutual_info_score(lab, l), 4),
                              "pct_topik_muncul_ulang": round(100 * float(np.mean(
                                  [ce.jaccard_terbaik(A, tv) >= JACCARD for A in top0.values()])), 1)})
    met = pd.DataFrame(met).rename(columns={"outlier_pct": "tanpa_topik_pct", "silhouette": "sil_umap"})
    met.to_csv(DIR_C / "tahapC_metrik.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"paper_id": ktx.df_l["paper_id"].values, **label}).to_csv(DIR_C / "tahapE_label.csv", index=False,
                                                                           encoding="utf-8-sig")
    st = pd.DataFrame(seed_rows)
    st.to_csv(DIR_C / "tahapC_seed.csv", index=False, encoding="utf-8-sig")
    buat_file_buta(ktx, bagian, sidik_label(label["specter2_akhir"], label["e5_akhir"]))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 100 + f"\nMETRIK OTOMATIS (seed {tm.SEED}; dilaporkan, bukan penentu)\n" + "=" * 100)
    print(met.to_string(index=False))
    print("\nKONSISTENSI ANTAR-SEED (4 seed lain terhadap seed 42, kondisi akhir):")
    print(st.groupby("metode").agg(ami_rata2=("ami_vs_seed42", "mean"),
                                   muncul_ulang_rata2_pct=("pct_topik_muncul_ulang", "mean"),
                                   n_topik_min=("n_topik", "min"), n_topik_maks=("n_topik", "max")).round(3).to_string())
    print("\nBERIKUTNYA (kunci tetap tertutup):\n"
          "  1. python nilai_ai.py folder=tahapE\n"
          "  2. Claude chat -> simpan di tahapE/penilai_claude/nilai_topik.csv\n"
          "  3. python tahap_c.py validasi banding=embedding -> isi tahapE/validasi/nilai_topik SEBELUM membuka hasil AI\n"
          "  4. python tahap_c.py cek banding=embedding -> python tahap_c.py rekap banding=embedding")


# ─────────────────────────────────────────────
# MODE: VALIDASI, CEK, REKAP
# ─────────────────────────────────────────────
def validasi():
    if not DIR_KUNCI.exists():
        raise SystemExit("File buta belum dibuat -> python tahap_c.py jalankan dulu.")
    if (DIR_KUNCI / "peta_validasi.csv").exists():
        print(f"Sampel validasi sudah ada: {DIR_C / 'validasi'}. Isi lalu jalankan 'cek'.")
        return
    info = json.loads((DIR_KUNCI / "info.json").read_text(encoding="utf-8"))
    pool = pd.read_csv(DIR_KUNCI / "gabungan.csv", dtype=str, keep_default_na=False)
    rng = np.random.default_rng(info["seed"] + 2)
    ambil = [s.sample(n=min(N_VALIDASI_PER_METODE, len(s)), random_state=int(rng.integers(0, 2**31 - 1)))
             for _, s in pool.groupby("kode")]                     # berimbang per metode
    tampil, peta = ea._tabel_sesi(pd.concat(ambil, ignore_index=True), "V", rng)
    (DIR_C / "validasi").mkdir(parents=True, exist_ok=True)
    peta.to_csv(DIR_KUNCI / "peta_validasi.csv", index=False, encoding="utf-8-sig")
    info.update(dibuat_validasi=datetime.now().isoformat(timespec="seconds"), n_validasi=len(peta))
    (DIR_KUNCI / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    ea.simpan_tabel(tampil, DIR_C / "validasi" / "nilai_topik")
    print(f"Sampel validasi dibuat: {DIR_C / 'validasi'} ({len(tampil)} topik, id baru, urutan acak).\n"
          f"Isi dengan rubrik yang sama (PETUNJUK_TAHAP_C.txt) TANPA membuka hasil penilai AI. Lalu 'cek' dan 'rekap'.")


def sumber_penilai():
    """-> [(nama, folder, file peta, dipakai untuk skor?)]"""
    s = [("ai_" + f.name[len("penilai_"):], f, "peta_sesi1.csv", True) for f in ea.folder_ai(DIR_C)]
    return s + [("peneliti_validasi", folder_validasi(), "peta_validasi.csv", False)]


def folder_validasi():
    """validasi/ kalau sudah diisi; kalau belum dan sesi1/nilai_topik.csv berisi id V.. yang dinilai, pakai sesi1/."""
    v = DIR_C / "validasi"
    fv = ea._file_nilai(v) if v.exists() else None
    if fv is not None and ea.ada_nilai(fv):
        return v
    f1 = DIR_C / "sesi1" / "nilai_topik.csv"
    if f1.exists():
        try:
            t = ea.baca_tabel(f1)
            if len(t) and t["id"].astype(str).str.startswith("V").all() and ea.ada_nilai(f1):
                return DIR_C / "sesi1"
        except Exception:  # noqa: BLE001
            pass
    return v


def kumpulkan():
    masalah, status, data = [], [], {}
    for nama, fold, peta, untuk_skor in sumber_penilai():
        v, n_peta = ea._baca(DIR_C, fold, peta, masalah)
        if v is None:
            status.append({"penilai": nama, "file": f"{fold.name}/nilai_topik", "topik_dinilai": "(belum dibuat)"})
            continue
        status.append({"penilai": nama, "file": f"{fold.name}/nilai_topik", "topik_dinilai": f"{len(v)}/{n_peta}"})
        data[nama] = (v, n_peta, untuk_skor)
    return data, masalah, status


def cek():
    if not DIR_KUNCI.exists():
        raise SystemExit("File buta belum dibuat -> python tahap_c.py jalankan dulu.")
    _, masalah, status = kumpulkan()
    print(f"STATUS FILE PENILAI ({nama_folder()}, metode masih buta):")
    print(pd.DataFrame(status).to_string(index=False))
    if not ea.folder_ai(DIR_C):
        print(f"\n[!] Belum ada folder penilai_* (jalankan nilai_ai.py folder={nama_folder()} / simpan hasil Claude).")
    if masalah:
        print("\nMASALAH (perbaiki dulu sebelum rekap):")
        for m in masalah:
            print("  - " + m)
    else:
        print("\nTidak ada masalah format.")


def skor(v: pd.DataFrame) -> dict:
    w = v["jumlah"].astype(float)
    return {"n_topik": len(v), "nilai_rata2_terbobot": round(float((v["nilai"] * w).sum() / w.sum()), 3),
            "pct_topik_nilai3": round(100 * float((v["nilai"] == 3).mean()), 1),
            "pct_topik_nilai1": round(100 * float((v["nilai"] == 1).mean()), 1)}


def putuskan(h: dict, k: dict, alpha: float) -> tuple:
    """h = METODE_ACUAN, k = METODE_LAWAN; selisih = lawan - acuan."""
    d_r = round(k["nilai_rata2_terbobot"] - h["nilai_rata2_terbobot"], 3)
    d_p = round(k["pct_topik_nilai1"] - h["pct_topik_nilai1"], 1)
    if (d_r >= SERI_RATA2 and d_p >= SERI_PCT1) or (d_r <= -SERI_RATA2 and d_p <= -SERI_PCT1):
        hasil = "bertentangan (rata-rata & % nilai 1 berlawanan) -> bahas dengan pembimbing"
    elif d_r >= SERI_RATA2 or (abs(d_r) < SERI_RATA2 and d_p <= -SERI_PCT1):
        hasil = f"{METODE_LAWAN} lebih baik"
    elif d_r <= -SERI_RATA2 or (abs(d_r) < SERI_RATA2 and d_p >= SERI_PCT1):
        hasil = f"{METODE_ACUAN} lebih baik"
    else:
        hasil = f"seri -> {METODE_ACUAN} (aturan seri)"
    if pd.notna(alpha) and alpha < ALPHA_LEMAH and not hasil.startswith("seri"):
        hasil = f"seri -> {METODE_ACUAN} (kesepakatan lemah, alpha {alpha:.2f} < {ALPHA_LEMAH}; skor asli: {hasil})"
    return d_r, d_p, hasil


def rekap():
    from sklearn.metrics import cohen_kappa_score
    if not DIR_KUNCI.exists():
        raise SystemExit("File buta belum dibuat -> python tahap_c.py jalankan dulu.")
    data, masalah, status = kumpulkan()
    if masalah:
        for m in masalah:
            print("  - " + m)
        raise SystemExit("Ada masalah di file penilai (lihat di atas). Perbaiki dulu; kunci belum dibuka.")
    ai = [n for n, (_, _, u) in data.items() if u]
    def _belum(s):
        if s["topik_dinilai"] == "(belum dibuat)":
            return True
        n, total = s["topik_dinilai"].split("/")
        return n != total
    belum = [s for s in status if _belum(s)]
    if (not ai or belum) and not PAKSA:
        print(pd.DataFrame(status).to_string(index=False))
        raise SystemExit("Penilaian belum lengkap (lihat status di atas). Rekap membuka kunci; kalau dibuka sebelum "
                         "semua selesai, sisanya tidak lagi buta. (Paksa: python tahap_c.py rekap paksa)")
    sys.stdout = ce.Tee(DIR_C / f"log_rekap_{datetime.now():%Y%m%d_%H%M}.txt")
    kunci = json.loads((DIR_KUNCI / "kunci_metode.json").read_text(encoding="utf-8"))

    # skor per penilai per metode
    rows, per_topik = [], []
    for nama, (v, _, untuk_skor) in data.items():
        v = v.assign(metode=v["kode"].map(kunci))
        for r in v.itertuples():
            per_topik.append({"penilai": nama, "metode": r.metode, "topik": str(r.topik), "nilai": int(r.nilai)})
        for metode, s in v.groupby("metode"):
            rows.append({"penilai": nama, "metode": metode, "untuk_skor": untuk_skor, **skor(s)})
    h = pd.DataFrame(rows)
    h.to_csv(DIR_C / "rekap_penilaian.csv", index=False, encoding="utf-8-sig")

    # kesepakatan: alpha semua penilai (gabungan & per metode) + kappa berbobot per pasangan
    pt = pd.DataFrame(per_topik)
    pt["unit"] = pt["metode"] + "|" + pt["topik"]
    sep = []
    for lingkup, s in [("SEMUA", pt)] + list(pt.groupby("metode")):
        pv = s.pivot_table(index="unit", columns="penilai", values="nilai", aggfunc="first")
        if pv.shape[1] < 2:
            continue
        sep.append({"lingkup": lingkup, "penilai": " + ".join(pv.columns),
                    "n_topik": int(pv.notna().sum(axis=1).ge(2).sum()),
                    "alpha_ordinal": round(ea.alpha_ordinal(pv), 3), "kappa_berbobot": np.nan, "pct_sama_persis": np.nan})
        if lingkup != "SEMUA":
            continue
        pen = list(pv.columns)
        for i in range(len(pen)):
            for j in range(i + 1, len(pen)):
                x = pv[[pen[i], pen[j]]].dropna()
                if len(x) < 2:
                    continue
                try:
                    kap = cohen_kappa_score(x[pen[i]].astype(int), x[pen[j]].astype(int), labels=[1, 2, 3],
                                            weights="quadratic")
                except Exception:  # noqa: BLE001
                    kap = np.nan
                sep.append({"lingkup": "SEMUA", "penilai": f"{pen[i]} vs {pen[j]}", "n_topik": len(x),
                            "alpha_ordinal": np.nan, "kappa_berbobot": round(float(kap), 3) if pd.notna(kap) else np.nan,
                            "pct_sama_persis": round(100 * float((x[pen[i]] == x[pen[j]]).mean()), 1)})
    sep = pd.DataFrame(sep)
    if len(sep):
        sep.to_csv(DIR_C / "rekap_kesepakatan.csv", index=False, encoding="utf-8-sig")
    alpha = float(sep.loc[sep["lingkup"].eq("SEMUA") & sep["alpha_ordinal"].notna(), "alpha_ordinal"].iloc[0]) \
        if len(sep) and (sep["lingkup"].eq("SEMUA") & sep["alpha_ordinal"].notna()).any() else np.nan

    # skor gabungan (rata-rata penilai AI) + keputusan; juga per penilai AI sebagai pembanding arah
    g = h[h["untuk_skor"]].groupby("metode")[["nilai_rata2_terbobot", "pct_topik_nilai3", "pct_topik_nilai1"]] \
        .mean().round(3)
    kep = []
    a_, l_ = METODE_ACUAN, METODE_LAWAN
    k_r, k_p = f"selisih_rata2_{l_}_min_{a_}", f"selisih_pct_nilai1_{l_}_min_{a_}"
    if {a_, l_} <= set(g.index):
        d_r, d_p, hasil = putuskan(g.loc[a_], g.loc[l_], alpha)
        kep.append({"dasar": "gabungan penilai AI (PENENTU)", k_r: d_r, k_p: d_p, "alpha_semua": alpha,
                    "keputusan": hasil})
        for nama in ai:
            s = h[h["penilai"] == nama].set_index("metode")
            if {a_, l_} <= set(s.index):
                d_r, d_p, hasil = putuskan(s.loc[a_], s.loc[l_], np.nan)
                kep.append({"dasar": f"{nama} saja (pembanding)", k_r: d_r, k_p: d_p, "alpha_semua": np.nan,
                            "keputusan": hasil})
    kep = pd.DataFrame(kep)
    if len(kep):
        kep.to_csv(DIR_C / "rekap_keputusan.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"FOLDER: {nama_folder()} | KUNCI: {kunci}")
    if folder_validasi().name == "sesi1":
        print("Catatan: file validasi peneliti (id V..) dibaca dari sesi1/nilai_topik.csv.")
    print("\nPER PENILAI (validasi peneliti hanya untuk kesepakatan):")
    print(h.to_string(index=False))
    if len(sep):
        print("\nKESEPAKATAN (alpha ordinal / kappa berbobot: >= 0,667 baik; 0,4-0,667 sedang; < 0,4 lemah):")
        print(sep.to_string(index=False))
    print(f"\nSKOR PER {'EMBEDDING' if BANDING == 'embedding' else 'METODE'} (rata-rata penilai AI):")
    print(g.to_string())
    if len(kep):
        print(f"\nKEPUTUSAN (seri: |selisih rata-rata| < {SERI_RATA2} dan |selisih % nilai 1| < {SERI_PCT1:g}; "
              f"alpha < {ALPHA_LEMAH} -> seri; seri -> {METODE_ACUAN}):")
        print(kep.to_string(index=False))
    for f, judul in ((DIR_C / "tahapC_metrik.csv", "METRIK OTOMATIS (pelengkap)"),
                     (DIR_C / "tahapC_seed.csv", "KONSISTENSI ANTAR-SEED (pelengkap)")):
        if f.exists():
            t = pd.read_csv(f)
            if "seed" in t.columns:
                t = t[t["seed"] != tm.SEED].groupby("metode").agg(
                    ami_rata2=("ami_vs_seed42", "mean"), muncul_ulang_rata2_pct=("pct_topik_muncul_ulang", "mean"),
                    n_topik_min=("n_topik", "min"), n_topik_maks=("n_topik", "max")).round(3).reset_index()
            print(f"\n{judul}:")
            print(t.to_string(index=False))
    print(f"\nDisimpan di {DIR_C}: rekap_penilaian.csv, rekap_kesepakatan.csv, rekap_keputusan.csv")
    if BANDING == "embedding":
        print("Seri / SPECTER2 lebih baik: tidak ada yang diulang. E5 lebih baik: bahas dengan pembimbing; tahap C, model\n"
              "final, dan penamaan topik perlu diulang dengan E5.")
    elif RUANG == "e5":
        print("Model final = E5 + metode pemenang di atas (topic_modeling.py: ganti embedding, UMAP, dan FINAL ke\n"
              "konfigurasi E5 / K-Means-E5), lalu penamaan topik diulang. Folder tahapC/ (SPECTER2) tetap sebagai riwayat.")
    else:
        print("Kalau HDBSCAN tetap dipakai: topic_modeling.py MODE final (FINAL tidak berubah). Kalau K-Means menang:\n"
              "bahas dulu dengan pembimbing sebelum mengubah FINAL.")


# ─────────────────────────────────────────────
def baca_argumen():
    global MODE, PAKSA, BANDING, RUANG, DIR_C, DIR_KUNCI, METODE_ACUAN, METODE_LAWAN
    for x in sys.argv[1:]:
        if x == "paksa":
            PAKSA = True
        elif x in ("jalankan", "validasi", "cek", "rekap"):
            MODE = x
        elif x.startswith("banding="):
            BANDING = x[len("banding="):].strip()
            if BANDING not in ("algoritma", "embedding"):
                raise SystemExit("banding= harus algoritma atau embedding")
        elif x.startswith("ruang="):
            RUANG = x[len("ruang="):].strip().lower()
            if RUANG not in ("specter2", "e5"):
                raise SystemExit("ruang= harus specter2 atau e5")
        else:
            raise SystemExit(f"Argumen tidak dikenal: {x} (pakai: jalankan | validasi | cek | rekap "
                             f"[banding=embedding | ruang=e5] [paksa])")
    if BANDING == "embedding" and RUANG == "e5":
        raise SystemExit("ruang=e5 hanya untuk tahap C (HDBSCAN vs K-Means); jangan digabung dengan banding=embedding.")
    if BANDING == "embedding":
        DIR_C = tm.OUT_DIR / "tahapE"
        DIR_KUNCI = DIR_C / "_kunci_sendiri"
        METODE_ACUAN, METODE_LAWAN = "SPECTER2", "E5"
    elif RUANG == "e5":
        DIR_C = tm.OUT_DIR / "tahapC_e5"
        DIR_KUNCI = DIR_C / "_kunci_sendiri"


def main():
    baca_argumen()
    if BANDING == "embedding":
        jalan = jalankan_embedding
    elif RUANG == "e5":
        jalan = jalankan_e5
    else:
        jalan = jalankan
    {"jalankan": jalan, "validasi": validasi, "cek": cek, "rekap": rekap}[MODE]()


if __name__ == "__main__":
    np.random.seed(tm.SEED)
    main()