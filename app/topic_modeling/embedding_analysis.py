"""
app/topic_modeling/analisis_embedding.py   v3.10 (11 Nov 2026: MODE stabil; v3.9: MODE metrik; v3.8 10 Nov 2026: MODE mcs; v3.7 9 Nov 2026: tuning per embedding + MODE dosen; v3.6: tahap B di 20 ruang UMAP; v3.5: MODE dimensi; v3.4: grid tahap B = kombinasi penuh HDBSCAN + sensitivitas epsilon; v3.3: MODE tuning, penilai AI)
(sefolder dengan grid_embedding.py & compare_embedding.py; jalankan SETELAH grid_embedding.py)

TAHAP 2 uji embedding: membaca hasil grid, mengambil keputusan dengan aturan yang ditetapkan di depan, dan menyiapkan
penilaian manual buta. Satu alur, lima MODE:

MODE = "seleksi"    (UTAMA) memilih embedding secara setara:
    Tahap A    : semua model x 20 setting UMAP dengan SATU konfigurasi HDBSCAN yang sama (KONFIG_A; bawaan =
                 bawaan BERTopic, min_cluster_size 10), seed UMAP 42 -> C_v, NPMI, diversity, DBCV (ruang UMAP).
                 Konfigurasi disamakan supaya yang berbeda antar-model hanya embedding-nya.
    Uji seed   : model MANUAL, N_TERATAS_SEED setting teratas (DBCV, lolos SYARAT) x seed 42 + SEED_TAMBAHAN ->
                 stabilitas (AMI & % topik muncul ulang, Jaccard >= 0,5) dan NOISE metrik (simpangan baku antar-seed).
                 Setting UMAP terpilih = paling STABIL; selisih AMI < TOL_STABIL -> DBCV penentu kedua.
    Konsistensi: per setting UMAP, acuan (SPECTER2) vs tiap model: menang/seri/kalah; selisih <= noise = seri.
    Regresi    : metrik ~ model + log(jumlah topik) [+ % outlier] + setting UMAP (efek tetap). Dua spesifikasi:
                 (1) jumlah topik saja, (2) jumlah topik + % outlier (topik dari klaster ber-outlier banyak cenderung
                 lebih 'murni', C_v naik). Selang 95% = bootstrap atas setting UMAP (1000x), bukan rumus OLS biasa,
                 karena 6 model berbagi setting yang sama (pengamatan tidak independen).
    Kandidat   : setting terpilih tiap model manual + versi 'setara' model manual kedua (jumlah topik terdekat
                 dengan acuan, diambil dari grid; konfigurasinya bisa beda -> dicatat di kunci).
    Pengaman   : sidik embedding + konfigurasi dicatat di <folder>/sidik.json; kalau berubah, hasil tahap A & label
                 seed lama diarsipkan dan dihitung ulang.
    KONFIG_A lain (uji kekokohan) tanpa menyunting file:  python analisis_embedding.py seleksi mcs=20 ms=5
    -> folder seleksi_mcs20ms5.
MODE = "eksplorasi" (pelengkap) memilih dari SEMUA kombinasi sekaligus:
    K-Means : kandidat elbow (k* - 5, k*, k* + 5) di semua setting UMAP; skor komposit 0,5 x silhouette +
              0,5 x (1 - Davies-Bouldin), min-max di antara kandidat model itu, di RUANG EMBEDDING ASLI
              (satu-satunya ruang yang sama untuk semua setting UMAP dalam satu model).
    HDBSCAN : relative validity tertinggi di antara konfigurasi yang lolos SYARAT.
    Silhouette plot (k* - 5, k*, k* + 5) di setting UMAP terpilih -> plot/silhouette_<model>.png
MODE = "kurva_k"    (setelah eksplorasi) silhouette & DB untuk SETIAP k 5-60 di setting UMAP pilihan eksplorasi,
                    karena jendela k* +/- 5 bisa memotong k terbaik.
MODE = "kekokohan"  (setelah seleksi) menjalankan tahap A + uji seed untuk setiap konfigurasi di KONFIG_KEKOKOHAN
                    (ubah satu parameter setiap kali dari bawaan, plus FINAL lama), lalu membandingkan koefisien
                    regresi tiap model antar-konfigurasi -> kekokohan_regresi.csv. Tidak membuat file penilai.
MODE = "sendiri"    (kalau penilainya hanya peneliti) membuat file penilaian GABUNGAN dari file intip seleksi/buta:
                    semua topik semua kandidat dicampur acak dalam satu file, tanpa kode kandidat, tanpa jumlah
                    paper -> tidak bisa ditebak topik milik kandidat mana. Jalankan sekali -> sesi 1; setelah sesi 1
                    terisi dan >= JEDA_SESI_HARI hari -> jalankan lagi -> sesi 2 (urutan & id baru). Kesepakatan
                    antar-sesi menggantikan kesepakatan antar-penilai. Folder: seleksi/sendiri/.
                    Penilai AI: nilai_ai.py membaca sesi1/nilai_topik dan menulis sendiri/penilai_<model>/; dibaca
                    otomatis oleh cek/rekap sebagai penilai 'ai_<model>'.
MODE = "validasi"   sampel acak N_VALIDASI topik (id baru) untuk dinilai peneliti sbg pembanding penilai AI.
MODE = "tuning"     (tahap B, setelah embedding dipilih) MODEL_TERPILIH x ruang UMAP (setting yang diuji seed di
                    tahap A + ruang final lama) x kombinasi penuh HDBSCAN (mcs x min_samples x eom/leaf; v3.4) -> calon lolos SYARAT di >= 4 dari 5 seed ->
                    daftar pendek = paling stabil (AMI) per min_cluster_size -> file intip untuk dipilih peneliti.
                    Folder: tuning/.
MODE = "dimensi"    (v3.5, setelah tuning) konfigurasi terpilih tahap B (KONFIG_DIM) di UMAP nn15 dengan dimensi DIM_UJI
                    (32, 50, 64, 100), masing-masing 5 seed -> apakah dimensi di atas batas grid (50) lebih baik?
                    Aturan ditulis ke tuning/dimensi/aturan_dimensi.txt SEBELUM hasil. Plus cek approx_min_span_tree
                    (perhitungan pendekatan HDBSCAN) di dimensi 50. Folder: tuning/dimensi/.
MODE = "tuning" model=e5q   (v3.7) grid tahap B yang SAMA untuk E5 (folder tuning_e5q/). Tanpa model= -> SPECTER2 (tuning/).
MODE = "dosen"      (v3.7, saran pembimbing 9 Nov) untuk SPECTER2 dan E5: calon tahap B (lolos SYARAT di >= 4 seed)
                    diperingkat dgn DBCV yang dihitung di ruang EMBEDDING ASLI (cosine, 768 d; sama utk semua ruang
                    UMAP sehingga sebanding), N_KANDIDAT_DOSEN teratas per embedding -> file intip untuk dibandingkan
                    isinya. Aturan ditulis ke seleksi_dosen/aturan_dosen.txt SEBELUM DBCV asli dihitung.
MODE = "mcs"        (v3.8) uji sensitivitas min_cluster_size: konfigurasi terbaik tiap embedding (KONFIG_MCS) dijalankan
                    ulang dengan MCS_UJI, parameter lain TETAP, 5 seed. Hasil + file intip di uji_mcs/.
MODE = "metrik"     (v3.9, hipotesis pembimbing 11 Nov) metric HDBSCAN euclidean vs cosine pada konfigurasi
                    terbaik tiap embedding (KONFIG_MCS), ruang UMAP & parameter lain TETAP, 5 seed. Cosine memakai
                    algorithm='generic' (hdbscan tidak mendukung cosine dengan pohon KD/Ball). -> uji_metrik/
MODE = "stabil"     (v3.10, saran pembimbing: hasil dilihat, metrik hanya membantu) stabilitas PER TOPIK untuk
                    KONFIG_MCS x METRIK_UJI: tiap topik seed 42 dicari pasangannya di 4 seed lain (Jaccard) +
                    padanannya di versi euclidean. -> uji_metrik/stabil_topik_<model>.csv
MODE = "cek"        validasi file kembalian penilai (kolom, jumlah baris, nilai 1/2/3) TANPA membuka kunci.
MODE = "rekap"      skor per kandidat, kesepakatan antar-penilai (Krippendorff's alpha ordinal + kappa berbobot),
                    keputusan sesuai aturan.
MODE juga bisa diberikan lewat baris perintah:  python analisis_embedding.py rekap

SYARAT (batas kewajaran, keputusan peneliti, berlaku sama untuk semua model): outlier <= 30%, topik terbesar <= 20%,
jumlah topik 10-80.

Penilaian manual BUTA:
  - Satu file per kandidat, kode huruf acak (intip_A, intip_B, ...), .xlsx + .csv; kunci di <folder>/_kunci/.
  - Isi per topik: jumlah paper, 10 kata kunci, 3 prodi teratas, 3 judul khas (terdekat pusat topik, cosine di ruang
    asli) dan 5 judul acak anggota (judul khas saja membuat topik tampak lebih rapi dari aslinya).
  - Rubrik per topik: 3 = satu fokus jelas & bisa diberi nama; 2 = sebagian besar nyambung, ada campuran;
    1 = campur aduk. Plus penilaian_menyeluruh (1-5) dan urutan menilai berimbang per penilai.
  - Lebih dari satu penilai: salin folder buta -> buta_<inisial>. Rekap membaca semua folder buta*.
  - Aturan keputusan ditulis ke <folder>/aturan_keputusan.txt SAAT kandidat dibuat (sebelum penilaian).

Output: data/topik/grid_embedding/<folder>/   (folder = seleksi | seleksi_mcs<..>ms<..> | eksplorasi | kurva_k)
  buta/ (untuk penilai), kandidat_buta.csv (JANGAN diberikan ke penilai), _kunci/, aturan_keputusan.txt
  (seleksi) tahapA_semua.csv, tahapA_seed.csv, tahapA_stabilitas.csv, tahapA_noise.csv, tahapA_konsistensi.csv,
            tahapA_regresi.csv, _label/, sidik.json
  _arsip/<waktu>/  hasil lama (dipindah, tidak dihapus)
Rekap: data/topik/grid_embedding/rekap_penilaian.csv, rekap_gabungan.csv, kesepakatan_penilai.csv, keputusan_manual.csv
Folder dari versi lama (nama lama) dipindah otomatis ke nama baru saat skrip dijalankan.
Jalankan dari folder app\\topic_modeling\\:  python analisis_embedding.py [MODE] [mcs=.. ms=..]
"""

import json
import random
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score

import compare_embedding as ce
import grid_embedding as ge
import topic_modeling as tm_mod

# ─────────────────────────────────────────────
# PENGATURAN
# ─────────────────────────────────────────────
MODE = "seleksi"                    # "seleksi" -> (nilai manual) -> "cek" -> "rekap"; "eksplorasi", "kurva_k" = pelengkap
SYARAT = dict(outlier_maks=30.0, topik_terbesar_maks=20.0, topik_min=10, topik_maks=80)
KONFIG_A = dict(metode="hdbscan", min_cluster_size=10, min_samples=None)   # HDBSCAN bawaan BERTopic
# Uji kekokohan dgn konfigurasi lain: python analisis_embedding.py seleksi mcs=20 ms=5   (folder seleksi_mcs20ms5)
KONFIG_A_BAWAAN = dict(KONFIG_A)
MODEL_ACUAN = "specter2"            # model acuan konsistensi/regresi; juga pemenang kalau penilaian manual SERI
N_CONTOH_JUDUL = 3                  # judul khas (terdekat pusat topik)
N_JUDUL_ACAK = 5                    # judul acak anggota topik (3 terlalu sedikit utk topik ratusan paper)
SEED_BUTA = {"eksplorasi": 101, "seleksi": 202}   # folder lain: 303 (nilai sama dgn versi lama)

# uji seed UMAP (seleksi)
SEED_TAMBAHAN = [7, 2024, 123, 777]  # + seed utama 42 = 5 seed
N_TERATAS_SEED = 5                   # setting teratas (DBCV, lolos SYARAT) per model manual yang diuji seed
PILIH_SETTING = "stabil"             # "stabil" (AMI antar-seed, DBCV penentu kedua) atau "dbcv" (cara lama)
TOL_STABIL = 0.01                    # selisih AMI rata-rata < ini dianggap sama stabil -> DBCV yang menentukan
JACCARD_STABIL = ce.JACCARD_STABIL   # 0,5: topik dianggap muncul ulang

# aturan keputusan penilaian manual (DITETAPKAN SEBELUM PENILAIAN; jangan diubah setelah melihat hasil)
SERI_RATA2 = 0.20                    # |selisih nilai rata-rata terbobot| (skala 1-3) di bawah ini = seri
SERI_PCT1 = 5.0                      # |selisih % topik bernilai 1| (poin persen) di bawah ini = seri
TIMPA_PENILAIAN = False              # True = boleh membuat ulang kandidat walaupun sudah ada penilaian (diarsipkan)
# Aturan 4 "tidak kalah secara otomatis" (tambahan 27 Okt 2026, sebelum penilaian manual): model KALAH bila koefisien
# C_v ATAU NPMI-nya < -(2 x noise) di SEMUA konfigurasi uji kekokohan (spesifikasi utama: jumlah topik).
# Selisih kecil yang konsisten dilaporkan sebagai temuan, bukan penentu.
SPES_KALAH = "jumlah topik"

# Penilai tunggal (MODE "sendiri"): semua topik semua kandidat digabung dalam SATU file acak tanpa kode kandidat,
# dinilai dua sesi (sesi 2 = urutan & id baru, paling cepat JEDA_SESI_HARI hari setelah sesi 1 dibuat).
FOLDER_SENDIRI = "sendiri"           # di dalam folder seleksi
JEDA_SESI_HARI = 3
N_VALIDASI = 30                      # MODE "validasi": sampel topik yang dinilai peneliti sbg pembanding penilai AI
N_ULANG = None                       # None = sesi 2 menilai ulang SEMUA topik (skor = rata-rata 2 sesi);
#                                      angka n = sampel acak n topik (sesi 2 hanya untuk kesepakatan, skor = sesi 1)

N_BOOTSTRAP = 1000                   # ulangan bootstrap atas setting UMAP untuk selang regresi
# Uji kekokohan (MODE "kekokohan"): ubah SATU parameter setiap kali dari bawaan, plus konfigurasi yang dulu dipakai.
# Ditetapkan sebelum melihat hasil; tidak ada yang disetel untuk model tertentu (kecuali FINAL lama, dicatat begitu).
KONFIG_KEKOKOHAN = [
    dict(min_cluster_size=20, min_samples=None),     # ubah mcs saja (granularitas)
    dict(min_cluster_size=10, min_samples=5),        # ubah ms saja (syarat kepadatan)
    dict(min_cluster_size=20, min_samples=5),        # FINAL lama (dipilih 4 Okt dari hasil SPECTER2)
]
BATAS_KOKOH_X_NOISE = 2.0            # koefisien model dianggap 'kecil' bila |koef| <= 2 x noise seed metrik itu

# Tahap B (MODE "tuning"): menyetel konfigurasi HDBSCAN untuk embedding terpilih. Ditetapkan 27 Okt 2026 sebelum hasil.
MODEL_TERPILIH = "specter2"          # hasil uji embedding (penilaian manual seri -> SPECTER2)
UMAP_FINAL_LAMA = (15, 5)            # ruang UMAP konfigurasi final lama (topic_modeling.py, dipilih 2-4 Okt)
ACUAN_B = [(15, 5, dict(metode="hdbscan", min_cluster_size=20, min_samples=5)),      # final lama
           (10, 50, dict(metode="hdbscan", min_cluster_size=10, min_samples=None))]  # kandidat seleksi (B)
MIN_SEED_LOLOS = 4                   # calon harus lolos SYARAT di >= sekian dari 5 seed (seed 42 wajib)
TOL_AMI_B = 0.02                     # selisih AMI rata-rata < ini dianggap sama stabil (aturan butir 4c)
# v3.6 (8 Nov 2026): tahap B diperluas dari 6 ke SEMUA 20 ruang UMAP grid tahap A (ge.UMAP_NN x ge.UMAP_DIM).
# Hasil 6 ruang lama dipakai ulang (tidak dihitung ulang). False = perilaku lama (6 ruang).
UMAP_B_PENUH = True
PILIHAN_B = (15, 50, dict(metode="hdbscan", min_cluster_size=10, min_samples=5))   # keputusan_tahapB.txt (3 Nov)
# Daftar pendek = calon PALING STABIL untuk SETIAP min_cluster_size (eom & leaf digabung), bukan N teratas AMI:
# AMI cenderung lebih tinggi untuk solusi kasar, jadi "N teratas" akan berisi solusi kasar semua.
# MODE "mcs" (v3.8): (model, nn, dim, konfigurasi HDBSCAN dasar) -> min_cluster_size diganti MCS_UJI
KONFIG_MCS = [("specter2", 15, 50, dict(metode="hdbscan", min_cluster_size=10, min_samples=5)),
              ("e5q", 15, 32, dict(metode="hdbscan", min_cluster_size=15, min_samples=5))]
MCS_UJI = (6, 8, 10, 12, 15, 20)
# MODE "metrik" (v3.9): metric HDBSCAN yang diuji pada konfigurasi KONFIG_MCS (euclidean = dasar)
METRIK_UJI = ("euclidean", "cosine")
# MODE "dosen" (v3.7)
MODEL_DOSEN = ("specter2", "e5q")
N_KANDIDAT_DOSEN = 2                 # kandidat teratas per embedding (DBCV ruang asli)
AMI_DUPLIKAT = 0.95                  # kandidat yang labelnya hampir sama (AMI >= ini) dgn kandidat terpilih dilewati
BATAS_CAMPURAN_PCT = 5.0             # topik >= sekian % korpus diperiksa khusus di file intip (campuran besar?)
# Grid tahap B = kombinasi PENUH tiga parameter HDBSCAN yang menentukan hasil (diperluas 2 Nov 2026; sebelumnya
# 13 konfigurasi topic_modeling.HDBSCAN_GRID yang tidak memuat leaf + min_samples kecil):
#   min_cluster_size x min_samples x cluster_selection_method. min_samples = mcs sama dengan bawaan (None) -> dilewati.
# Parameter lain tetap (alasan di aturan_tahapB_tambahan.txt): metric euclidean (ruang UMAP), alpha 1,
# allow_single_cluster False, max_cluster_size 0; algorithm/leaf_size/approx_min_span_tree hanya kecepatan.
MCS_B = (10, 15, 20, 30, 40)
MS_B = (None, 1, 5, 10)
SELEKSI_B = ("eom", "leaf")
# cluster_selection_epsilon: sensitivitas terpisah pada daftar pendek (bukan bagian grid; satuannya jarak di ruang UMAP)
EPSILON_UJI = (0.0, 0.1, 0.25, 0.5)
# MODE "dimensi" (v3.5): grid tahap B berhenti di 50 dimensi dan konfigurasi terpilih jatuh TEPAT di batas itu ->
# cek apakah dimensi lebih tinggi lebih baik. Konfigurasi = keputusan tahap B (keputusan_tahapB.txt).
KONFIG_DIM = dict(metode="hdbscan", min_cluster_size=10, min_samples=5)
NN_DIM = 15
DIM_UJI = (32, 50, 64, 100)
DIM_ACUAN = 50

DIR_GRID = ge.DIR_OUT
METRIK_TEKS = ("c_v", "c_npmi", "diversity")      # sebanding antar-model (teks & tokenisasi sama)
NAMA_LAMA = {"dosbing1": "eksplorasi", "dosbing2": "seleksi"}   # folder versi lama -> nama baru


# ─────────────────────────────────────────────
# BANTUAN
# ─────────────────────────────────────────────
def lolos(g: pd.DataFrame) -> pd.Series:
    return ((g["outlier_pct"] <= SYARAT["outlier_maks"]) & (g["topik_terbesar_pct"] <= SYARAT["topik_terbesar_maks"])
            & (g["n_topik"] >= SYARAT["topik_min"]) & (g["n_topik"] <= SYARAT["topik_maks"]))


def minmax(s: pd.Series) -> pd.Series:
    r = s.max() - s.min()
    return (s - s.min()) / r if r > 0 else pd.Series(0.5, index=s.index)


def cfg_dari(r) -> dict:
    if r["metode"] == "kmeans":
        return dict(metode="kmeans", k=int(r["k"]))
    ms = r["min_samples"]
    ms = None if (ms is None or (isinstance(ms, float) and np.isnan(ms)) or str(ms) in ("", "None", "nan")) else int(ms)
    cfg = dict(metode="hdbscan", min_cluster_size=int(r["min_cluster_size"]), min_samples=ms)
    if str(r.get("seleksi", "eom")) == "leaf":
        cfg["seleksi"] = "leaf"
    return cfg


def dbcv(R, lab):
    # DBCV tidak dihitung di ruang > 50 d (rumus jarak inti memangkatkan dgn jumlah dimensi -> overflow)
    if len(set(lab) - {-1}) < 2 or R.shape[1] > 50:
        return np.nan
    from hdbscan.validity import validity_index
    try:
        return round(float(validity_index(R.astype(np.float64), lab, metric="euclidean")), 4)
    except Exception:
        return np.nan


class Konteks:
    """Data, embedding, dan UMAP di-cache selama satu run."""

    def __init__(self):
        self.df, self.E_spec, self.layak, self.docs, self.df_l = ge.siapkan()
        self.judul = self.df_l["title_en"].where(self.df_l["title_en"] != "", self.df_l.get("judul", ""))
        self.penilai = tm_mod.Penilai(self.docs)
        self._E = {}

    def E(self, kode):
        if kode not in self._E:
            self._E[kode] = ge.embedding(kode, self.E_spec, self.layak, self.df_l)
        return self._E[kode]

    def R(self, kode, nn, dim, seed=None):
        return ge.umap_ruang(self.E(kode), kode, int(nn), int(dim), seed)


def jalankan(ktx: Konteks, kode, nn, dim, cfg, seed=None):
    R = ktx.R(kode, nn, dim, seed)
    tm, topics = tm_mod.jalankan_bertopic(ktx.docs, R, cfg)
    m = tm_mod.metrik(tm, topics, R, ktx.penilai)
    m["dbcv"] = dbcv(R, topics)
    return tm, topics, m


def baris_metrik(m) -> dict:
    return {x: m.get(x) for x in ("n_topik", "outlier_pct", "topik_terbesar_pct", "c_v", "c_npmi", "diversity",
                                  "dbcv")}


# ─────────────────────────────────────────────
# FILE PENILAIAN BUTA
# ─────────────────────────────────────────────
PETUNJUK = """PETUNJUK PENILAI (baca dulu sebelum membuka file intip)

Tujuan: menilai apakah topik-topik riset hasil pengelompokan otomatis masuk akal. Setiap file intip_<huruf>
berisi satu hasil pengelompokan (satu baris = satu topik). Huruf hanya kode acak, tidak berarti apa-apa.
Kamu tidak perlu tahu cara pembuatannya.

File: setiap hasil tersedia dalam DUA format, isi SALAH SATU saja:
  intip_<huruf>.xlsx  (DISARANKAN, aman dibuka di Excel)
  intip_<huruf>.csv   (kalau tidak punya Excel; jangan buka-simpan CSV di Excel, isinya bisa rusak)

Urutan menilai: lihat urutan_penilaian.txt. Penilai pertama memakai urutan nomor 1, penilai kedua nomor 2, dst.
Urutan dibedakan supaya kelelahan atau bergesernya standar tidak selalu merugikan file yang sama.

Kolom yang dibaca:
  jumlah        : banyak paper di topik itu
  kata_kunci    : 10 kata paling khas topik
  prodi_teratas : 3 program studi penulis terbanyak
  judul_khas    : 3 judul yang paling dekat dengan pusat topik (contoh TERBAIK, cenderung rapi)
  judul_acak    : beberapa judul anggota yang diambil acak (gambaran isi topik yang SEBENARNYA)
  -> beri bobot lebih pada judul_acak: kalau judul acak tidak nyambung dengan kata kunci, topiknya campuran.
  -> judul acak hanya sampel kecil; kalau ragu antara dua nilai, pilih yang paling sesuai dengan SEMUA kolom.

Isi kolom 'nilai' tiap baris dengan 1, 2, atau 3:
  3 = satu fokus riset yang jelas dan bisa diberi nama singkat
  2 = sebagian besar nyambung, tetapi ada campuran
  1 = campur aduk / tidak bisa diberi nama
Kolom 'catatan' boleh diisi (mis. usulan nama topik, atau apa yang tercampur).

Kasus khusus (berlaku sama untuk semua penilai):
  - Topik nyambung tetapi terasa 'lebih bagus dipisah': coba beri nama singkat TANPA kata "dan".
    Bisa (mis. "Pemasaran digital" yang mencakup media sosial & e-commerce) -> 3.
    Hanya bisa dengan "X dan Y" karena X dan Y bidang yang berbeda (mis. "Pariwisata dan keamanan pangan") -> 2.
    Topik yang LUAS tetapi satu bidang bukan campuran: jangan turunkan nilai hanya karena luas.
  - Kata kunci aneh / terlalu spesifik (nama merek, nama tempat, istilah sangat sempit): nilai tetap berdasarkan
    judul. Kalau judul-judulnya satu fokus, nilai tidak turun; tulis di catatan (mis. "kata kunci: mcdonald terlalu
    spesifik"). Turunkan hanya kalau kata itu menandai sekelompok judul yang fokusnya berbeda dari sisanya.
    Cek arti kata dari judul (mis. "pet" bisa hewan peliharaan atau plastik PET).

Setelah SEMUA file intip selesai, isi penilaian_menyeluruh (.xlsx atau .csv):
  nilai_menyeluruh            : 1-5, seberapa baik kumpulan topik ini menggambarkan peta riset kampus
                                (5 = sangat baik; 1 = sangat buruk)
  topik_hilang_atau_tergabung : bidang yang kamu harapkan muncul tetapi hilang / tergabung dengan bidang lain
  catatan                     : bebas

Aturan:
  - Nilai tiap file sendiri-sendiri; jangan mengubah nilai file lain setelah membandingkan.
  - Jangan mengubah, menghapus, atau mengurutkan ulang baris; jangan mengubah kolom selain nilai/catatan.
  - Kalau penilai lebih dari satu: masing-masing menyalin folder ini menjadi buta_<inisial> (mis. buta_AB),
    lalu mengisi salinannya sendiri tanpa melihat isian penilai lain.
"""

LEBAR_KOLOM = {"topik": 7, "jumlah": 8, "kata_kunci": 38, "prodi_teratas": 30, "judul_khas": 60, "judul_acak": 70,
               "nilai": 7, "catatan": 30, "kode": 7, "nilai_menyeluruh": 16, "topik_hilang_atau_tergabung": 45}


def simpan_tabel(df: pd.DataFrame, path_tanpa_ekstensi):
    """Simpan CSV (UTF-8) + XLSX (kalau openpyxl ada). XLSX diberi lebar kolom & wrap supaya enak dibaca."""
    df.to_csv(f"{path_tanpa_ekstensi}.csv", index=False, encoding="utf-8-sig")
    try:
        import openpyxl  # noqa: F401
        from openpyxl.styles import Alignment
    except ImportError:
        return False
    f = f"{path_tanpa_ekstensi}.xlsx"
    with pd.ExcelWriter(f, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="nilai")
        ws = w.sheets["nilai"]
        for j, kol in enumerate(df.columns, start=1):
            huruf = ws.cell(row=1, column=j).column_letter
            ws.column_dimensions[huruf].width = LEBAR_KOLOM.get(kol, 15)
            for i in range(2, len(df) + 2):
                ws.cell(row=i, column=j).alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
    return True


def intip(ktx: Konteks, kode, tm, topics) -> pd.DataFrame:
    E = ktx.E(kode)
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    rows = []
    for t in sorted(set(topics) - {-1}):
        ang = np.where(topics == t)[0]
        c = En[ang].mean(0)
        c /= np.linalg.norm(c)
        dekat = ang[np.argsort(-(En[ang] @ c))[:N_CONTOH_JUDUL]]
        sisa = np.setdiff1d(ang, dekat)
        rng = np.random.default_rng(1000 + int(t))
        acak = rng.choice(sisa, size=min(N_JUDUL_ACAK, len(sisa)), replace=False) if len(sisa) else np.array([], int)
        p = ktx.df_l.loc[ang, "prodi"].str.replace("|", ";", regex=False).str.split(";").explode().str.strip() \
            if "prodi" in ktx.df_l.columns else pd.Series(dtype=str)
        rows.append({"topik": int(t), "jumlah": len(ang),
                     "kata_kunci": ", ".join(w for w, _ in (tm.get_topic(int(t)) or [])[:tm_mod.TOP_N_WORDS]),
                     "prodi_teratas": ", ".join(f"{a} ({b})" for a, b in p[p != ""].value_counts().head(3).items()),
                     "judul_khas": " | ".join(ktx.judul.iloc[dekat].astype(str)),
                     "judul_acak": " | ".join(ktx.judul.iloc[acak].astype(str)),
                     "nilai": "", "catatan": ""})
    return pd.DataFrame(rows).sample(frac=1, random_state=0)      # urutan acak juga, supaya tidak bisa ditebak


def urutan_berimbang(kode: list) -> list:
    """Rotasi + rotasi terbalik (3 file -> semua 6 urutan): tiap file sama sering muncul di awal/tengah/akhir."""
    n = len(kode)
    maju = [kode[i:] + kode[:i] for i in range(n)]
    mundur = [list(reversed(u)) for u in maju]
    hasil = []
    for a, b in zip(maju, mundur):
        for u in (a, b):
            if u not in hasil:
                hasil.append(u)
    return hasil


def folder_penilai(d):
    return sorted(p for p in d.iterdir() if p.is_dir() and p.name.startswith("buta")) if d.exists() else []


def baca_tabel(f) -> pd.DataFrame:
    """Baca file kembalian penilai: XLSX, atau CSV dgn pemisah ',' / ';' dan encoding UTF-8 / ANSI (cp1252)
    (Excel berbahasa Indonesia sering menyimpan CSV dgn ';' dan encoding ANSI)."""
    f = Path(f)
    if f.suffix.lower() == ".xlsx":
        t = pd.read_excel(f, dtype=str).fillna("")
    else:
        t = None
        for enc in ("utf-8-sig", "cp1252"):
            for sep in (",", ";"):
                try:
                    x = pd.read_csv(f, dtype=str, keep_default_na=False, sep=sep, encoding=enc)
                except (UnicodeDecodeError, pd.errors.ParserError):
                    continue
                x.columns = [str(c).strip() for c in x.columns]
                if {"nilai", "nilai_menyeluruh"} & set(x.columns):
                    t = x
                    break
            if t is not None:
                break
        if t is None:
            raise SystemExit(f"{f}: tidak bisa dibaca (pemisah/encoding tidak dikenali). Simpan ulang sebagai "
                             f"CSV UTF-8 atau isi versi .xlsx-nya.")
    t.columns = [str(c).strip() for c in t.columns]
    for c in t.columns:
        t[c] = t[c].astype(str).str.strip().replace({"nan": ""})
    return t


def angka(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", "."), errors="coerce")


def ada_nilai(f) -> bool:
    try:
        t = baca_tabel(f)
    except (SystemExit, Exception):          # file rusak / openpyxl tidak ada -> dianggap belum diisi
        return False
    kol = "nilai" if "nilai" in t.columns else "nilai_menyeluruh" if "nilai_menyeluruh" in t.columns else None
    return bool(kol) and t[kol].ne("").any()


def file_intip(fold) -> dict:
    """kode -> file yang dipakai (xlsx diutamakan kalau terisi; kalau keduanya terisi & beda, beri peringatan)."""
    kode = sorted({p.stem[len("intip_"):] for p in fold.glob("intip_*") if p.suffix.lower() in (".csv", ".xlsx")})
    hasil = {}
    for k in kode:
        x, c = fold / f"intip_{k}.xlsx", fold / f"intip_{k}.csv"
        isi = [f for f in (x, c) if f.exists() and ada_nilai(f)]
        if len(isi) == 2:
            print(f"[!] {fold.name}/intip_{k}: .xlsx DAN .csv sama-sama diisi -> dipakai .xlsx")
        hasil[k] = isi[0] if isi else (x if x.exists() else c)
    return hasil


def sudah_dinilai(d) -> bool:
    return any(ada_nilai(f) for fold in folder_penilai(d) for f in file_intip(fold).values())


def arsipkan(d):
    """Kandidat lama dipindah ke _arsip/<waktu>/ (tidak dihapus), supaya file intip lama tidak tercampur."""
    lama = folder_penilai(d) + [p for p in (d / "_kunci", d / "kandidat_buta.csv", d / "aturan_keputusan.txt")
                                if p.exists()]
    if not lama:
        return
    if sudah_dinilai(d) and not TIMPA_PENILAIAN:
        raise SystemExit(f"Sudah ada penilaian di {d}. Jalankan MODE 'rekap', atau set TIMPA_PENILAIAN = True "
                         f"kalau memang mau membuat kandidat baru (penilaian lama diarsipkan, tidak dihapus).")
    tujuan = d / "_arsip" / datetime.now().strftime("%Y%m%d_%H%M%S")
    tujuan.mkdir(parents=True, exist_ok=True)
    for p in lama:
        shutil.move(str(p), str(tujuan / p.name))
    print(f"[i] Kandidat lama dipindah ke {tujuan} (tidak dihapus).")


def tulis_aturan(d, mode):
    teks = (f"Aturan keputusan uji embedding, ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM penilaian manual.\n"
            f"Alur: {mode}\n\n"
            f"1. Skor manual per kandidat = rata-rata nilai topik (1-3) terbobot jumlah paper, dan % topik bernilai 1.\n"
            f"   Kalau penilai > 1: rata-rata antar-penilai; kesepakatan dilaporkan (Krippendorff's alpha ordinal,\n"
            f"   kappa berbobot kuadratik per pasangan penilai).\n"
            f"2. Pasangan yang dibandingkan: model manual dgn jumlah topik paling dekat (granularitas setara).\n"
            f"3. SERI kalau |selisih rata-rata| < {SERI_RATA2} DAN |selisih % nilai 1| < {SERI_PCT1} poin.\n"
            f"   - rata-rata lebih tinggi >= {SERI_RATA2} -> model itu lebih baik, kecuali % nilai 1-nya juga lebih\n"
            f"     tinggi >= {SERI_PCT1} poin (bertentangan -> dibahas dengan pembimbing);\n"
            f"   - rata-rata seri tetapi % nilai 1 berbeda >= {SERI_PCT1} poin -> yang % nilai 1-nya lebih rendah.\n"
            f"4. Embedding terpilih = lebih baik secara manual DAN tidak kalah secara otomatis (regresi C_v/NPMI\n"
            f"   setelah jumlah topik disamakan, konsistensi di sebagian besar setting UMAP).\n"
            f"5. Seri -> {MODEL_ACUAN} (model khusus publikasi ilmiah, dirancang untuk paper).\n"
            f"6. Nilai menyeluruh (1-5) & topik hilang/tergabung: pendukung, dibaca bila hasil 1-3 seri/bertentangan.\n"
            f"7. Kalau kesepakatan antar-penilai lemah (alpha < 0,4), selisih skor manual tidak dipakai sbg penentu;\n"
            f"   hasil dianggap seri.\n")
    (d / "aturan_keputusan.txt").write_text(teks, encoding="utf-8")


def tulis_buta(mode: str, ktx: Konteks, kandidat: list):
    """kandidat: list dict {model, umap_nn, umap_dim, cfg, asal, seed?}; hanya model manual yg diberi file intip."""
    d = DIR_GRID / mode
    arsipkan(d)
    (d / "buta").mkdir(parents=True, exist_ok=True)
    (d / "_kunci").mkdir(parents=True, exist_ok=True)
    tulis_aturan(d, mode)
    manual = [k for k in kandidat if k["model"] in ge.MODEL_MANUAL]
    if len(manual) > 26:
        raise SystemExit("Kandidat manual > 26, kode huruf tidak cukup.")
    kode_acak = [chr(ord("A") + i) for i in range(len(manual))]      # huruf: tidak bisa dikira jumlah klaster
    random.Random(SEED_BUTA.get(mode, 303)).shuffle(kode_acak)
    rows, ada_xlsx = [], False
    for k in kandidat:
        t0 = time.time()
        tm, topics, m = jalankan(ktx, k["model"], k["umap_nn"], k["umap_dim"], k["cfg"], k.get("seed"))
        kode = kode_acak.pop() if k["model"] in ge.MODEL_MANUAL else ""
        if kode:
            ada_xlsx = simpan_tabel(intip(ktx, k["model"], tm, topics), d / "buta" / f"intip_{kode}")
        rows.append({"kode": kode, "model": k["model"], "asal": k["asal"], "umap_nn": k["umap_nn"],
                     "umap_dim": k["umap_dim"], "konfigurasi": tm_mod.nama_cfg(k["cfg"]), **baris_metrik(m)})
        print(f"  kandidat {len(rows)}/{len(kandidat)} selesai ({time.time() - t0:.0f} dtk)")   # tanpa kode (buta)
    hasil = pd.DataFrame(rows)
    hasil.to_csv(d / "_kunci" / "kandidat_terbuka.csv", index=False, encoding="utf-8-sig")
    hasil.loc[hasil["kode"] != "", ["kode", "model", "asal", "umap_nn", "umap_dim", "konfigurasi"]].to_csv(
        d / "_kunci" / "kunci.csv", index=False, encoding="utf-8-sig")
    buta = hasil[hasil["kode"] != ""].drop(columns=["model", "asal", "umap_nn", "umap_dim", "konfigurasi"]) \
        .sort_values("kode")
    buta.to_csv(d / "kandidat_buta.csv", index=False, encoding="utf-8-sig")
    kode_urut = sorted(buta["kode"])
    simpan_tabel(pd.DataFrame({"kode": kode_urut, "nilai_menyeluruh": "", "topik_hilang_atau_tergabung": "",
                               "catatan": ""}), d / "buta" / "penilaian_menyeluruh")
    (d / "buta" / "PETUNJUK_PENILAI.txt").write_text(PETUNJUK, encoding="utf-8")
    teks_urut = "Urutan menilai file intip (penilai ke-1 pakai nomor 1, ke-2 nomor 2, dst.; lebih dari 6 penilai:\n" \
                "ulang dari nomor 1). Catat nomor urutan yang kamu pakai di kolom catatan penilaian_menyeluruh.\n\n"
    teks_urut += "\n".join(f"{i}. " + " -> ".join(f"intip_{x}" for x in u)
                           for i, u in enumerate(urutan_berimbang(kode_urut), start=1))
    (d / "buta" / "urutan_penilaian.txt").write_text(teks_urut + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print("\nKANDIDAT UNTUK PENILAIAN MANUAL (buta):")
    print(buta.to_string(index=False))
    oto = hasil[hasil["kode"] == ""]
    if len(oto):
        print("\nPembanding otomatis (tidak dinilai manual):")
        print(oto[["model", "asal", "umap_nn", "umap_dim", "konfigurasi", "n_topik", "outlier_pct", "c_v", "c_npmi",
                   "diversity", "dbcv"]].to_string(index=False))
    if not ada_xlsx:
        print("\n[!] openpyxl tidak terpasang -> hanya CSV yang dibuat. Disarankan: pip install openpyxl, lalu "
              "jalankan ulang supaya penilai mendapat versi .xlsx.")
    print(f"\nBerikan ke penilai HANYA folder: {d / 'buta'}  (file intip .xlsx/.csv, penilaian_menyeluruh, PETUNJUK, "
          f"urutan_penilaian.txt)")
    print(f"Aturan keputusan sudah ditulis: {d / 'aturan_keputusan.txt'}")
    print(f"JANGAN buka {d / '_kunci'} dan kandidat_buta.csv sebelum selesai menilai. "
          f"Setelah file kembali: MODE = 'cek' (validasi, tanpa membuka kunci), lalu MODE = 'rekap'.")


def silhouette_plot(ktx: Konteks, kode, nn, dim, ks):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import silhouette_samples
    except ImportError:
        return
    R = ktx.R(kode, nn, dim)
    fig, ax = plt.subplots(1, len(ks), figsize=(5 * len(ks), 6), squeeze=False)
    for i, k in enumerate(ks):
        lab, _, _ = ge.label_klaster(R, dict(metode="kmeans", k=int(k)))
        s = silhouette_samples(R, lab)
        y = 0
        for c in range(int(k)):
            v = np.sort(s[lab == c])
            ax[0, i].fill_betweenx(np.arange(y, y + len(v)), 0, v, alpha=0.7)
            y += len(v) + 5
        ax[0, i].axvline(s.mean(), ls="--", color="red", lw=1)
        ax[0, i].set_title(f"k={k} (rata-rata {s.mean():.3f})")
        ax[0, i].set_yticks([])
        ax[0, i].set_xlabel("silhouette (ruang UMAP)")
    fig.suptitle(f"Silhouette plot K-Means {kode} | UMAP nn={nn}, dim={dim}")
    fig.tight_layout()
    ge.DIR_PLOT.mkdir(parents=True, exist_ok=True)
    fig.savefig(ge.DIR_PLOT / f"silhouette_{kode}.png", dpi=110)
    plt.close(fig)


# ─────────────────────────────────────────────
# EKSPLORASI: pilih dari semua kombinasi (pelengkap)
# ─────────────────────────────────────────────
def eksplorasi(grid: pd.DataFrame):
    ktx = Konteks()
    kandidat, ringkas = [], []
    for kode in ge.semua_model():
        g = grid[grid["model"] == kode]
        if g.empty:
            print(f"[!] {kode} tidak ada di grid_semua.csv -> jalankan grid_embedding.py dulu")
            continue
        km = g[(g["metode"] == "kmeans") & g["kandidat_kmeans"].astype(bool)].copy()
        km = km[lolos(km)] if lolos(km).any() else km
        km["komposit_asli"] = 0.5 * minmax(km["sil_asli"]) + 0.5 * (1 - minmax(km["db_asli"]))
        b = km.sort_values("komposit_asli", ascending=False).iloc[0]
        kandidat.append(dict(model=kode, umap_nn=int(b["umap_nn"]), umap_dim=int(b["umap_dim"]), cfg=cfg_dari(b),
                             asal="K-Means terbaik (komposit silhouette+DB ruang asli)"))
        ringkas.append({"model": kode, "metode": "kmeans", "umap": f"nn{int(b['umap_nn'])}-d{int(b['umap_dim'])}",
                        "konfigurasi": b["konfigurasi"], "k_siku": int(b["k_siku"]),
                        "komposit_asli": round(b["komposit_asli"], 3)})
        ks = g[(g["metode"] == "kmeans") & (g["umap_nn"] == b["umap_nn"]) & (g["umap_dim"] == b["umap_dim"])
               & g["kandidat_kmeans"].astype(bool)]["k"].astype(int).tolist()
        silhouette_plot(ktx, kode, int(b["umap_nn"]), int(b["umap_dim"]), ks)

        hd = g[g["metode"] == "hdbscan"]
        hl = hd[lolos(hd) & hd["rel_validity"].notna()]
        asal = "HDBSCAN terbaik (relative validity, lolos syarat)"
        if hl.empty:
            hl, asal = hd[hd["rel_validity"].notna()], "HDBSCAN terbaik (relative validity; TIDAK ada yg lolos syarat)"
        b = hl.sort_values("rel_validity", ascending=False).iloc[0]
        kandidat.append(dict(model=kode, umap_nn=int(b["umap_nn"]), umap_dim=int(b["umap_dim"]), cfg=cfg_dari(b),
                             asal=asal))
        ringkas.append({"model": kode, "metode": "hdbscan", "umap": f"nn{int(b['umap_nn'])}-d{int(b['umap_dim'])}",
                        "konfigurasi": b["konfigurasi"], "rel_validity": b["rel_validity"]})
    tulis_buta("eksplorasi", ktx, kandidat)
    d = DIR_GRID / "eksplorasi" / "_kunci"
    pd.DataFrame(ringkas).to_csv(d / "pilihan_per_model.csv", index=False, encoding="utf-8-sig")
    print(f"Pilihan per model x algoritma disimpan (terbuka) di {d / 'pilihan_per_model.csv'}")


# ─────────────────────────────────────────────
# SELEKSI: pilih embedding secara setara (utama)
# ─────────────────────────────────────────────
def folder_seleksi() -> str:
    """Konfigurasi bawaan -> 'seleksi'; konfigurasi lain -> 'seleksi_mcs20ms5' dst. (supaya tidak saling timpa)."""
    if KONFIG_A == KONFIG_A_BAWAAN:
        return "seleksi"
    return f"seleksi_mcs{KONFIG_A['min_cluster_size']}ms{KONFIG_A.get('min_samples')}"


def jaga_sidik(ktx: Konteks, d) -> None:
    """Hasil tahap A & label seed di folder d hanya sah untuk embedding, korpus, dan konfigurasi yang sama.
    Catat sidiknya; kalau berubah, arsipkan hasil lama supaya dihitung ulang (penilaian yang sudah ada -> berhenti)."""
    sekarang = {"n_dokumen": int(len(ktx.docs)), "konfig": tm_mod.nama_cfg(KONFIG_A),
                "model": {k: ge.sidik_embedding(ktx.E(k)) for k in ge.semua_model()}}
    f = d / "sidik.json"
    if not f.exists():
        f.write_text(json.dumps(sekarang, indent=2), encoding="utf-8")
        if (d / "tahapA_semua.csv").exists():
            print("[i] sidik.json dicatat pertama kali; hasil tahap A yang sudah ada dianggap cocok.")
        return
    lama = json.loads(f.read_text(encoding="utf-8"))
    beda = [k for k in sekarang["model"] if lama.get("model", {}).get(k) not in (None, sekarang["model"][k])]
    if lama.get("n_dokumen") != sekarang["n_dokumen"] or lama.get("konfig") != sekarang["konfig"] or beda:
        if sudah_dinilai(d) and not TIMPA_PENILAIAN:
            raise SystemExit(f"Embedding/korpus/konfigurasi berubah ({beda or 'korpus/konfigurasi'}) padahal sudah ada "
                             f"penilaian di {d}. Selesaikan rekap dulu, atau set TIMPA_PENILAIAN = True.")
        tujuan = d / "_arsip" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_sidik_berubah")
        tujuan.mkdir(parents=True, exist_ok=True)
        for p in list(d.glob("tahapA_*.csv")) + [d / "_label", f]:
            if p.exists():
                shutil.move(str(p), str(tujuan / p.name))
        print(f"[!] Embedding/korpus/konfigurasi berubah ({beda or 'korpus/konfigurasi'}) -> hasil lama dipindah ke "
              f"{tujuan}; tahap A dihitung ulang.")
        f.write_text(json.dumps(sekarang, indent=2), encoding="utf-8")
    else:
        # model baru yang belum tercatat ditambahkan
        lama["model"] = {**lama.get("model", {}), **sekarang["model"]}
        f.write_text(json.dumps(lama, indent=2), encoding="utf-8")


def tahap_a(ktx: Konteks, d) -> pd.DataFrame:
    f_a = d / "tahapA_semua.csv"
    sudah = pd.read_csv(f_a) if f_a.exists() else pd.DataFrame()
    rows = sudah.to_dict("records")
    selesai = {(r["model"], int(r["umap_nn"]), int(r["umap_dim"])) for r in rows}
    total = len(ge.semua_model()) * len(ge.UMAP_NN) * len(ge.UMAP_DIM)
    ada = sum(1 for k in selesai if k[0] in ge.semua_model())
    print(f"Tahap A: {total} run (model x UMAP) dengan {tm_mod.nama_cfg(KONFIG_A)}, seed {tm_mod.SEED}; "
          f"sudah ada {ada}.")
    for kode in ge.semua_model():
        for nn in ge.UMAP_NN:
            for dim in ge.UMAP_DIM:
                if (kode, nn, dim) in selesai:
                    continue
                t0 = time.time()
                _, _, m = jalankan(ktx, kode, nn, dim, KONFIG_A)
                rows.append({"model": kode, "umap_nn": nn, "umap_dim": dim, **baris_metrik(m)})
                pd.DataFrame(rows).to_csv(f_a, index=False, encoding="utf-8-sig")      # simpan tiap run (resume)
                print(f"  {kode:9s} nn={nn:>2} d={dim:>2}: topik={m['n_topik']} outlier={m['outlier_pct']}% "
                      f"c_v={m['c_v']} npmi={m['c_npmi']} dbcv={m['dbcv']} ({time.time() - t0:.0f} dtk)")
    a = pd.DataFrame(rows)
    return a[a["model"].isin(ge.semua_model())].reset_index(drop=True)


def teratas_dbcv(a: pd.DataFrame, kode, n) -> pd.DataFrame:
    s = a[a["model"] == kode]
    s_ok = s[lolos(s) & s["dbcv"].notna()]
    if s_ok.empty:
        print(f"[!] {kode}: tidak ada setting yang lolos SYARAT -> dipakai DBCV tertinggi tanpa syarat (catat di laporan)")
        s_ok = s[s["dbcv"].notna()]
    return s_ok.sort_values("dbcv", ascending=False).head(n)


def tahap_seed(ktx: Konteks, d, a: pd.DataFrame):
    """Setting teratas tiap model manual x semua seed -> metrik per seed + stabilitas thd seed utama."""
    f_s = d / "tahapA_seed.csv"
    dir_lab = d / "_label"
    dir_lab.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(f_s).to_dict("records") if f_s.exists() else []
    semua_seed = [tm_mod.SEED] + list(SEED_TAMBAHAN)
    stab_rows = []
    for kode in ge.MODEL_MANUAL:
        top = teratas_dbcv(a, kode, N_TERATAS_SEED)
        print(f"\nUji seed {kode}: {len(top)} setting teratas (DBCV) x {len(semua_seed)} seed")
        for _, b in top.iterrows():
            nn, dim = int(b["umap_nn"]), int(b["umap_dim"])
            lab = {}
            for sd in semua_seed:
                f_l = dir_lab / f"{kode}_nn{nn}_d{dim}_s{sd}.npy"
                kunci = (kode, nn, dim, sd)
                ada_baris = any((r["model"], int(r["umap_nn"]), int(r["umap_dim"]), int(r["seed"])) == kunci
                                for r in rows)
                if ada_baris and f_l.exists():
                    lab[sd] = np.load(f_l)
                    continue
                t0 = time.time()
                _, topics, m = jalankan(ktx, kode, nn, dim, KONFIG_A, sd)
                np.save(f_l, topics)
                lab[sd] = topics
                rows = [r for r in rows if (r["model"], int(r["umap_nn"]), int(r["umap_dim"]), int(r["seed"])) != kunci]
                rows.append({"model": kode, "umap_nn": nn, "umap_dim": dim, "seed": sd, **baris_metrik(m)})
                pd.DataFrame(rows).to_csv(f_s, index=False, encoding="utf-8-sig")
                print(f"  {kode:9s} nn={nn:>2} d={dim:>2} seed={sd:>4}: topik={m['n_topik']} "
                      f"outlier={m['outlier_pct']}% c_v={m['c_v']} npmi={m['c_npmi']} dbcv={m['dbcv']} "
                      f"({time.time() - t0:.0f} dtk)")
            ref = lab[tm_mod.SEED]
            top0 = ce.himpunan(ref)
            ami, muncul = [], []
            for sd in SEED_TAMBAHAN:
                ami.append(adjusted_mutual_info_score(ref, lab[sd]))
                tv = ce.himpunan(lab[sd])
                muncul.append(np.mean([ce.jaccard_terbaik(A, tv) >= JACCARD_STABIL for A in top0.values()]))
            stab_rows.append({"model": kode, "umap_nn": nn, "umap_dim": dim, "dbcv_seed42": b["dbcv"],
                              "ami_rata2": round(float(np.mean(ami)), 4), "ami_min": round(float(np.min(ami)), 4),
                              "pct_topik_muncul_ulang": round(100 * float(np.mean(muncul)), 1)})
    s = pd.DataFrame(rows)
    s = s[s["model"].isin(ge.MODEL_MANUAL)]
    stabil = pd.DataFrame(stab_rows)
    # ringkas per setting: rata-rata & simpangan baku antar-seed
    agg = s.groupby(["model", "umap_nn", "umap_dim"]).agg(
        **{f"{x}_rata2": (x, "mean") for x in ("n_topik", "outlier_pct", "c_v", "c_npmi", "diversity", "dbcv")},
        **{f"{x}_sd": (x, "std") for x in ("n_topik", "outlier_pct", "c_v", "c_npmi", "diversity", "dbcv")}
    ).round(4).reset_index()
    stabil = stabil.merge(agg, on=["model", "umap_nn", "umap_dim"], how="left")
    stabil.to_csv(d / "tahapA_stabilitas.csv", index=False, encoding="utf-8-sig")
    # noise = median simpangan baku antar-seed (semua setting yang diuji, model manual)
    noise = {x: float(agg[f"{x}_sd"].median()) for x in ("n_topik", "c_v", "c_npmi", "diversity", "dbcv")}
    pd.DataFrame([{"metrik": k, "sd_antar_seed_median": round(v, 4)} for k, v in noise.items()]).to_csv(
        d / "tahapA_noise.csv", index=False, encoding="utf-8-sig")
    return stabil, noise


def pilih_setting(kode, a: pd.DataFrame, stabil: pd.DataFrame):
    if PILIH_SETTING == "stabil" and stabil is not None and (stabil["model"] == kode).any():
        st = stabil[stabil["model"] == kode]
        calon = st[st["ami_rata2"] >= st["ami_rata2"].max() - TOL_STABIL]
        b = calon.sort_values("dbcv_seed42", ascending=False).iloc[0]
        r = a[(a["model"] == kode) & (a["umap_nn"] == b["umap_nn"]) & (a["umap_dim"] == b["umap_dim"])].iloc[0]
        return r, f"tahap A: setting UMAP paling stabil antar-seed (AMI {b['ami_rata2']:.3f}), lolos syarat"
    r = teratas_dbcv(a, kode, 1).iloc[0]
    return r, "tahap A: setting UMAP terbaik (DBCV, lolos syarat)"


def konsistensi(a: pd.DataFrame, noise: dict) -> pd.DataFrame:
    """Per setting UMAP: model acuan vs model lain. Selisih <= noise seed dihitung seri."""
    kons = []
    acuan = a[a["model"] == MODEL_ACUAN].set_index(["umap_nn", "umap_dim"])
    for kode in [m for m in ge.semua_model() if m != MODEL_ACUAN]:
        lain = a[a["model"] == kode].set_index(["umap_nn", "umap_dim"])
        idx = acuan.index.intersection(lain.index)
        r = {"pembanding": kode, "n_setting": len(idx),
             "n_topik_median_acuan": acuan.loc[idx, "n_topik"].median(),
             "n_topik_median_pembanding": lain.loc[idx, "n_topik"].median()}
        for x in METRIK_TEKS:
            dif = (acuan.loc[idx, x] - lain.loc[idx, x]).dropna()
            tol = noise.get(x, 0.0) if noise else 0.0
            r[f"{x} acuan menang/seri/kalah"] = (f"{int((dif > tol).sum())}/{int((dif.abs() <= tol).sum())}/"
                                                 f"{int((dif < -tol).sum())}")
            r[f"selisih_median_{x}"] = round(float(dif.median()), 4) if len(dif) else np.nan
        kons.append(r)
    return pd.DataFrame(kons)


def _ols(d: pd.DataFrame, y: str, model_lain: list, setting: list, pakai_outlier: bool):
    kolom = ["konstanta", "log_n_topik"] + (["outlier_pct"] if pakai_outlier else []) \
        + [f"model={m}" for m in model_lain] + [f"setting={s}" for s in setting]
    X = np.column_stack([np.ones(len(d)), np.log(d["n_topik"].astype(float))]
                        + ([d["outlier_pct"].astype(float)] if pakai_outlier else [])
                        + [(d["model"] == m).astype(float) for m in model_lain]
                        + [(d["setting"] == s).astype(float) for s in setting])
    beta, *_ = np.linalg.lstsq(X, d[y].astype(float).to_numpy(), rcond=None)
    return dict(zip(kolom, beta))


def regresi(a: pd.DataFrame) -> pd.DataFrame:
    """OLS: metrik ~ log(n_topik) [+ outlier_pct] + model + setting UMAP (efek tetap).
    Koefisien model = selisih thd MODEL_ACUAN setelah jumlah topik (dan % outlier) & setting disamakan.
    Selang 95% = persentil bootstrap: setting UMAP diambil ulang secara acak (dengan pengembalian) N_BOOTSTRAP kali,
    model dihitung ulang tiap kali. Ini menghormati fakta bahwa semua model diukur di setting yang sama.
    Catatan tafsir: jumlah topik dan % outlier juga HASIL dari embedding; menyamakannya menjawab 'kalau granularitas
    sama, embedding mana yang topiknya lebih koheren?', bukan 'embedding mana yang secara keseluruhan lebih baik'."""
    d0 = a[a["n_topik"] >= 2].copy()
    d0["setting"] = d0["umap_nn"].astype(int).astype(str) + "-" + d0["umap_dim"].astype(int).astype(str)
    model_lain = [m for m in ge.semua_model() if m != MODEL_ACUAN and (d0["model"] == m).any()]
    semua_setting = sorted(d0["setting"].unique())
    rng = np.random.default_rng(tm_mod.SEED)
    out = []
    for spesifikasi, pakai_out in (("jumlah topik", False), ("jumlah topik + % outlier", True)):
        for y in METRIK_TEKS:
            d = d0[d0[y].notna()]
            utama = _ols(d, y, model_lain, semua_setting[1:], pakai_out)
            boot = {k: [] for k in utama if not k.startswith("setting=") and k != "konstanta"}
            for _ in range(N_BOOTSTRAP):
                pilih = rng.choice(semua_setting, size=len(semua_setting), replace=True)
                db = pd.concat([d[d["setting"] == s_] for s_ in pilih], ignore_index=True)
                ada = sorted(db["setting"].unique())
                ml = [m for m in model_lain if (db["model"] == m).any()]
                b_ = _ols(db, y, ml, ada[1:], pakai_out)
                for k in boot:
                    if k in b_:
                        boot[k].append(b_[k])
            for k, v in boot.items():
                lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) >= 20 else (np.nan, np.nan))
                out.append({"spesifikasi": spesifikasi, "metrik": y, "suku": k, "koefisien": round(float(utama[k]), 4),
                            "ci95_bawah": round(float(lo), 4), "ci95_atas": round(float(hi), 4), "n_baris": len(d)})
    return pd.DataFrame(out)


def seleksi(grid: pd.DataFrame):
    ktx = Konteks()
    nama = folder_seleksi()
    d = DIR_GRID / nama
    d.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    jaga_sidik(ktx, d)

    a = tahap_a(ktx, d)
    stabil, noise = tahap_seed(ktx, d, a)
    print("\nSTABILITAS & NOISE ANTAR-SEED (setting teratas tiap model manual):")
    print(stabil[["model", "umap_nn", "umap_dim", "dbcv_seed42", "ami_rata2", "ami_min", "pct_topik_muncul_ulang",
                  "n_topik_rata2", "n_topik_sd", "c_v_rata2", "c_v_sd", "c_npmi_rata2", "c_npmi_sd"]]
          .to_string(index=False))
    print("Noise (median simpangan baku antar-seed): "
          + ", ".join(f"{k}={v:.4f}" for k, v in noise.items()))

    kons = konsistensi(a, noise)
    kons.to_csv(d / "tahapA_konsistensi.csv", index=False, encoding="utf-8-sig")
    print(f"\nKONSISTENSI per setting UMAP ({MODEL_ACUAN} vs model lain; selisih <= noise seed = seri):")
    print(kons.to_string(index=False))
    print("Catatan: DBCV tidak dibandingkan antar-model (dihitung di ruang UMAP masing-masing model).")

    reg = regresi(a)
    reg.to_csv(d / "tahapA_regresi.csv", index=False, encoding="utf-8-sig")
    for spes, r_ in reg.groupby("spesifikasi", sort=False):
        print(f"\nREGRESI metrik ~ model + {spes} + setting UMAP (acuan = {MODEL_ACUAN}; selang 95% bootstrap atas "
              f"setting UMAP, {N_BOOTSTRAP}x):")
        print(r_.drop(columns="spesifikasi").to_string(index=False))
    print("Cara baca: koefisien model=X = selisih metrik X terhadap acuan pada jumlah topik (dan % outlier) & setting\n"
          "  yang sama. Selang memuat 0, atau koefisien lebih kecil dari noise seed -> tidak ada beda yang berarti.\n"
          "  Kalau kedua spesifikasi memberi arah & besar yang sama, kesimpulan tidak bergantung pada % outlier.")

    # kandidat manual: setting terpilih tiap model + versi 'setara' model manual kedua
    kandidat, terbaik = [], {}
    for kode in ge.semua_model():
        if kode in ge.MODEL_MANUAL:
            b, asal = pilih_setting(kode, a, stabil)
        else:
            b, asal = teratas_dbcv(a, kode, 1).iloc[0], "tahap A: setting UMAP terbaik (DBCV, lolos syarat)"
        terbaik[kode] = b
        kandidat.append(dict(model=kode, umap_nn=int(b["umap_nn"]), umap_dim=int(b["umap_dim"]), cfg=dict(KONFIG_A),
                             asal=asal))
    m1, m2 = ge.MODEL_MANUAL[0], ge.MODEL_MANUAL[1]
    target = int(terbaik[m1]["n_topik"])
    g2 = grid[(grid["model"] == m2) & (grid["metode"] == "hdbscan") & (grid["umap_nn"] == terbaik[m2]["umap_nn"])
              & (grid["umap_dim"] == terbaik[m2]["umap_dim"])].copy()
    if len(g2):
        g2["selisih"] = (g2["n_topik"] - target).abs()
        g2_ok = g2[lolos(g2)]                       # versi setara juga harus lolos SYARAT (outlier, topik terbesar)
        b = (g2_ok if len(g2_ok) else g2).sort_values(["selisih", "outlier_pct"]).iloc[0]
        sekarang = abs(int(terbaik[m2]["n_topik"]) - target)
        if int(b["selisih"]) < sekarang:
            kandidat.append(dict(model=m2, umap_nn=int(b["umap_nn"]), umap_dim=int(b["umap_dim"]), cfg=cfg_dari(b),
                                 asal=f"tahap A: {m2} disetarakan ke ~{target} topik ({m1})"))
    else:
        print(f"[!] {m2} belum ada di grid_semua.csv -> versi setara dilewati (jalankan grid_embedding.py dulu)")
    print()
    if nama != "seleksi":
        # uji kekokohan dgn konfigurasi lain: TIDAK membuat file penilai (penilaian manual hanya untuk folder utama)
        t = pd.DataFrame([{"model": k["model"], "asal": k["asal"], "umap_nn": k["umap_nn"], "umap_dim": k["umap_dim"],
                           "konfigurasi": tm_mod.nama_cfg(k["cfg"])} for k in kandidat])
        t.to_csv(d / "setting_terpilih.csv", index=False, encoding="utf-8-sig")
        print("SETTING TERPILIH (uji kekokohan; tidak ada file penilai di folder ini):")
        print(t.to_string(index=False))
        print(f"\nBandingkan tahapA_regresi.csv & tahapA_konsistensi.csv di folder ini dengan folder 'seleksi'.")
        return
    tulis_buta(nama, ktx, kandidat)
    print("\nTahap berikutnya (tuning kedua model manual + HDBSCAN vs K-Means) dikerjakan SETELAH rekap penilaian manual.")


# ─────────────────────────────────────────────
# PENILAI TUNGGAL (MODE "sendiri")
# ─────────────────────────────────────────────
PETUNJUK_SENDIRI = """PETUNJUK PENILAIAN SENDIRI (baca dulu)

File nilai_topik (.xlsx disarankan; .csv kalau tidak punya Excel - isi SALAH SATU saja) berisi SEMUA topik dari
SEMUA hasil pengelompokan, dicampur acak. Satu baris = satu topik. Kolom 'id' hanya nomor acak.
Kamu TIDAK perlu (dan jangan berusaha) menebak topik itu berasal dari hasil yang mana. Kalau ada dua baris yang
mirip sekali, itu wajar (hasil yang berbeda bisa menemukan topik yang sama): nilai masing-masing apa adanya.

Kolom yang dibaca:
  kata_kunci    : 10 kata paling khas topik
  prodi_teratas : 3 program studi penulis terbanyak (urut dari terbanyak)
  judul_khas    : 3 judul paling dekat dengan pusat topik (contoh TERBAIK, cenderung rapi)
  judul_acak    : beberapa judul anggota yang diambil acak (gambaran isi topik yang SEBENARNYA)
  -> beri bobot lebih pada judul_acak: kalau judul acak tidak nyambung dengan kata kunci, topiknya campuran.

Isi kolom 'nilai' tiap baris dengan 1, 2, atau 3:
  3 = satu fokus riset yang jelas dan bisa diberi nama singkat
  2 = sebagian besar nyambung, tetapi ada campuran
  1 = campur aduk / tidak bisa diberi nama
Kolom 'catatan' boleh diisi (usulan nama topik, atau apa yang tercampur).

Kasus khusus (berlaku sama untuk semua penilai):
  - Topik nyambung tetapi terasa 'lebih bagus dipisah': coba beri nama singkat TANPA kata "dan".
    Bisa (mis. "Pemasaran digital" yang mencakup media sosial & e-commerce) -> 3.
    Hanya bisa dengan "X dan Y" karena X dan Y bidang yang berbeda (mis. "Pariwisata dan keamanan pangan") -> 2.
    Topik yang LUAS tetapi satu bidang bukan campuran: jangan turunkan nilai hanya karena luas.
  - Kata kunci aneh / terlalu spesifik (nama merek, nama tempat, istilah sangat sempit): nilai tetap berdasarkan
    judul. Kalau judul-judulnya satu fokus, nilai tidak turun; tulis di catatan (mis. "kata kunci: mcdonald terlalu
    spesifik"). Turunkan hanya kalau kata itu menandai sekelompok judul yang fokusnya berbeda dari sisanya.
    Cek arti kata dari judul (mis. "pet" bisa hewan peliharaan atau plastik PET).

Aturan:
  - Nilai dari atas ke bawah, satu baris sendiri-sendiri. Jangan kembali mengubah nilai setelah melihat baris lain.
  - Istirahat tiap +/- 30 baris supaya standar tidak bergeser karena lelah.
  - Jangan mengubah, menghapus, atau mengurutkan ulang baris; jangan mengubah kolom selain nilai/catatan.
  - JANGAN membuka folder _kunci_sendiri, kandidat_buta.csv, atau _kunci sebelum 'rekap'.
  - Sesi 2: JANGAN membuka file sesi 1 lagi. Nilai seolah-olah baru pertama kali melihat.
"""


def _file_nilai(fold):
    x, c = fold / "nilai_topik.xlsx", fold / "nilai_topik.csv"
    isi = [f for f in (x, c) if f.exists() and ada_nilai(f)]
    if len(isi) == 2:
        print(f"[!] {fold}: .xlsx DAN .csv sama-sama diisi -> dipakai .xlsx")
    return isi[0] if isi else (x if x.exists() else c if c.exists() else None)


def _baca(dk, fold, nama_peta, masalah=None):
    """File nilai di folder `fold` dicocokkan ke peta id -> (kode, topik, jumlah).
    -> (DataFrame baris yang dinilai valid, jumlah baris peta); (None, 0) kalau peta belum dibuat."""
    peta_f = dk / "_kunci_sendiri" / nama_peta
    if not peta_f.exists():
        return None, 0
    peta = pd.read_csv(peta_f, dtype=str, keep_default_na=False)
    kosong = peta.iloc[0:0].assign(nilai=pd.Series(dtype=float))
    f = _file_nilai(fold) if fold.exists() else None
    if f is None:
        return kosong, len(peta)
    t = baca_tabel(f)
    lokasi = f"{dk.parent.name}/{dk.name}/{fold.name}/{f.name}"
    if not {"id", "nilai"} <= set(t.columns):
        if masalah is not None:
            masalah.append(f"{lokasi}: kolom id/nilai hilang")
        return kosong, len(peta)
    n = angka(t["nilai"])
    salah = t["nilai"].ne("") & ~n.isin([1, 2, 3])
    if masalah is not None:
        if salah.any():
            masalah.append(f"{lokasi}: nilai harus 1/2/3 (baris {[int(i) + 2 for i in np.where(salah)[0]]})")
        if len(t) != len(peta) or set(t["id"]) != set(peta["id"]):
            masalah.append(f"{lokasi}: {len(t)} baris / id tidak cocok dengan yang dibuat ({len(peta)} baris). "
                           f"Ada baris terhapus, ditambah, atau id diubah.")
        if t["id"].duplicated().any():
            masalah.append(f"{lokasi}: id ganda (baris tergandakan?)")
    ok = n.notna() & ~salah
    v = t.loc[ok, ["id"]].assign(nilai=n[ok].astype(int).values)
    return peta.merge(v, on="id", how="inner"), len(peta)


def _baca_sesi(dk, sesi, masalah=None):
    return _baca(dk, dk / f"sesi{sesi}", f"peta_sesi{sesi}.csv", masalah)


def folder_ai(dk):
    """Folder penilai AI (dibuat nilai_ai.py): <sendiri>/penilai_<nama>/nilai_topik.csv, id sama dgn sesi 1."""
    return sorted(p for p in dk.iterdir() if p.is_dir() and p.name.startswith("penilai_")) if dk.exists() else []


def kumpulkan_sendiri(d, mode, rows, per_topik, masalah, status):
    """Masukkan penilaian desain gabungan ke struktur rekap. Tiap sumber = satu 'penilai':
    sendiri_s1 / sendiri_s2 (peneliti, dua sesi), ai_<nama> (penilai AI, id sesi 1), peneliti_validasi
    (sampel validasi; hanya untuk kesepakatan, bukan skor). Kesepakatan dihitung oleh kode rekap yang sama."""
    dk = d / FOLDER_SENDIRI
    info = json.loads((dk / "_kunci_sendiri" / "info.json").read_text(encoding="utf-8"))
    sumber = [(f"sendiri_s{s}", dk / f"sesi{s}", f"peta_sesi{s}.csv",
               not (s == 2 and info.get("n_ulang") is not None)) for s in (1, 2)]
    sumber += [("ai_" + f.name[len("penilai_"):], f, "peta_sesi1.csv", True) for f in folder_ai(dk)]
    sumber += [("peneliti_validasi", dk / "validasi", "peta_validasi.csv", False)]
    for penilai, fold, nama_peta, untuk_skor in sumber:
        v, n_peta = _baca(dk, fold, nama_peta, masalah)
        if v is None:
            continue
        status.append({"alur": mode, "penilai": penilai, "kode": "(campur, buta)",
                       "file": f"{fold.name}/nilai_topik", "topik_dinilai": f"{len(v)}/{n_peta}", "menyeluruh": "-"})
        if v.empty:
            continue
        for r in v.itertuples():
            per_topik.append({"alur": mode, "penilai": penilai, "kode": r.kode, "topik": str(r.topik),
                              "nilai": int(r.nilai)})
        if not untuk_skor:
            continue                            # sampel -> hanya untuk kesepakatan, bukan skor
        for kode, s in v.groupby("kode"):
            w = s["jumlah"].astype(float)
            n_kode = int(info["n_topik_per_kode"][kode])
            rows.append({"alur": mode, "penilai": penilai, "kode": kode,
                         "topik_dinilai": f"{len(s)}/{n_kode}",
                         "nilai_rata2_terbobot": round(float((s["nilai"] * w).sum() / w.sum()), 3),
                         "pct_topik_nilai3": round(100 * float((s["nilai"] == 3).mean()), 1),
                         "pct_topik_nilai1": round(100 * float((s["nilai"] == 1).mean()), 1),
                         "nilai_menyeluruh": np.nan})


def status_sendiri(d):
    """-> (sesi1 lengkap?, sesi2 dibuat?, sesi2 lengkap?) tanpa membuka kunci kandidat."""
    dk = d / FOLDER_SENDIRI
    v1, n1 = _baca_sesi(dk, 1)
    v2, n2 = _baca_sesi(dk, 2)
    return (v1 is not None and len(v1) == n1 > 0), v2 is not None, (v2 is not None and len(v2) == n2 > 0)


def siap_rekap_sendiri(d):
    """-> (siap?, alasan). Desain AI: semua folder penilai_* lengkap + sampel validasi lengkap.
    Desain peneliti dua sesi: sesi 1 & sesi 2 lengkap."""
    dk = d / FOLDER_SENDIRI
    ai = folder_ai(dk)
    if ai:
        kurang = [f.name for f in ai if (lambda v: v[0] is None or len(v[0]) != v[1])(_baca(dk, f, "peta_sesi1.csv"))]
        if kurang:
            return False, f"penilai AI belum lengkap: {kurang} (jalankan nilai_ai.py lagi untuk melanjutkan)"
        vv, nv = _baca(dk, dk / "validasi", "peta_validasi.csv")
        if vv is None:
            return False, "sampel validasi peneliti belum dibuat (python analisis_embedding.py validasi)"
        if len(vv) != nv:
            return False, f"sampel validasi baru terisi {len(vv)}/{nv}"
        return True, ""
    l1, _, l2 = status_sendiri(d)
    if not (l1 and l2):
        return False, "sesi 1 dan sesi 2 harus terisi semua"
    return True, ""


def validasi():
    """Sampel acak N_VALIDASI topik dari file gabungan, id baru (V...), untuk dinilai peneliti sebagai pembanding
    penilai AI. Dinilai TANPA melihat nilai AI."""
    dk = DIR_GRID / "seleksi" / FOLDER_SENDIRI
    kk = dk / "_kunci_sendiri"
    if not kk.exists():
        raise SystemExit("File gabungan belum dibuat -> jalankan MODE 'sendiri' dulu.")
    if (kk / "peta_validasi.csv").exists():
        print(f"Sampel validasi sudah ada: {dk / 'validasi'}. Isi lalu jalankan 'cek'.")
        return
    info = json.loads((kk / "info.json").read_text(encoding="utf-8"))
    pool = pd.read_csv(kk / "gabungan.csv", dtype=str, keep_default_na=False)
    rng = np.random.default_rng(info["seed"] + 2)
    if N_VALIDASI < len(pool):
        pool = pool.sample(n=N_VALIDASI, random_state=int(rng.integers(0, 2**31 - 1)))
    tampil, peta = _tabel_sesi(pool, "V", rng)
    (dk / "validasi").mkdir(parents=True, exist_ok=True)
    peta.to_csv(kk / "peta_validasi.csv", index=False, encoding="utf-8-sig")
    info.update(dibuat_validasi=datetime.now().isoformat(timespec="seconds"), n_validasi=len(peta))
    (kk / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    simpan_tabel(tampil, dk / "validasi" / "nilai_topik")
    print(f"Sampel validasi dibuat: {dk / 'validasi'} ({len(tampil)} topik acak, id baru).")
    print("Isi dengan rubrik yang sama (PETUNJUK_SENDIRI.txt) TANPA membuka hasil penilai AI. Lalu 'cek' dan 'rekap'.")


def tulis_aturan_sendiri(dk, n_ulang):
    teks = (f"TAMBAHAN aturan keputusan, ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM penilaian manual.\n"
            f"Berlaku bersama aturan_keputusan.txt; butir yang tidak disebut di sini tetap.\n\n"
            f"A. Penilai: satu orang (peneliti), karena penilai lain tidak tersedia.\n"
            f"B. Desain buta: semua topik dari semua kandidat digabung dalam SATU file dengan urutan acak dan id acak;\n"
            f"   kode kandidat, jumlah paper, dan angka prodi disembunyikan. Penilai tidak tahu topik berasal dari\n"
            f"   kandidat mana, dan jumlah topik per kandidat tidak terlihat. Penilaian menyeluruh (1-5) per kandidat\n"
            f"   tidak dipakai karena tidak bisa dibuat buta dalam desain ini (aturan 6 gugur).\n"
            f"C. Dua sesi: sesi 2 paling cepat {JEDA_SESI_HARI} hari setelah sesi 1 dibuat, urutan & id baru, tanpa melihat\n"
            f"   sesi 1. " + ("Sesi 2 menilai ulang SEMUA topik; skor per kandidat = rata-rata skor sesi 1 dan 2."
                              if n_ulang is None else
                              f"Sesi 2 menilai ulang {n_ulang} topik acak; skor = sesi 1, sesi 2 hanya untuk kesepakatan.") +
            f"\nD. Aturan 7 memakai kesepakatan ANTAR-SESI (Krippendorff's alpha ordinal; kappa berbobot kuadratik\n"
            f"   dilaporkan): alpha < 0,4 -> selisih skor manual tidak dipakai, hasil dianggap seri.\n"
            f"E. Aturan 4 'tidak kalah secara otomatis': model KALAH bila koefisien C_v atau NPMI-nya < -(2 x noise)\n"
            f"   di SEMUA konfigurasi uji kekokohan (spesifikasi '{SPES_KALAH}'). Selisih kecil yang konsisten\n"
            f"   dilaporkan sebagai temuan, bukan penentu.\n"
            f"F. Keterbatasan (dilaporkan): tidak ada penilai independen; kesepakatan antar-sesi mengukur konsistensi\n"
            f"   penilai, bukan kebenaran penilaian.\n")
    (dk / "aturan_tambahan_sendiri.txt").write_text(teks, encoding="utf-8")


def _tabel_sesi(pool: pd.DataFrame, awalan: str, rng) -> tuple:
    p = pool.sample(frac=1, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
    p["id"] = [f"{awalan}{i:03d}" for i in range(1, len(p) + 1)]
    tampil = p[["id", "kata_kunci", "prodi_teratas", "judul_khas", "judul_acak"]].assign(nilai="", catatan="")
    return tampil, p[["id", "kode", "topik", "jumlah"]]


def sendiri(paksa=False):
    d = DIR_GRID / "seleksi"
    dk = d / FOLDER_SENDIRI
    kk = dk / "_kunci_sendiri"
    if not kk.exists():
        # ---------- SESI 1 ----------
        fold = d / "buta"
        if not fold.exists() or not (d / "kandidat_buta.csv").exists():
            raise SystemExit("seleksi/buta atau kandidat_buta.csv belum ada -> jalankan MODE 'seleksi' dulu.")
        if sudah_dinilai(d):
            raise SystemExit("File di seleksi/buta* sudah berisi nilai. Desain 'sendiri' memakai file intip KOSONG; "
                             "pindahkan folder buta yang terisi ke luar folder seleksi dulu.")
        ref = pd.read_csv(d / "kandidat_buta.csv", keep_default_na=False)
        ref = dict(zip(ref["kode"].astype(str), ref["n_topik"].astype(int)))
        bagian = []
        for kode, f in file_intip(fold).items():
            t = baca_tabel(f)
            if len(t) != ref.get(kode, -1):
                raise SystemExit(f"{f}: {len(t)} baris, seharusnya {ref.get(kode)}. Buat ulang dgn MODE 'seleksi'.")
            bagian.append(t.assign(kode=kode))
        if not bagian:
            raise SystemExit("Tidak ada file intip_* di seleksi/buta.")
        pool = pd.concat(bagian, ignore_index=True)
        pool["prodi_teratas"] = pool["prodi_teratas"].str.replace(r"\s*\(\d+\)", "", regex=True)   # angka = ukuran
        acak = int.from_bytes(__import__("os").urandom(4), "little")       # tidak bisa direka ulang oleh penilai
        rng = np.random.default_rng(acak)
        tampil, peta = _tabel_sesi(pool, "T", rng)
        kk.mkdir(parents=True, exist_ok=True)
        (dk / "sesi1").mkdir(parents=True, exist_ok=True)
        pool.drop(columns=["nilai", "catatan"], errors="ignore").to_csv(kk / "gabungan.csv", index=False,
                                                                        encoding="utf-8-sig")
        peta.to_csv(kk / "peta_sesi1.csv", index=False, encoding="utf-8-sig")
        (kk / "info.json").write_text(json.dumps({
            "dibuat_sesi1": datetime.now().isoformat(timespec="seconds"), "seed": acak, "n_ulang": N_ULANG,
            "jeda_hari": JEDA_SESI_HARI, "n_topik_per_kode": {k: int(v) for k, v in pool["kode"].value_counts().items()},
            "sumber": [str(f.name) for f in file_intip(fold).values()]}, indent=2), encoding="utf-8")
        simpan_tabel(tampil, dk / "sesi1" / "nilai_topik")
        (dk / "PETUNJUK_SENDIRI.txt").write_text(PETUNJUK_SENDIRI, encoding="utf-8")
        tulis_aturan_sendiri(dk, N_ULANG)
        print(f"SESI 1 dibuat: {dk / 'sesi1'}  ({len(tampil)} topik, dicampur dari semua kandidat)")
        print(f"Baca dulu {dk / 'PETUNJUK_SENDIRI.txt'}. Aturan tambahan: {dk / 'aturan_tambahan_sendiri.txt'}")
        print(f"JANGAN buka {kk}. Setelah sesi 1 selesai: 'cek', lalu tunggu >= {JEDA_SESI_HARI} hari dan jalankan "
              f"'sendiri' lagi untuk sesi 2.")
        return
    # ---------- SESI 2 ----------
    info = json.loads((kk / "info.json").read_text(encoding="utf-8"))
    lengkap1, ada2, lengkap2 = status_sendiri(d)
    if ada2:
        print("Sesi 2 sudah dibuat." + (" Sudah lengkap -> jalankan 'cek' lalu 'rekap'." if lengkap2 else
                                         " Selesaikan pengisian sesi 2, lalu 'cek' dan 'rekap'."))
        return
    if not lengkap1:
        raise SystemExit("Sesi 1 belum lengkap (jalankan 'cek' untuk melihat baris yang kurang/salah).")
    lewat = (datetime.now() - datetime.fromisoformat(info["dibuat_sesi1"])).total_seconds() / 86400
    if lewat < JEDA_SESI_HARI and not paksa:
        raise SystemExit(f"Baru {lewat:.1f} hari sejak sesi 1 dibuat; tunggu sampai {JEDA_SESI_HARI} hari supaya kamu "
                         f"tidak lagi ingat nilai sesi 1. (Paksa: python analisis_embedding.py sendiri paksa)")
    pool = pd.read_csv(kk / "gabungan.csv", dtype=str, keep_default_na=False)
    rng = np.random.default_rng(info["seed"] + 1)
    if N_ULANG is not None and N_ULANG < len(pool):
        pool = pool.sample(n=N_ULANG, random_state=int(rng.integers(0, 2**31 - 1)))
    tampil, peta = _tabel_sesi(pool, "U", rng)
    (dk / "sesi2").mkdir(parents=True, exist_ok=True)
    peta.to_csv(kk / "peta_sesi2.csv", index=False, encoding="utf-8-sig")
    info.update(dibuat_sesi2=datetime.now().isoformat(timespec="seconds"), n_ulang=N_ULANG,
                jeda_nyata_hari=round(lewat, 1))
    (kk / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    simpan_tabel(tampil, dk / "sesi2" / "nilai_topik")
    print(f"SESI 2 dibuat: {dk / 'sesi2'}  ({len(tampil)} topik, urutan & id baru; {lewat:.1f} hari setelah sesi 1)")
    print("JANGAN buka file sesi 1. Setelah selesai: 'cek', lalu 'rekap'.")


def kalah_otomatis():
    """Aturan 4 (definisi tambahan 27 Okt): kalah bila C_v/NPMI < -(2 x noise) di SEMUA konfigurasi kekokohan."""
    f = DIR_GRID / "kekokohan_regresi.csv"
    if not f.exists():
        print("\n[!] kekokohan_regresi.csv belum ada -> aturan 4 (tidak kalah otomatis) belum bisa dicek; "
              "jalankan MODE 'kekokohan'.")
        return None
    t = pd.read_csv(f)
    t = t[(t["spesifikasi"] == SPES_KALAH) & t["metrik"].isin(["c_v", "c_npmi"])]
    t = t.assign(di_bawah=t["koefisien"] < -t["batas_kecil"])
    r = t.groupby(["model", "metrik"]).agg(n_konfigurasi=("konfigurasi", "nunique"), koef_min=("koefisien", "min"),
                                           koef_maks=("koefisien", "max"), batas=("batas_kecil", "first"),
                                           kalah=("di_bawah", "all")).reset_index()
    r = r[r["model"].isin(ge.MODEL_MANUAL)]
    print(f"\nATURAN 4 - TIDAK KALAH OTOMATIS (kalah = koefisien < -batas di SEMUA konfigurasi; spesifikasi "
          f"'{SPES_KALAH}'; selisih terhadap {MODEL_ACUAN}):")
    print(r.round(4).to_string(index=False) if len(r) else "  (tidak ada model manual lain di kekokohan_regresi.csv)")
    return set(r.loc[r["kalah"], "model"])


# ─────────────────────────────────────────────
# CEK & REKAP PENILAIAN MANUAL
# ─────────────────────────────────────────────
def alpha_ordinal(tabel: pd.DataFrame) -> float:
    """Krippendorff's alpha ordinal. tabel: baris = unit (topik), kolom = penilai, sel = nilai atau NaN.
    Boleh ada sel kosong & > 2 penilai. Unit dgn < 2 nilai diabaikan (Krippendorff, 2011)."""
    nilai = sorted({v for v in tabel.to_numpy().ravel() if pd.notna(v)})
    if len(nilai) < 2:
        return np.nan
    pos = {v: i for i, v in enumerate(nilai)}
    K = len(nilai)
    o = np.zeros((K, K))                                   # matriks koinsidensi
    for _, baris in tabel.iterrows():
        r = [v for v in baris if pd.notna(v)]
        m = len(r)
        if m < 2:
            continue
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[pos[r[a]], pos[r[b]]] += 1.0 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return np.nan
    d2 = np.zeros((K, K))                                  # jarak ordinal
    for c in range(K):
        for k in range(K):
            lo, hi = min(c, k), max(c, k)
            d2[c, k] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    harap = (np.outer(n_c, n_c) * d2).sum()
    return float(1 - (n - 1) * (o * d2).sum() / harap) if harap > 0 else np.nan


def file_menyeluruh(fold):
    x, c = fold / "penilaian_menyeluruh.xlsx", fold / "penilaian_menyeluruh.csv"
    isi = [f for f in (x, c) if f.exists() and ada_nilai(f)]
    return isi[0] if isi else None


def kumpulkan():
    """Baca semua folder penilai di semua alur. Mengembalikan baris skor, nilai per topik, daftar masalah,
    status per file, dan kunci (kunci TIDAK dicetak di sini)."""
    rows, per_topik, masalah, status, kunci_semua = [], [], [], [], {}
    for mode in sorted(p.name for p in DIR_GRID.iterdir() if p.is_dir() and p.name.startswith(("seleksi", "eksplorasi"))):
        d = DIR_GRID / mode
        k = d / "_kunci" / "kandidat_terbuka.csv"
        if k.exists():
            kunci_semua[mode] = pd.read_csv(k, keep_default_na=False)
        ref = {}
        if (d / "kandidat_buta.csv").exists():
            kb = pd.read_csv(d / "kandidat_buta.csv", keep_default_na=False)
            ref = dict(zip(kb["kode"].astype(str), kb["n_topik"].astype(int)))
        if (d / FOLDER_SENDIRI / "_kunci_sendiri").exists():
            if sudah_dinilai(d):
                masalah.append(f"{mode}: folder buta* sudah berisi nilai DAN ada penilaian '{FOLDER_SENDIRI}'. "
                               f"Pakai salah satu desain saja (yang lain pindahkan ke luar folder {mode}).")
            kumpulkan_sendiri(d, mode, rows, per_topik, masalah, status)
            continue                            # desain penilai tunggal: folder buta* tidak dibaca
        for fold in folder_penilai(d):
            penilai = fold.name[5:] or "utama"          # "buta" -> utama, "buta_AB" -> AB
            menyeluruh = {}
            f_m = file_menyeluruh(fold)
            if f_m is not None:
                t_m = baca_tabel(f_m)
                n_m = angka(t_m["nilai_menyeluruh"])
                salah = t_m["nilai_menyeluruh"].ne("") & ~n_m.isin([1, 2, 3, 4, 5])
                if salah.any():
                    masalah.append(f"{mode}/{fold.name}/{f_m.name}: nilai_menyeluruh harus 1-5 "
                                   f"(baris {[int(i) + 2 for i in np.where(salah)[0]]})")
                menyeluruh = {str(kd): v for kd, v, s in zip(t_m["kode"], n_m, salah) if pd.notna(v) and not s}
            for kode, f in file_intip(fold).items():
                lokasi = f"{mode}/{fold.name}/{f.name}"
                t = baca_tabel(f)
                kurang = [c for c in ("topik", "jumlah", "nilai") if c not in t.columns]
                if kurang:
                    masalah.append(f"{lokasi}: kolom {kurang} hilang")
                    continue
                n = angka(t["nilai"])
                salah = t["nilai"].ne("") & ~n.isin([1, 2, 3])
                if salah.any():
                    masalah.append(f"{lokasi}: nilai harus 1/2/3 (baris {[int(i) + 2 for i in np.where(salah)[0]]})")
                if kode in ref and len(t) != ref[kode]:
                    masalah.append(f"{lokasi}: {len(t)} baris, seharusnya {ref[kode]} (ada baris terhapus/ditambah)")
                if t["topik"].duplicated().any():
                    masalah.append(f"{lokasi}: nomor topik ganda (baris tergandakan?)")
                ok = n.notna() & ~salah
                status.append({"alur": mode, "penilai": penilai, "kode": kode, "file": f.name,
                               "topik_dinilai": f"{int(ok.sum())}/{len(t)}",
                               "menyeluruh": "ada" if kode in menyeluruh else "-"})
                if not ok.any():
                    continue
                w = angka(t.loc[ok, "jumlah"])
                for tp, v in zip(t.loc[ok, "topik"], n[ok]):
                    per_topik.append({"alur": mode, "penilai": penilai, "kode": kode, "topik": str(tp),
                                      "nilai": int(v)})
                rows.append({"alur": mode, "penilai": penilai, "kode": kode,
                             "topik_dinilai": f"{int(ok.sum())}/{len(t)}",
                             "nilai_rata2_terbobot": round(float((n[ok] * w).sum() / w.sum()), 3),
                             "pct_topik_nilai3": round(100 * float((n[ok] == 3).mean()), 1),
                             "pct_topik_nilai1": round(100 * float((n[ok] == 1).mean()), 1),
                             "nilai_menyeluruh": menyeluruh.get(kode, np.nan)})
    return rows, per_topik, masalah, status, kunci_semua


def cek():
    """Validasi file kembalian penilai TANPA membuka kunci (aman dijalankan sebelum semua penilai selesai)."""
    _, _, masalah, status, _ = kumpulkan()
    pd.set_option("display.width", 200)
    if status:
        print("STATUS FILE PENILAI (kode masih buta):")
        print(pd.DataFrame(status).to_string(index=False))
    else:
        print("Belum ada folder penilai (buta / buta_<inisial>).")
    if masalah:
        print("\nMASALAH (perbaiki dulu sebelum rekap):")
        for m in masalah:
            print("  - " + m)
    else:
        print("\nTidak ada masalah format. Kalau semua penilai sudah selesai: MODE = 'rekap'.")


def putuskan(acuan, lain):
    d_r = lain["nilai_rata2_terbobot"] - acuan["nilai_rata2_terbobot"]
    d_p = lain["pct_topik_nilai1"] - acuan["pct_topik_nilai1"]
    lebih_lain = d_r >= SERI_RATA2 or (abs(d_r) < SERI_RATA2 and d_p <= -SERI_PCT1)
    lebih_acuan = d_r <= -SERI_RATA2 or (abs(d_r) < SERI_RATA2 and d_p >= SERI_PCT1)
    bentrok = (d_r >= SERI_RATA2 and d_p >= SERI_PCT1) or (d_r <= -SERI_RATA2 and d_p <= -SERI_PCT1)
    if bentrok:
        hasil = "bertentangan (rata-rata & % nilai 1 berlawanan) -> bahas dgn pembimbing"
    elif lebih_lain:
        hasil = f"{lain['model']} lebih baik secara manual"
    elif lebih_acuan:
        hasil = f"{acuan['model']} lebih baik secara manual"
    else:
        hasil = f"seri -> {MODEL_ACUAN} (aturan seri)"
    return round(float(d_r), 3), round(float(d_p), 1), hasil


def rekap(paksa=False):
    from sklearn.metrics import cohen_kappa_score
    d_s = DIR_GRID / "seleksi"
    if (d_s / FOLDER_SENDIRI / "_kunci_sendiri").exists():
        siap, alasan = siap_rekap_sendiri(d_s)
        if not siap and not paksa:
            raise SystemExit(f"Penilaian desain gabungan belum lengkap: {alasan}. Rekap membuka kunci; kalau dibuka "
                             f"sebelum semua penilaian selesai, sisanya tidak lagi buta. Jalankan 'cek' untuk melihat "
                             f"statusnya. (Paksa: python analisis_embedding.py rekap paksa)")
    rows, per_topik, masalah, _, kunci_semua = kumpulkan()
    if masalah:
        print("MASALAH di file penilai (rekap dihentikan supaya kunci tidak terbuka dgn data rusak):")
        for m in masalah:
            print("  - " + m)
        raise SystemExit("Perbaiki file di atas (atau jalankan MODE 'cek'), lalu ulangi rekap.")
    if not rows:
        raise SystemExit("Belum ada file intip yang dinilai.")
    h = pd.DataFrame(rows)
    h.to_csv(DIR_GRID / "rekap_penilaian.csv", index=False, encoding="utf-8-sig")

    # kesepakatan antar-penilai: alpha ordinal (semua penilai sekaligus) + kappa berbobot per pasangan
    pt = pd.DataFrame(per_topik)
    sep, alpha_alur = [], {}
    for (alur, kode), s in pt.groupby(["alur", "kode"]):
        pv = s.pivot_table(index="topik", columns="penilai", values="nilai", aggfunc="first")
        if pv.shape[1] < 2:
            continue
        sep.append({"alur": alur, "kode": kode, "penilai": " + ".join(map(str, pv.columns)),
                    "n_topik": int(pv.notna().sum(axis=1).ge(2).sum()),
                    "alpha_ordinal": round(alpha_ordinal(pv), 3), "kappa_berbobot": np.nan, "pct_sama_persis": np.nan})
        pen = list(pv.columns)
        for i in range(len(pen)):
            for j in range(i + 1, len(pen)):
                x = pv[[pen[i], pen[j]]].dropna()
                if len(x) < 2:
                    continue
                try:
                    kap = cohen_kappa_score(x[pen[i]].astype(int), x[pen[j]].astype(int), labels=[1, 2, 3],
                                            weights="quadratic")
                except Exception:
                    kap = np.nan
                sep.append({"alur": alur, "kode": kode, "penilai": f"{pen[i]} vs {pen[j]}", "n_topik": len(x),
                            "alpha_ordinal": np.nan, "kappa_berbobot": round(float(kap), 3) if pd.notna(kap) else np.nan,
                            "pct_sama_persis": round(100 * float((x[pen[i]] == x[pen[j]]).mean()), 1)})
    for alur, s in pt.groupby("alur"):
        s = s.assign(unit=s["kode"] + "|" + s["topik"])
        pv = s.pivot_table(index="unit", columns="penilai", values="nilai", aggfunc="first")
        if pv.shape[1] >= 2:
            alpha_alur[alur] = round(alpha_ordinal(pv), 3)
            sep.append({"alur": alur, "kode": "SEMUA", "penilai": " + ".join(map(str, pv.columns)),
                        "n_topik": int(pv.notna().sum(axis=1).ge(2).sum()), "alpha_ordinal": alpha_alur[alur],
                        "kappa_berbobot": np.nan, "pct_sama_persis": np.nan})
    sep = pd.DataFrame(sep)
    if len(sep):
        sep.to_csv(DIR_GRID / "kesepakatan_penilai.csv", index=False, encoding="utf-8-sig")

    # gabungan antar-penilai + buka kunci
    g = h.groupby(["alur", "kode"]).agg(n_penilai=("penilai", "nunique"),
                                        nilai_rata2_terbobot=("nilai_rata2_terbobot", "mean"),
                                        pct_topik_nilai3=("pct_topik_nilai3", "mean"),
                                        pct_topik_nilai1=("pct_topik_nilai1", "mean"),
                                        nilai_menyeluruh=("nilai_menyeluruh", "mean")).round(3).reset_index()
    kol_kunci = ["model", "asal", "umap_nn", "umap_dim", "konfigurasi", "n_topik", "outlier_pct", "c_v", "c_npmi",
                 "dbcv"]
    gab = []
    for _, r in g.iterrows():
        kk = kunci_semua.get(r["alur"])
        m = kk[kk["kode"].astype(str) == str(r["kode"])] if kk is not None else pd.DataFrame()
        gab.append({**r.to_dict(), **({c: m.iloc[0][c] for c in kol_kunci if c in m.columns} if len(m) else {})})
    g = pd.DataFrame(gab)
    g.to_csv(DIR_GRID / "rekap_gabungan.csv", index=False, encoding="utf-8-sig")

    # keputusan per alur & algoritma: model acuan vs model manual lain dgn jumlah topik terdekat
    kep = []
    if "model" in g.columns:
        g["algoritma"] = g["konfigurasi"].astype(str).str.split().str[0].str.replace("-leaf", "", regex=False)
        for (alur, alg), s in g.groupby(["alur", "algoritma"]):
            ac = s[s["model"] == MODEL_ACUAN]
            for lain_kode in [m for m in ge.MODEL_MANUAL if m != MODEL_ACUAN]:
                ln = s[s["model"] == lain_kode]
                if ac.empty or ln.empty:
                    continue
                for _, a_r in ac.iterrows():
                    l_r = ln.iloc[(ln["n_topik"].astype(float) - float(a_r["n_topik"])).abs().argsort().iloc[0]]
                    d_r, d_p, hasil = putuskan(a_r, l_r)
                    al = alpha_alur.get(alur, np.nan)
                    if pd.notna(al) and al < 0.4 and not hasil.startswith("seri"):
                        hasil = f"seri -> {MODEL_ACUAN} (kesepakatan lemah, alpha {al:.2f} < 0,4; skor asli: {hasil})"
                    kep.append({"alur": alur, "algoritma": alg, "acuan": f"{a_r['kode']} {MODEL_ACUAN} "
                                f"({int(a_r['n_topik'])} topik)", "pembanding": f"{l_r['kode']} {lain_kode} "
                                f"({int(l_r['n_topik'])} topik)", "selisih_rata2": d_r, "selisih_pct_nilai1": d_p,
                                "alpha_alur": al, "keputusan_manual": hasil})
    kep = pd.DataFrame(kep)
    if len(kep):
        kep.to_csv(DIR_GRID / "keputusan_manual.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("PER PENILAI:")
    print(h.to_string(index=False))
    if len(sep):
        print("\nKESEPAKATAN ANTAR-PENILAI / ANTAR-SESI (sendiri_s1 vs sendiri_s2 = penilai yang sama, dua sesi)\n"
              "(alpha ordinal / kappa berbobot: >= 0,667 baik; 0,4-0,667 sedang; < 0,4 lemah):")
        print(sep.to_string(index=False))
    else:
        print("\n[!] Baru 1 penilai -> kesepakatan tidak bisa dihitung; selisih kecil antar-kandidat belum bisa "
              "dibedakan dari noise penilaian.")
    print("\nGABUNGAN (kunci dibuka):")
    print(g.to_string(index=False))
    if len(kep):
        print(f"\nKEPUTUSAN MANUAL (seri: |selisih rata-rata| < {SERI_RATA2} dan |selisih % nilai 1| < {SERI_PCT1}; "
              f"alpha < 0,4 -> seri):")
        print(kep.to_string(index=False))
        kalah = kalah_otomatis()
        if kalah is not None:
            print("-> " + (f"Model yang KALAH otomatis: {sorted(kalah)}. Kalau model itu unggul secara manual, "
                           f"aturan 4 tidak terpenuhi -> {MODEL_ACUAN}." if kalah else
                           "Tidak ada model manual yang kalah otomatis -> keputusan manual di atas berlaku."))
    print(f"\nDisimpan di {DIR_GRID}: rekap_penilaian.csv, rekap_gabungan.csv"
          + (", kesepakatan_penilai.csv" if len(sep) else "") + (", keputusan_manual.csv" if len(kep) else ""))


# ─────────────────────────────────────────────
# KURVA K PENUH (pelengkap eksplorasi)
# ─────────────────────────────────────────────
def kurva_k():
    """Silhouette & Davies-Bouldin untuk SETIAP k di K_RANGE (bukan hanya k* - 5, k*, k* + 5), di setting UMAP
    yang dipilih MODE eksplorasi untuk K-Means. Alasan: di run 16 Okt, 5 dari 6 model memilih k* + 5 (batas atas
    jendela), tanda k terbaik menurut silhouette/DB bisa berada di luar jendela."""
    f_p = DIR_GRID / "eksplorasi" / "_kunci" / "pilihan_per_model.csv"
    if not f_p.exists():
        raise SystemExit("pilihan_per_model.csv belum ada -> jalankan MODE 'eksplorasi' dulu.")
    pil = pd.read_csv(f_p)
    pil = pil[pil["metode"] == "kmeans"]
    d = DIR_GRID / "kurva_k"
    d.mkdir(parents=True, exist_ok=True)
    ktx = Konteks()
    ringkas, semua = [], []
    for _, p in pil.iterrows():
        kode = p["model"]
        nn, dim = [int(x[2:]) if x.startswith("nn") else int(x[1:]) for x in str(p["umap"]).split("-")]
        k_siku, k_pilih = int(p["k_siku"]), int(str(p["konfigurasi"]).split("=")[1])
        f = d / f"kurva_{kode}_nn{nn}_d{dim}_{ge.sidik_embedding(ktx.E(kode))[:8]}.csv"   # sidik: cache basi -> baru
        f_lama = d / f"kurva_{kode}_nn{nn}_d{dim}.csv"          # nama sebelum v3.0 (tanpa sidik) -> dipakai sekali
        if not f.exists() and f_lama.exists():
            shutil.move(str(f_lama), str(f))
        if f.exists():
            g = pd.read_csv(f)
        else:
            t0 = time.time()
            R = ktx.R(kode, nn, dim)
            E = ktx.E(kode)
            En = E / np.linalg.norm(E, axis=1, keepdims=True)
            rows = []
            for k in ge.K_RANGE:
                lab, _, inert = ge.label_klaster(R, dict(metode="kmeans", k=k))
                s_u, d_u = ge.skor_internal(R, lab, "euclidean")
                s_a, _ = ge.skor_internal(E, lab, "cosine")
                _, d_a = ge.skor_internal(En, lab, "euclidean")
                rows.append({"model": kode, "umap_nn": nn, "umap_dim": dim, "k": k, "inertia": inert,
                             "sil_umap": s_u, "db_umap": d_u, "sil_asli": s_a, "db_asli": d_a})
            g = pd.DataFrame(rows)
            g.to_csv(f, index=False, encoding="utf-8-sig")
            print(f"  {kode} nn{nn}-d{dim}: {len(g)} nilai k ({time.time() - t0:.0f} dtk)")
        g["komposit_asli"] = 0.5 * minmax(g["sil_asli"]) + 0.5 * (1 - minmax(g["db_asli"]))
        semua.append(g)
        jendela = (max(k_siku - ge.K_LANGKAH, ge.K_RANGE[0]), min(k_siku + ge.K_LANGKAH, ge.K_RANGE[-1]))

        def k_di(kol, maks=True):
            return int(g.loc[g[kol].idxmax() if maks else g[kol].idxmin(), "k"])

        k_sil, k_db, k_kom = k_di("sil_asli"), k_di("db_asli", maks=False), k_di("komposit_asli")
        ringkas.append({"model": kode, "umap": f"nn{nn}-d{dim}", "k_siku": k_siku,
                        "jendela": f"{jendela[0]}-{jendela[1]}", "k_pilihan_eksplorasi": k_pilih,
                        "k_silhouette_asli_maks": k_sil, "k_db_asli_min": k_db, "k_komposit_penuh": k_kom,
                        "komposit_di_luar_jendela": not (jendela[0] <= k_kom <= jendela[1]),
                        "k_silhouette_umap_maks": k_di("sil_umap"), "k_db_umap_min": k_di("db_umap", maks=False)})
        plot_kurva_k(kode, nn, dim, g, k_siku, k_pilih, k_kom, jendela)
    r = pd.DataFrame(ringkas)
    r.to_csv(d / "ringkasan_kurva_k.csv", index=False, encoding="utf-8-sig")
    pd.concat(semua, ignore_index=True).to_csv(d / "kurva_k_semua.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print("\nKURVA K PENUH (setting UMAP pilihan eksplorasi; k = "
          f"{ge.K_RANGE[0]}-{ge.K_RANGE[-1]}; komposit = 0,5 silhouette + 0,5 (1 - DB), ruang asli, min-max per model):")
    print(r.to_string(index=False))
    print("Cara baca: kalau k_komposit_penuh di luar jendela k* +/- 5, jendela lama memotong k terbaik.\n"
          "  k di ujung rentang (mis. 5 atau 60) = tidak ada puncak di dalam rentang; laporkan apa adanya.\n"
          f"Plot: {ge.DIR_PLOT}\\kurva_k_<model>.png | data: {d}")


def plot_kurva_k(kode, nn, dim, g, k_siku, k_pilih, k_kom, jendela):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a in ax:
        a.axvspan(jendela[0], jendela[1], color="0.9", label="jendela k* +/- 5")
        a.axvline(k_siku, ls="--", lw=1, color="0.4", label=f"k* elbow = {k_siku}")
        a.axvline(k_kom, ls=":", lw=1.5, color="C3", label=f"komposit terbaik = {k_kom}")
        a.set_xlabel("k")
    ax[0].plot(g["k"], g["inertia"], lw=1.3)
    ax[0].set_title("Inertia (elbow)")
    ax[1].plot(g["k"], g["sil_asli"], lw=1.3, label="ruang asli (cosine)")
    ax[1].plot(g["k"], g["sil_umap"], lw=1.0, alpha=0.7, label="ruang UMAP")
    ax[1].set_title("Silhouette (makin tinggi makin baik)")
    ax[2].plot(g["k"], g["db_asli"], lw=1.3, label="ruang asli")
    ax[2].plot(g["k"], g["db_umap"], lw=1.0, alpha=0.7, label="ruang UMAP")
    ax[2].set_title("Davies-Bouldin (makin rendah makin baik)")
    ax[1].legend(fontsize=7)
    ax[0].legend(fontsize=7)
    fig.suptitle(f"K-Means {kode} | UMAP nn={nn}, dim={dim} | pilihan lama (jendela) k={k_pilih}")
    fig.tight_layout()
    ge.DIR_PLOT.mkdir(parents=True, exist_ok=True)
    fig.savefig(ge.DIR_PLOT / f"kurva_k_{kode}.png", dpi=110)
    plt.close(fig)


def tulis_aturan_b(d, settings, configs, model: str = None):
    model = model or MODEL_TERPILIH
    f = d / "aturan_tahapB.txt"
    if f.exists():
        return
    asal = (f"\n   = setting {model} yang diuji seed di tahap A + ruang final lama nn{UMAP_FINAL_LAMA[0]} "
            f"d{UMAP_FINAL_LAMA[1]}.\n" if model == MODEL_TERPILIH else
            f"\n   = semua ruang grid tahap A (grid yang SAMA dengan SPECTER2; saran pembimbing 9 Nov 2026).\n")
    teks = (f"Aturan tahap B (menyetel konfigurasi HDBSCAN), ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil.\n\n"
            f"1. Embedding: {model}. Ruang UMAP ({len(settings)}): "
            + ", ".join(f"nn{a} d{b}" for a, b in settings) + asal +
            f"   Konfigurasi HDBSCAN ({len(configs)}): " + "; ".join(tm_mod.nama_cfg(c) for c in configs) + ".\n"
            f"2. Calon = lolos SYARAT (outlier <= {SYARAT['outlier_maks']}%, topik terbesar <= "
            f"{SYARAT['topik_terbesar_maks']}%, {SYARAT['topik_min']}-{SYARAT['topik_maks']} topik) di seed "
            f"{tm_mod.SEED} DAN di minimal {MIN_SEED_LOLOS} dari {1 + len(SEED_TAMBAHAN)} seed UMAP "
            f"({', '.join(map(str, [tm_mod.SEED] + list(SEED_TAMBAHAN)))}).\n"
            f"3. Stabilitas = AMI rata-rata label seed lain terhadap seed {tm_mod.SEED} (outlier ikut sebagai label).\n"
            f"   Daftar pendek = calon paling stabil untuk SETIAP min_cluster_size (eom dan leaf digabung). Ruang UMAP,\n"
            f"   min_samples, dan eom/leaf dipilih lewat stabilitas; granularitas (min_cluster_size) dipilih lewat isi\n"
            f"   topik, karena AMI cenderung lebih tinggi untuk solusi kasar.\n"
            f"4. Konfigurasi final dipilih peneliti dari daftar pendek lewat isi topik (file intip):\n"
            f"   a. tidak ada topik campuran besar (>= {BATAS_CAMPURAN_PCT:g}% korpus) yang menggabungkan bidang berbeda;\n"
            f"   b. tidak ada bidang yang jelas terpisah di calon lain tetapi di sini tergabung atau hilang;\n"
            f"   c. dari yang lolos a-b: AMI rata-rata tertinggi; selisih AMI < {TOL_AMI_B} dianggap sama -> yang topiknya\n"
            f"      lebih banyak (topik yang terlalu rinci masih bisa digabung saat pelabelan, topik campuran tidak bisa\n"
            f"      dipisah).\n"
            f"   Alasan ditulis di keputusan_tahapB.txt (bertanggal) sebelum tahap C.\n"
            f"5. C_v, NPMI, diversity, DBCV dilaporkan, TIDAK dipakai sebagai penentu (C_v bias ke topik sedikit; DBCV\n"
            f"   tidak setara antar-dimensi UMAP).\n"
            f"6. Acuan selalu ditampilkan walau tidak masuk daftar pendek: final lama (nn15 d5, mcs20 ms5) dan kandidat\n"
            f"   seleksi (nn10 d50, mcs10).\n")
    f.write_text(teks, encoding="utf-8")


def grid_tuning() -> list:
    cfgs = []
    for sel in SELEKSI_B:
        for mcs in MCS_B:
            for ms in MS_B:
                if ms is not None and ms == mcs:          # sama dgn bawaan (min_samples = min_cluster_size)
                    continue
                c = dict(metode="hdbscan", min_cluster_size=mcs, min_samples=ms)
                if sel == "leaf":
                    c["seleksi"] = "leaf"                  # eom tanpa kunci 'seleksi' -> nama sama dgn run lama
                cfgs.append(c)
    return cfgs


def tulis_tambahan_b(d, configs):
    """Grid diperluas setelah aturan_tahapB.txt ditulis -> catat sekali, bertanggal, SEBELUM hasil grid baru keluar."""
    f = d / "aturan_tahapB_tambahan.txt"
    if f.exists() or not (d / "aturan_tahapB.txt").exists():
        return
    teks = (f"TAMBAHAN aturan tahap B, ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil grid yang diperluas keluar\n"
            f"dan SEBELUM keputusan tahap B ditulis. Butir 2-6 aturan_tahapB.txt tetap berlaku.\n\n"
            f"Alasan: grid awal (13 konfigurasi) bukan kombinasi penuh parameter HDBSCAN yang menentukan hasil; antara lain\n"
            f"metode leaf hanya diuji dengan min_samples bawaan. Perluasan didorong cakupan parameter, bukan hasil.\n\n"
            f"1'. Grid HDBSCAN ({len(configs)} konfigurasi) = kombinasi penuh min_cluster_size {list(MCS_B)} x min_samples "
            f"{[str(x) for x in MS_B]}\n"
            f"    x metode seleksi {list(SELEKSI_B)}; min_samples = min_cluster_size dilewati (sama dgn bawaan). Ruang UMAP sama.\n"
            f"7. Parameter HDBSCAN lain tetap, dengan alasan: metric euclidean (klaster dibentuk di peta UMAP; jarak cosine\n"
            f"   sudah dipakai UMAP saat mencari tetangga; susunan bawaan BERTopic); alpha 1, allow_single_cluster False,\n"
            f"   max_cluster_size 0 (bawaan; topik banyak dan tanpa batas ukuran yang dibutuhkan); algorithm, leaf_size,\n"
            f"   approx_min_span_tree, core_dist_n_jobs, prediction_data hanya memengaruhi kecepatan/fitur, bukan klaster.\n"
            f"8. cluster_selection_epsilon diuji sebagai sensitivitas pada daftar pendek: epsilon {list(EPSILON_UJI)}\n"
            f"   (seed {tm_mod.SEED}; jumlah topik, outlier, AMI terhadap epsilon 0). Tidak dipakai memilih kecuali\n"
            f"   peneliti mencatat alasannya di keputusan_tahapB.txt.\n")
    f.write_text(teks, encoding="utf-8")
    print(f"[i] Grid tahap B diperluas -> tambahan aturan dicatat: {f}")


def uji_epsilon(ktx: Konteks, d, pendek: pd.DataFrame, model: str = None) -> pd.DataFrame:
    """Sensitivitas cluster_selection_epsilon pada daftar pendek (seed utama, label saja)."""
    from hdbscan import HDBSCAN
    rows = []
    for _, r in pendek.iterrows():
        cfg = cfg_dari(r.to_dict() | {"metode": "hdbscan"})
        R = ktx.R(model or MODEL_TERPILIH, int(r["umap_nn"]), int(r["umap_dim"]))
        lab0 = None
        for eps in EPSILON_UJI:
            lab = HDBSCAN(min_cluster_size=cfg["min_cluster_size"], min_samples=cfg.get("min_samples"),
                          metric="euclidean", cluster_selection_method=cfg.get("seleksi", "eom"),
                          cluster_selection_epsilon=float(eps)).fit_predict(R)
            lab0 = lab if lab0 is None else lab0
            rows.append({"nama": r["nama"], "epsilon": eps, **_info_label(lab),
                         "ami_thd_eps0": round(float(adjusted_mutual_info_score(lab0, lab)), 4),
                         "lolos": bool(lolos(pd.DataFrame([_info_label(lab)])).iloc[0])})
    e = pd.DataFrame(rows)
    e.to_csv(d / "tahapB_epsilon.csv", index=False, encoding="utf-8-sig")
    return e


def _info_label(lab) -> dict:
    ada = lab != -1
    ukuran = pd.Series(lab[ada]).value_counts()
    return {"n_topik": int(ukuran.size), "outlier_pct": round(100 * (1 - ada.mean()), 1),
            "topik_terbesar_pct": round(100 * ukuran.max() / len(lab), 1) if ukuran.size else np.nan}


def _nama_b(nn, dim, cfg) -> str:
    return f"nn{nn}_d{dim}_" + re.sub(r"[^A-Za-z0-9]+", "_", tm_mod.nama_cfg(cfg)).strip("_")


def _jaga_sidik_b(ktx: Konteks, d, model: str = None):
    model = model or MODEL_TERPILIH
    f = d / "sidik.json"
    sekarang = {"n_dokumen": int(len(ktx.docs)), "model": model,
                "sidik": ge.sidik_embedding(ktx.E(model))}
    if f.exists() and json.loads(f.read_text(encoding="utf-8")) != sekarang:
        tujuan = d / "_arsip" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_sidik_berubah")
        tujuan.mkdir(parents=True, exist_ok=True)
        for p in list(d.glob("tahapB_*.csv")) + [d / "_label", d / "intip", f]:
            if p.exists():
                shutil.move(str(p), str(tujuan / p.name))
        print(f"[!] Embedding/korpus berubah -> hasil tahap B lama dipindah ke {tujuan}; dihitung ulang.")
    f.write_text(json.dumps(sekarang, indent=2), encoding="utf-8")


def tulis_tambahan_umap_b(d, settings_baru, n_lama):
    """Ruang UMAP tahap B diperluas SETELAH keputusan tahap B -> aturan dicatat sekali, bertanggal, sebelum hasil."""
    f = d / "aturan_tahapB_tambahan2.txt"
    if f.exists() or not settings_baru:
        return
    nn, dim, cfg = PILIHAN_B
    teks = (f"TAMBAHAN 2 aturan tahap B, ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil ruang UMAP tambahan keluar.\n"
            f"Butir 2-8 aturan_tahapB.txt dan aturan_tahapB_tambahan.txt tetap berlaku.\n\n"
            f"Alasan: tahap B awal hanya memakai {n_lama} ruang UMAP (setting yang diuji seed di tahap A + ruang final lama).\n"
            f"Perluasan ke semua {n_lama + len(settings_baru)} ruang grid tahap A dilakukan untuk cakupan, bukan karena hasil.\n\n"
            f"1''. Ruang UMAP tambahan ({len(settings_baru)}): " + ", ".join(f"nn{a} d{b}" for a, b in settings_baru) + ".\n"
            f"     Grid HDBSCAN sama. Hasil {n_lama} ruang lama tidak dihitung ulang.\n"
            f"9. Pilihan tahap B sebelum perluasan = nn{nn} d{dim} {tm_mod.nama_cfg(cfg)} (keputusan_tahapB.txt).\n"
            f"   Pilihan ini DIPERTAHANKAN, kecuali ada konfigurasi dengan min_cluster_size yang sama di ruang UMAP lain\n"
            f"   yang (a) menjadi calon (lolos SYARAT di seed {tm_mod.SEED} dan >= {MIN_SEED_LOLOS} seed), (b) AMI rata-ratanya\n"
            f"   >= AMI pilihan + {TOL_AMI_B}, dan (c) lolos pemeriksaan isi topik butir 4a-4b dibanding pilihan.\n"
            f"   Daftar pendek ukuran topik lain (15, 20, 30, 40) boleh berubah; bila ada yang menjadi lebih baik daripada\n"
            f"   pilihan menurut butir 4, alasannya ditulis di keputusan_tahapB.txt (tambahan bertanggal).\n")
    f.write_text(teks, encoding="utf-8")
    print(f"[i] Ruang UMAP tahap B diperluas -> tambahan aturan dicatat: {f}")


def banding_pilihan_b(hasil: pd.DataFrame, cetak: bool = True):
    """Pilihan tahap B vs calon terbaik dengan min_cluster_size sama di ruang UMAP mana pun (aturan butir 9)."""
    nn, dim, cfg = PILIHAN_B
    nama = _nama_b(nn, dim, cfg)
    if nama not in set(hasil["nama"]):
        if cetak:
            print(f"\n[!] Pilihan tahap B ({nama}) tidak ada di hasil -> perbandingan butir 9 dilewati.")
        return None
    p = hasil[hasil["nama"] == nama].iloc[0]
    sama = hasil[hasil["calon"] & (hasil["min_cluster_size"] == cfg["min_cluster_size"])].sort_values(
        "ami_rata2", ascending=False)
    lebih = sama[(sama["nama"] != nama) & (sama["ami_rata2"] >= p["ami_rata2"] + TOL_AMI_B)]
    if not cetak:
        return lebih
    kol = ["nama", "n_topik", "outlier_pct", "topik_terbesar_pct", "ami_rata2", "n_seed_lolos", "n_topik_min",
           "n_topik_maks", "c_v", "c_npmi"]
    print("\n" + "=" * 100 + f"\nBUTIR 9: pilihan tahap B vs calon lain dengan min_cluster_size {cfg['min_cluster_size']} "
          f"(5 teratas)\n" + "=" * 100)
    print(f"Pilihan: {nama} | AMI {p['ami_rata2']} | calon: {bool(p['calon'])}")
    print(sama[kol].head(5).to_string(index=False))
    if lebih.empty:
        print(f"-> Tidak ada yang AMI-nya >= pilihan + {TOL_AMI_B}. PILIHAN TAHAP B TETAP.")
    else:
        print(f"-> {len(lebih)} konfigurasi AMI-nya >= pilihan + {TOL_AMI_B}: " + ", ".join(lebih["nama"].head(3))
              + ".\n   Periksa isi topiknya (file intip) dibanding pilihan dengan aturan 4a-4b sebelum memutuskan.")
    return lebih


def dir_tuning(model: str):
    return DIR_GRID / ("tuning" if model == MODEL_TERPILIH else f"tuning_{model}")


def tuning(model: str = None):
    """Tahap B: semua konfigurasi HDBSCAN x ruang UMAP untuk satu embedding -> uji 5 seed -> daftar pendek
    berdasarkan stabilitas -> file intip (aturan_tahapB.txt). model None = MODEL_TERPILIH (folder tuning/);
    model lain (v3.7) -> folder tuning_<model>/, semua 20 ruang UMAP, tanpa acuan/butir 9 khusus SPECTER2."""
    model = model or MODEL_TERPILIH
    utama = model == MODEL_TERPILIH
    d = dir_tuning(model)
    dir_lab = d / "_label"
    dir_lab.mkdir(parents=True, exist_ok=True)
    f_st = DIR_GRID / "seleksi" / "tahapA_stabilitas.csv"
    if not f_st.exists():
        raise SystemExit("seleksi/tahapA_stabilitas.csv belum ada -> jalankan MODE 'seleksi' dulu.")
    st = pd.read_csv(f_st)
    settings = [(int(a), int(b)) for a, b in st.loc[st["model"] == model, ["umap_nn", "umap_dim"]].values]
    settings = list(dict.fromkeys(settings + [UMAP_FINAL_LAMA]))
    configs = grid_tuning()
    d.mkdir(parents=True, exist_ok=True)
    aturan_lama = (d / "aturan_tahapB.txt").exists()       # ditulis run sebelumnya dgn grid 13 konfigurasi
    semua = [(nn, dim) for nn in ge.UMAP_NN for dim in ge.UMAP_DIM]
    if not utama:                                           # embedding lain: langsung semua 20 ruang UMAP
        settings = list(dict.fromkeys(settings + semua))
    tulis_aturan_b(d, settings, configs, model)
    if aturan_lama and utama:
        tulis_tambahan_b(d, configs)
    if UMAP_B_PENUH and utama:                               # v3.6: semua 20 ruang grid tahap A
        baru = [s_ for s_ in semua if s_ not in settings]
        if aturan_lama:
            tulis_tambahan_umap_b(d, baru, len(settings))
        settings = list(dict.fromkeys(settings + semua))
    ktx = Konteks()
    _jaga_sidik_b(ktx, d, model)
    acuan = {_nama_b(nn, dim, c) for nn, dim, c in ACUAN_B} if utama else set()

    # B1: seed utama, metrik lengkap
    f1 = d / "tahapB_semua.csv"
    rows = pd.read_csv(f1).to_dict("records") if f1.exists() else []
    sudah = {r["nama"] for r in rows}
    n_run = len(settings) * len(configs)
    print(f"\nTAHAP B1: {model} | {len(settings)} ruang UMAP x {len(configs)} konfigurasi = {n_run} run "
          f"(seed {tm_mod.SEED}); sudah ada {len(sudah)}")
    for nn, dim in settings:
        for cfg in configs:
            nama = _nama_b(nn, dim, cfg)
            if nama in sudah and (dir_lab / f"{nama}_s{tm_mod.SEED}.npy").exists():
                continue
            t0 = time.time()
            _, topics, m = jalankan(ktx, model, nn, dim, cfg)
            np.save(dir_lab / f"{nama}_s{tm_mod.SEED}.npy", topics)
            rows = [r for r in rows if r["nama"] != nama]
            rows.append({"nama": nama, "umap_nn": nn, "umap_dim": dim, "konfigurasi": tm_mod.nama_cfg(cfg),
                         "min_cluster_size": cfg["min_cluster_size"], "min_samples": cfg.get("min_samples"),
                         "seleksi": cfg.get("seleksi", "eom"), "acuan": nama in acuan, **baris_metrik(m)})
            pd.DataFrame(rows).to_csv(f1, index=False, encoding="utf-8-sig")
            print(f"  nn={nn:>2} d={dim:>2} {tm_mod.nama_cfg(cfg):30s} topik={m['n_topik']:>3} "
                  f"outlier={m['outlier_pct']:>5}% terbesar={m['topik_terbesar_pct']:>5}% c_v={m['c_v']} "
                  f"({time.time() - t0:.0f} dtk)")
    a = pd.DataFrame(rows)
    a["lolos_seed42"] = lolos(a)

    # B2: seed lain, label saja (HDBSCAN di ruang UMAP seed itu; partisi sama dengan BERTopic)
    f2 = d / "tahapB_seed.csv"
    srows = pd.read_csv(f2).to_dict("records") if f2.exists() else []
    s_sudah = {(r["nama"], int(r["seed"])) for r in srows}
    uji = a[a["lolos_seed42"] | a["nama"].isin(acuan)]
    print(f"\nTAHAP B2: {len(uji)} konfigurasi (lolos SYARAT di seed {tm_mod.SEED} + acuan) x "
          f"{len(SEED_TAMBAHAN)} seed lain (label saja)")
    stab = []
    for _, r in uji.iterrows():
        cfg = cfg_dari(r.to_dict() | {"metode": "hdbscan"})
        nn, dim, nama = int(r["umap_nn"]), int(r["umap_dim"]), r["nama"]
        lab = {tm_mod.SEED: np.load(dir_lab / f"{nama}_s{tm_mod.SEED}.npy")}
        for sd in SEED_TAMBAHAN:
            f_l = dir_lab / f"{nama}_s{sd}.npy"
            if f_l.exists() and (nama, sd) in s_sudah:
                lab[sd] = np.load(f_l)
                continue
            R = ktx.R(model, nn, dim, sd)
            lab[sd] = tm_mod.buat_klaster(cfg).fit_predict(R)
            np.save(f_l, lab[sd])
            srows = [x for x in srows if not (x["nama"] == nama and int(x["seed"]) == sd)]
            srows.append({"nama": nama, "seed": sd, **_info_label(lab[sd])})
            pd.DataFrame(srows).to_csv(f2, index=False, encoding="utf-8-sig")
        ref = lab[tm_mod.SEED]
        top0 = ce.himpunan(ref)
        ami, muncul, info = [], [], [_info_label(ref)]
        for sd in SEED_TAMBAHAN:
            ami.append(adjusted_mutual_info_score(ref, lab[sd]))
            tv = ce.himpunan(lab[sd])
            muncul.append(np.mean([ce.jaccard_terbaik(A, tv) >= JACCARD_STABIL for A in top0.values()])
                          if top0 else 0.0)
            info.append(_info_label(lab[sd]))
        inf = pd.DataFrame(info)
        stab.append({"nama": nama, "ami_rata2": round(float(np.mean(ami)), 4), "ami_min": round(float(np.min(ami)), 4),
                     "pct_topik_muncul_ulang": round(100 * float(np.mean(muncul)), 1),
                     "n_seed_lolos": int(lolos(inf).sum()),
                     "n_topik_min": int(inf["n_topik"].min()), "n_topik_maks": int(inf["n_topik"].max()),
                     "outlier_pct_rata2": round(float(inf["outlier_pct"].mean()), 1)})
    hasil = a.merge(pd.DataFrame(stab), on="nama", how="left")
    hasil["calon"] = hasil["lolos_seed42"] & (hasil["n_seed_lolos"] >= min(MIN_SEED_LOLOS, 1 + len(SEED_TAMBAHAN)))
    calon = hasil[hasil["calon"]].sort_values("ami_rata2", ascending=False)
    if calon.empty:
        raise SystemExit("Tidak ada konfigurasi yang lolos SYARAT di cukup banyak seed. Periksa tahapB_semua.csv.")
    pendek = calon.sort_values(["min_cluster_size", "ami_rata2"], ascending=[True, False]) \
        .groupby("min_cluster_size", as_index=False).head(1)
    hasil["daftar_pendek"] = hasil["nama"].isin(pendek["nama"])
    hasil = hasil.sort_values(["daftar_pendek", "calon", "ami_rata2"], ascending=False)
    hasil.to_csv(d / "tahapB_stabilitas.csv", index=False, encoding="utf-8-sig")

    # file intip: daftar pendek + acuan (terbuka, urut ukuran topik; bukan penilaian buta)
    lama = list((d / "intip").glob("intip_*.csv")) if (d / "intip").exists() else []
    if lama:                                    # file intip run sebelumnya dipindah (tidak dihapus) supaya tidak tercampur
        tujuan = d / "_arsip" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_intip_lama")
        tujuan.mkdir(parents=True, exist_ok=True)
        for f_ in lama:
            shutil.move(str(f_), str(tujuan / f_.name))
        print(f"[i] {len(lama)} file intip lama dipindah ke {tujuan}")
    (d / "intip").mkdir(exist_ok=True)
    perlu = set()
    if UMAP_B_PENUH and utama:                               # butir 9: pilihan + penantangnya ikut dibuat intip
        lebih = banding_pilihan_b(hasil, cetak=False)
        perlu = {_nama_b(*PILIHAN_B)} | (set(lebih["nama"].head(3)) if lebih is not None else set())
    tampil = hasil[hasil["daftar_pendek"] | hasil["acuan"] | hasil["nama"].isin(perlu)]
    ringkas = []
    for _, r in tampil.iterrows():
        cfg = cfg_dari(r.to_dict() | {"metode": "hdbscan"})
        tm, topics, m = jalankan(ktx, model, int(r["umap_nn"]), int(r["umap_dim"]), cfg)
        t = intip(ktx, model, tm, topics).drop(columns=["nilai", "catatan"])
        t.insert(2, "pct_korpus", (100 * t["jumlah"] / len(topics)).round(1))
        t = t.sort_values("jumlah", ascending=False)
        t.to_csv(d / "intip" / f"intip_{r['nama']}.csv", index=False, encoding="utf-8-sig")
        besar = t[t["pct_korpus"] >= BATAS_CAMPURAN_PCT]
        ringkas.append({"nama": r["nama"], "peran": ("daftar pendek" if r["daftar_pendek"] else "")
                        + (" + acuan" if r["acuan"] else "") if r["daftar_pendek"] else
                        ("acuan" if r["acuan"] else "pilihan/penantang butir 9"),
                        "n_topik": m["n_topik"], "outlier_pct": m["outlier_pct"],
                        f"topik_>={BATAS_CAMPURAN_PCT:g}%": len(besar), "ami_rata2": r["ami_rata2"],
                        "c_v": m["c_v"], "c_npmi": m["c_npmi"]})
        print(f"\n--- {r['nama']} ({ringkas[-1]['peran']}): {m['n_topik']} topik, outlier {m['outlier_pct']}%, "
              f"AMI {r['ami_rata2']} | topik >= {BATAS_CAMPURAN_PCT:g}% korpus:")
        for _, b in besar.iterrows():
            print(f"    T{b['topik']:>3} {b['pct_korpus']:>4}% | {str(b['kata_kunci'])[:90]}")
    pd.DataFrame(ringkas).to_csv(d / "tahapB_daftar_pendek.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    kol = ["nama", "n_topik", "outlier_pct", "topik_terbesar_pct", "ami_rata2", "ami_min", "pct_topik_muncul_ulang",
           "n_seed_lolos", "n_topik_min", "n_topik_maks", "c_v", "c_npmi", "dbcv", "acuan", "daftar_pendek"]
    print("\n" + "=" * 100 + f"\nTAHAP B: calon (lolos SYARAT di seed {tm_mod.SEED} dan >= {MIN_SEED_LOLOS} seed), urut AMI\n"
          + "=" * 100)
    cal = hasil[hasil["calon"]].sort_values("ami_rata2", ascending=False)
    print(cal[kol].head(30).to_string(index=False))
    if len(cal) > 30:
        print(f"... {len(cal) - 30} calon lain di tahapB_stabilitas.csv")
    print(f"\nRingkas: {len(hasil)} konfigurasi dijalankan | lolos SYARAT seed {tm_mod.SEED}: "
          f"{int(hasil['lolos_seed42'].sum())} | calon (stabil SYARAT antar-seed): {int(hasil['calon'].sum())}")
    print("Calon per metode seleksi: " + ", ".join(f"{k} {v}" for k, v in cal["seleksi"].value_counts().items()))
    print("\nDAFTAR PENDEK (paling stabil per min_cluster_size):")
    print(hasil[hasil["daftar_pendek"]].sort_values("min_cluster_size")[kol].to_string(index=False))
    eps = uji_epsilon(ktx, d, hasil[hasil["daftar_pendek"]], model)
    print("\nSENSITIVITAS cluster_selection_epsilon (seed 42; AMI terhadap epsilon 0):")
    print(eps.pivot_table(index="nama", columns="epsilon", values=["n_topik", "outlier_pct", "ami_thd_eps0"],
                          aggfunc="first").round(3).to_string())
    tidak = hasil[~hasil["calon"] & hasil["acuan"]]
    if len(tidak):
        print("\nAcuan yang TIDAK lolos jadi calon:")
        print(tidak[kol].to_string(index=False))
    if UMAP_B_PENUH and utama:
        banding_pilihan_b(hasil)
    print(f"\nDaftar pendek: {', '.join(pendek['nama'])}")
    print(f"File intip (daftar pendek + acuan): {d / 'intip'}")
    print("Langkah berikut: kalau tuning SPECTER2 dan E5 sudah ada ->  python analisis_embedding.py dosen")


# ─────────────────────────────────────────────
# MODE DIMENSI (v3.5)
# ─────────────────────────────────────────────
def tulis_aturan_dimensi(d):
    f = d / "aturan_dimensi.txt"
    if f.exists():
        return
    n_min = min(MIN_SEED_LOLOS, 1 + len(SEED_TAMBAHAN))
    teks = (f"Aturan uji dimensi UMAP, ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil keluar.\n\n"
            f"Latar: grid tahap B berhenti di {DIM_ACUAN} dimensi dan konfigurasi terpilih jatuh tepat di batas itu.\n"
            f"1. Konfigurasi tetap: {MODEL_TERPILIH}, UMAP nn{NN_DIM}, {tm_mod.nama_cfg(KONFIG_DIM)} (keputusan tahap B).\n"
            f"   Dimensi diuji: {', '.join(map(str, DIM_UJI))}; seed {tm_mod.SEED} + {', '.join(map(str, SEED_TAMBAHAN))}.\n"
            f"2. Ukuran sama dengan tahap B: SYARAT (outlier <= {SYARAT['outlier_maks']:g}%, topik terbesar <= "
            f"{SYARAT['topik_terbesar_maks']:g}%, {SYARAT['topik_min']}-{SYARAT['topik_maks']} topik) dan stabilitas = AMI\n"
            f"   rata-rata label seed lain terhadap seed {tm_mod.SEED}.\n"
            f"3. Tetap {DIM_ACUAN} dimensi, KECUALI ada dimensi lain yang lolos SYARAT di seed {tm_mod.SEED} dan di >= {n_min}\n"
            f"   seed, DAN AMI rata-ratanya >= AMI {DIM_ACUAN} dimensi + {TOL_AMI_B}. Kalau ada, dimensi itu baru KANDIDAT:\n"
            f"   peneliti memeriksa isi topiknya (file intip) dengan aturan 4a-4b tahap B sebelum memutuskan pindah.\n"
            f"   Kalau beberapa dimensi memenuhi, yang diperiksa lebih dulu = AMI tertinggi.\n"
            f"4. C_v, NPMI, diversity dilaporkan, tidak menentukan (sama dengan tahap B).\n"
            f"5. Pemeriksaan tambahan: approx_min_span_tree (HDBSCAN boleh memakai pohon pendekatan, bawaan True) dibandingkan\n"
            f"   dengan perhitungan persis (False) di {DIM_ACUAN} dimensi seed {tm_mod.SEED}; AMI >= 0,99 = hasil sama.\n")
    f.write_text(teks, encoding="utf-8")
    print(f"Aturan ditulis: {f}")


def uji_dimensi():
    d = DIR_GRID / "tuning" / "dimensi"
    d.mkdir(parents=True, exist_ok=True)
    if getattr(tm_mod, "FINAL", None) != KONFIG_DIM:
        print(f"[!] FINAL di topic_modeling.py ({getattr(tm_mod, 'FINAL', None)}) beda dengan KONFIG_DIM {KONFIG_DIM}. "
              f"Pastikan topic_modeling.py versi terbaru (3 Nov) sudah dipakai.")
    tulis_aturan_dimensi(d)
    ktx = Konteks()
    n_min = min(MIN_SEED_LOLOS, 1 + len(SEED_TAMBAHAN))
    rows, simpan = [], {}
    print(f"\nUJI DIMENSI: {MODEL_TERPILIH} nn{NN_DIM} {tm_mod.nama_cfg(KONFIG_DIM)} | dimensi {DIM_UJI} x "
          f"{1 + len(SEED_TAMBAHAN)} seed")
    for dim in DIM_UJI:
        t0 = time.time()
        tm, topics, m = jalankan(ktx, MODEL_TERPILIH, NN_DIM, dim, KONFIG_DIM)
        ref = np.asarray(topics)
        top0 = ce.himpunan(ref)
        info, ami, muncul = [_info_label(ref)], [], []
        for sd in SEED_TAMBAHAN:
            lab = np.asarray(tm_mod.buat_klaster(KONFIG_DIM).fit_predict(ktx.R(MODEL_TERPILIH, NN_DIM, dim, sd)))
            ami.append(adjusted_mutual_info_score(ref, lab))
            tv = ce.himpunan(lab)
            muncul.append(np.mean([ce.jaccard_terbaik(A, tv) >= JACCARD_STABIL for A in top0.values()]) if top0 else 0.0)
            info.append(_info_label(lab))
        inf = pd.DataFrame(info)
        rows.append({"umap_dim": dim, "n_topik": m["n_topik"], "outlier_pct": m["outlier_pct"],
                     "topik_terbesar_pct": m["topik_terbesar_pct"], "lolos_seed42": bool(lolos(inf.iloc[[0]]).iloc[0]),
                     "n_seed_lolos": int(lolos(inf).sum()), "ami_rata2": round(float(np.mean(ami)), 4),
                     "ami_min": round(float(np.min(ami)), 4),
                     "pct_topik_muncul_ulang": round(100 * float(np.mean(muncul)), 1),
                     "n_topik_min": int(inf["n_topik"].min()), "n_topik_maks": int(inf["n_topik"].max()),
                     "c_v": m["c_v"], "c_npmi": m["c_npmi"], "diversity": m["diversity"],
                     "detik": round(time.time() - t0)})
        simpan[dim] = (tm, ref)
        r = rows[-1]
        print(f"  d={dim:>3}: {r['n_topik']} topik ({r['n_topik_min']}-{r['n_topik_maks']} antar-seed), outlier "
              f"{r['outlier_pct']}%, AMI {r['ami_rata2']}, lolos SYARAT {r['n_seed_lolos']}/{1 + len(SEED_TAMBAHAN)} seed "
              f"({r['detik']} dtk)")
    t = pd.DataFrame(rows)
    t.to_csv(d / "dimensi.csv", index=False, encoding="utf-8-sig")

    acuan = t[t["umap_dim"] == DIM_ACUAN].iloc[0]
    t["kandidat_pindah"] = ((t["umap_dim"] != DIM_ACUAN) & t["lolos_seed42"] & (t["n_seed_lolos"] >= n_min)
                            & (t["ami_rata2"] >= acuan["ami_rata2"] + TOL_AMI_B))
    t.to_csv(d / "dimensi.csv", index=False, encoding="utf-8-sig")
    kand = t[t["kandidat_pindah"]].sort_values("ami_rata2", ascending=False)
    for dim in [DIM_ACUAN] + kand["umap_dim"].astype(int).tolist():      # file intip hanya kalau perlu dibandingkan
        if kand.empty:
            break
        tm, ref = simpan[dim]
        x = intip(ktx, MODEL_TERPILIH, tm, ref).drop(columns=["nilai", "catatan"])
        x.insert(2, "pct_korpus", (100 * x["jumlah"] / len(ref)).round(1))
        x.sort_values("jumlah", ascending=False).to_csv(d / f"intip_d{dim}.csv", index=False, encoding="utf-8-sig")

    # pemeriksaan tambahan: perhitungan pendekatan vs persis
    R = ktx.R(MODEL_TERPILIH, NN_DIM, DIM_ACUAN)
    h_bawaan = tm_mod.buat_klaster(KONFIG_DIM)
    h_persis = tm_mod.buat_klaster(KONFIG_DIM)
    h_persis.approx_min_span_tree = False
    l1, l2 = np.asarray(h_bawaan.fit_predict(R)), np.asarray(h_persis.fit_predict(R))
    ami_apx = adjusted_mutual_info_score(l1, l2)
    apx = {"approx_min_span_tree": [True, False], "n_topik": [len(set(l1) - {-1}), len(set(l2) - {-1})],
           "outlier_pct": [round(100 * float((l1 == -1).mean()), 1), round(100 * float((l2 == -1).mean()), 1)]}
    pd.DataFrame(apx).assign(ami_antar=round(ami_apx, 4)).to_csv(d / "cek_approx_mst.csv", index=False,
                                                                 encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 100 + f"\nHASIL UJI DIMENSI (acuan {DIM_ACUAN} d; pindah hanya kalau AMI >= acuan + {TOL_AMI_B} "
          f"dan lolos SYARAT)\n" + "=" * 100)
    print(t.drop(columns=["detik"]).to_string(index=False))
    if kand.empty:
        print(f"\n-> Tidak ada dimensi yang memenuhi aturan. TETAP {DIM_ACUAN} dimensi.")
    else:
        print(f"\n-> KANDIDAT: {', '.join(f'{int(x)} d' for x in kand['umap_dim'])}. Periksa isi topik: "
              f"{d}\\intip_d<dim>.csv dibanding intip_d{DIM_ACUAN}.csv (aturan 4a-4b tahap B). Belum otomatis pindah.")
    print(f"\nCEK approx_min_span_tree ({DIM_ACUAN} d, seed {tm_mod.SEED}): bawaan {apx['n_topik'][0]} topik / "
          f"persis {apx['n_topik'][1]} topik, AMI antar keduanya {ami_apx:.4f} -> "
          + ("hasil SAMA (perbedaan pendekatan bisa diabaikan)." if ami_apx >= 0.99 else
             "hasil BERBEDA -> laporkan; pertimbangkan approx_min_span_tree=False."))
    print(f"\nDisimpan di {d}: aturan_dimensi.txt, dimensi.csv, cek_approx_mst.csv")


# ─────────────────────────────────────────────
# MODE DOSEN (v3.7): DBCV di ruang embedding asli
# ─────────────────────────────────────────────
def jarak_cosine(E: np.ndarray) -> np.ndarray:
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    D = 1.0 - En @ En.T
    np.fill_diagonal(D, 0.0)
    return np.clip(D, 0.0, 2.0).astype(np.float32)        # float32: hemat memori (N x N)


def dbcv_matriks(D: np.ndarray, lab: np.ndarray, dim: int) -> float:
    """DBCV (Moulavi dkk., 2014) dari matriks jarak penuh. Jarak inti 'all-points' dihitung di ruang log supaya
    tidak overflow walau dim besar (768). Outlier (-1) tidak masuk klaster tetapi ikut di penyebut (|C|/N)."""
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.special import logsumexp
    lab = np.asarray(lab)
    ids = [t for t in sorted(set(lab)) if t != -1]
    if len(ids) < 2:
        return np.nan
    eps = 1e-12
    core = np.zeros(len(lab))
    internal, dsc = {}, {}
    for t in ids:
        idx = np.where(lab == t)[0]
        Dc = np.maximum(D[np.ix_(idx, idx)], eps)
        n = len(idx)
        if n < 2:
            return np.nan
        logs = -dim * np.log(Dc)
        np.fill_diagonal(logs, -np.inf)
        core_t = np.exp(-(logsumexp(logs, axis=1) - np.log(n - 1)) / dim)
        core[idx] = core_t
        mrd = np.maximum(np.maximum(core_t[:, None], core_t[None, :]), Dc)
        np.fill_diagonal(mrd, 0.0)
        mst = minimum_spanning_tree(mrd + eps * (mrd == 0) * (1 - np.eye(n))).toarray()
        mst = np.maximum(mst, mst.T)
        deg = (mst > 0).sum(axis=1)
        inti = np.where(deg > 1)[0]
        if len(inti) == 0:
            inti = np.arange(n)
        sub = mst[np.ix_(inti, inti)]
        dsc[t] = float(sub.max()) if (sub > 0).any() else float(mst.max())
        internal[t] = idx[inti]
    semua = np.concatenate([internal[t] for t in ids])
    M = np.maximum(np.maximum(core[semua][:, None], core[semua][None, :]), D[np.ix_(semua, semua)])
    batas = np.r_[0, np.cumsum([len(internal[t]) for t in ids])]
    skor = 0.0
    for k, t in enumerate(ids):
        baris = M[batas[k]:batas[k + 1]].min(axis=0)
        sep = np.minimum.reduceat(baris, batas[:-1])
        sep = np.delete(sep, k).min()
        vc = (sep - dsc[t]) / max(sep, dsc[t])
        skor += (lab == t).sum() / len(lab) * vc
    return round(float(skor), 4)


def tulis_aturan_dosen(d):
    f = d / "aturan_dosen.txt"
    if f.exists():
        return
    teks = (f"Aturan seleksi saran pembimbing (9 Nov 2026), ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM DBCV ruang asli "
            f"dihitung.\n\n"
            f"1. Embedding: {', '.join(MODEL_DOSEN)} (satu khusus ilmiah, satu umum). Untuk tiap embedding dipakai grid\n"
            f"   tahap B yang sama (20 ruang UMAP x {len(grid_tuning())} konfigurasi HDBSCAN, 5 seed).\n"
            f"2. Calon = lolos SYARAT (outlier <= {SYARAT['outlier_maks']:g}%, topik terbesar <= "
            f"{SYARAT['topik_terbesar_maks']:g}%, {SYARAT['topik_min']}-{SYARAT['topik_maks']} topik) di seed "
            f"{tm_mod.SEED} dan di >= {MIN_SEED_LOLOS} dari 5 seed.\n"
            f"3. Peringkat = DBCV label seed {tm_mod.SEED} yang dihitung di ruang EMBEDDING ASLI (jarak cosine, semua dimensi),\n"
            f"   bukan di ruang UMAP, sehingga sebanding antar-ruang UMAP dalam satu embedding. DBCV tidak dibandingkan\n"
            f"   antar-embedding (ruang aslinya berbeda).\n"
            f"4. Kandidat = {N_KANDIDAT_DOSEN} DBCV tertinggi per embedding. Calon yang labelnya hampir sama dengan kandidat\n"
            f"   yang sudah terpilih (AMI >= {AMI_DUPLIKAT}) dilewati, diganti calon berikutnya.\n"
            f"5. Kandidat dibandingkan lewat isi topik (file intip): topik campuran besar (>= {BATAS_CAMPURAN_PCT:g}% korpus),\n"
            f"   bidang yang tergabung/terpisah, topik yang tidak bisa diberi nama. AMI, C_v, NPMI, DBCV ruang UMAP\n"
            f"   ditampilkan sebagai pendamping, tidak menentukan.\n"
            f"   Seri isi: antar-embedding -> SPECTER2 (aturan tahap A); dalam satu embedding -> dimensi UMAP lebih kecil\n"
            f"   (lebih sederhana, dan jarak euclidean HDBSCAN lebih bermakna di dimensi rendah).\n"
            f"6. Konfigurasi final tahap B sebelumnya (SPECTER2 nn15 d50 mcs10 ms5) ditampilkan sebagai acuan walau tidak\n"
            f"   masuk kandidat.\n")
    f.write_text(teks, encoding="utf-8")
    print(f"Aturan ditulis: {f}")


def seleksi_dosen():
    d = DIR_GRID / "seleksi_dosen"
    (d / "intip").mkdir(parents=True, exist_ok=True)
    tulis_aturan_dosen(d)
    ktx = Konteks()
    kandidat, ringkas = [], []
    for model in MODEL_DOSEN:
        dt = dir_tuning(model)
        f_st = dt / "tahapB_stabilitas.csv"
        if not f_st.exists():
            raise SystemExit(f"{f_st} belum ada -> jalankan  python analisis_embedding.py tuning"
                             + ("" if model == MODEL_TERPILIH else f" model={model}") + "  dulu.")
        h = pd.read_csv(f_st)
        cal = h[h["calon"] == True].copy()                  # noqa: E712
        E = ktx.E(model)
        D = jarak_cosine(E)
        f_c = d / f"dbcv_asli_{model}.csv"
        lama = pd.read_csv(f_c) if f_c.exists() else pd.DataFrame(columns=["nama", "dbcv_asli"])
        sudah = dict(zip(lama["nama"], lama["dbcv_asli"]))
        t0, baru = time.time(), 0
        for nama in cal["nama"]:
            if nama in sudah:
                continue
            lab = np.load(dt / "_label" / f"{nama}_s{tm_mod.SEED}.npy")
            sudah[nama] = dbcv_matriks(D, lab, E.shape[1])
            baru += 1
            if baru % 25 == 0:
                pd.DataFrame({"nama": list(sudah), "dbcv_asli": list(sudah.values())}).to_csv(
                    f_c, index=False, encoding="utf-8-sig")
        pd.DataFrame({"nama": list(sudah), "dbcv_asli": list(sudah.values())}).to_csv(
            f_c, index=False, encoding="utf-8-sig")
        print(f"{model}: {len(cal)} calon, DBCV ruang asli dihitung untuk {baru} ({time.time() - t0:.0f} dtk)")
        cal["dbcv_asli"] = cal["nama"].map(sudah)
        cal = cal.sort_values(["dbcv_asli", "ami_rata2"], ascending=False, kind="stable")   # seri -> AMI
        cal.insert(0, "model", model)
        cal.to_csv(d / f"peringkat_{model}.csv", index=False, encoding="utf-8-sig")
        pilih, labs = [], []
        for _, r in cal.iterrows():
            if len(pilih) >= N_KANDIDAT_DOSEN or pd.isna(r["dbcv_asli"]):
                break
            lab = np.load(dt / "_label" / f"{r['nama']}_s{tm_mod.SEED}.npy")
            if any(adjusted_mutual_info_score(lab, x) >= AMI_DUPLIKAT for x in labs):
                continue
            pilih.append(r)
            labs.append(lab)
        kandidat += [(model, r, "kandidat") for r in pilih]
        ringkas.append(cal.head(10))
    acuan = (MODEL_TERPILIH, *PILIHAN_B)
    nama_acuan = _nama_b(acuan[1], acuan[2], acuan[3])
    if not any(m == MODEL_TERPILIH and r["nama"] == nama_acuan for m, r, _ in kandidat):
        pa = pd.read_csv(d / f"peringkat_{MODEL_TERPILIH}.csv")
        if (pa["nama"] == nama_acuan).any():
            kandidat.append((MODEL_TERPILIH, pa[pa["nama"] == nama_acuan].iloc[0], "acuan (final tahap B)"))

    rows = []
    for model, r, peran in kandidat:
        cfg = cfg_dari(r.to_dict() | {"metode": "hdbscan"})
        tm, topics, m = jalankan(ktx, model, int(r["umap_nn"]), int(r["umap_dim"]), cfg)
        t = intip(ktx, model, tm, topics).drop(columns=["nilai", "catatan"])
        t.insert(2, "pct_korpus", (100 * t["jumlah"] / len(topics)).round(1))
        t = t.sort_values("jumlah", ascending=False)
        t.to_csv(d / "intip" / f"intip_{model}_{r['nama']}.csv", index=False, encoding="utf-8-sig")
        besar = t[t["pct_korpus"] >= BATAS_CAMPURAN_PCT]
        rows.append({"model": model, "peran": peran, "nama": r["nama"], "n_topik": m["n_topik"],
                     "outlier_pct": m["outlier_pct"], "topik_terbesar_pct": m["topik_terbesar_pct"],
                     "dbcv_asli": r["dbcv_asli"], "dbcv_umap": r.get("dbcv"), "ami_rata2": r["ami_rata2"],
                     "pct_topik_muncul_ulang": r["pct_topik_muncul_ulang"], "c_v": m["c_v"], "c_npmi": m["c_npmi"],
                     f"topik_>={BATAS_CAMPURAN_PCT:g}%": len(besar)})
        print(f"\n--- {model} | {r['nama']} ({peran}): {m['n_topik']} topik, outlier {m['outlier_pct']}%, "
              f"DBCV asli {r['dbcv_asli']}, AMI {r['ami_rata2']} | topik >= {BATAS_CAMPURAN_PCT:g}% korpus:")
        for _, b in besar.iterrows():
            print(f"    T{b['topik']:>3} {b['pct_korpus']:>4}% | {str(b['kata_kunci'])[:90]}")
    k = pd.DataFrame(rows)
    k.to_csv(d / "kandidat_dosen.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    kol = ["model", "nama", "n_topik", "outlier_pct", "topik_terbesar_pct", "dbcv_asli", "dbcv", "ami_rata2",
           "pct_topik_muncul_ulang", "c_v", "c_npmi"]
    print("\n" + "=" * 100 + "\n10 CALON TERATAS PER EMBEDDING (DBCV ruang asli)\n" + "=" * 100)
    for c in ringkas:
        print(c[[x for x in kol if x in c.columns]].to_string(index=False) + "\n")
    print("=" * 100 + "\nKANDIDAT UNTUK DIBANDINGKAN ISINYA\n" + "=" * 100)
    print(k.to_string(index=False))
    print(f"\nFile intip: {d / 'intip'} | aturan: {d / 'aturan_dosen.txt'}")


# ─────────────────────────────────────────────
# MODE MCS (v3.8): sensitivitas min_cluster_size
# ─────────────────────────────────────────────
def tulis_aturan_mcs(d):
    f = d / "aturan_mcs.txt"
    if f.exists():
        return
    n_min = min(MIN_SEED_LOLOS, 1 + len(SEED_TAMBAHAN))
    dasar = "; ".join(f"{m} nn{nn} d{dim} {tm_mod.nama_cfg(c)}" for m, nn, dim, c in KONFIG_MCS)
    teks = (f"Aturan uji sensitivitas min_cluster_size, ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil keluar.\n\n"
            f"Latar: grid tahap B memakai min_cluster_size {list(MCS_B)}; nilai di bawah 10 belum pernah dicoba.\n"
            f"1. Konfigurasi dasar (terbaik per embedding): {dasar}.\n"
            f"   Hanya min_cluster_size yang diganti ({', '.join(map(str, MCS_UJI))}); UMAP, min_samples, metode seleksi TETAP.\n"
            f"   Seed {tm_mod.SEED} + {', '.join(map(str, SEED_TAMBAHAN))}. Ini uji sensitivitas satu parameter, bukan grid ulang.\n"
            f"2. Ukuran sama dengan tahap B: SYARAT (outlier <= {SYARAT['outlier_maks']:g}%, topik terbesar <= "
            f"{SYARAT['topik_terbesar_maks']:g}%, {SYARAT['topik_min']}-{SYARAT['topik_maks']} topik), stabilitas = AMI rata-rata\n"
            f"   seed lain terhadap seed {tm_mod.SEED}. Dicatat juga jumlah topik < 10 paper.\n"
            f"3. Nilai dasar tetap dipakai, KECUALI nilai lain lolos SYARAT di seed {tm_mod.SEED} dan >= {n_min} seed, AMI >= AMI\n"
            f"   dasar - {TOL_AMI_B}, DAN isi topiknya (file intip) lebih baik: topik campuran berkurang tanpa menambah topik\n"
            f"   yang tidak bisa diberi nama. Selisih isi tidak jelas = tetap nilai dasar.\n"
            f"4. C_v, NPMI, diversity dilaporkan, tidak menentukan.\n")
    f.write_text(teks, encoding="utf-8")
    print(f"Aturan ditulis: {f}")


def uji_mcs():
    d = DIR_GRID / "uji_mcs"
    (d / "intip").mkdir(parents=True, exist_ok=True)
    tulis_aturan_mcs(d)
    ktx = Konteks()
    n_min = min(MIN_SEED_LOLOS, 1 + len(SEED_TAMBAHAN))
    rows = []
    for model, nn, dim, dasar in KONFIG_MCS:
        print(f"\n{model} nn{nn} d{dim} {tm_mod.nama_cfg(dasar)} | min_cluster_size {list(MCS_UJI)} x "
              f"{1 + len(SEED_TAMBAHAN)} seed")
        for mcs in MCS_UJI:
            cfg = dict(dasar, min_cluster_size=mcs)
            t0 = time.time()
            tm, topics, m = jalankan(ktx, model, nn, dim, cfg)
            ref = np.asarray(topics)
            top0 = ce.himpunan(ref)
            info, ami, muncul = [_info_label(ref)], [], []
            for sd in SEED_TAMBAHAN:
                lab = np.asarray(tm_mod.buat_klaster(cfg).fit_predict(ktx.R(model, nn, dim, sd)))
                ami.append(adjusted_mutual_info_score(ref, lab))
                tv = ce.himpunan(lab)
                muncul.append(np.mean([ce.jaccard_terbaik(A, tv) >= JACCARD_STABIL for A in top0.values()])
                              if top0 else 0.0)
                info.append(_info_label(lab))
            inf = pd.DataFrame(info)
            ukuran = pd.Series(ref[ref != -1]).value_counts()
            nama = f"{model}_{_nama_b(nn, dim, cfg)}"
            t = intip(ktx, model, tm, topics).drop(columns=["nilai", "catatan"])
            t.insert(2, "pct_korpus", (100 * t["jumlah"] / len(topics)).round(1))
            t.sort_values("jumlah", ascending=False).to_csv(d / "intip" / f"intip_{nama}.csv", index=False,
                                                            encoding="utf-8-sig")
            rows.append({"model": model, "umap": f"nn{nn} d{dim}", "min_cluster_size": mcs,
                         "dasar": mcs == dasar["min_cluster_size"], "n_topik": m["n_topik"],
                         "topik_<10_paper": int((ukuran < 10).sum()), "topik_terkecil": int(ukuran.min()),
                         "outlier_pct": m["outlier_pct"], "topik_terbesar_pct": m["topik_terbesar_pct"],
                         "lolos_seed42": bool(lolos(inf.iloc[[0]]).iloc[0]), "n_seed_lolos": int(lolos(inf).sum()),
                         "ami_rata2": round(float(np.mean(ami)), 4), "ami_min": round(float(np.min(ami)), 4),
                         "pct_topik_muncul_ulang": round(100 * float(np.mean(muncul)), 1),
                         "n_topik_min": int(inf["n_topik"].min()), "n_topik_maks": int(inf["n_topik"].max()),
                         "c_v": m["c_v"], "c_npmi": m["c_npmi"], "dbcv_umap": m.get("dbcv"),
                         "detik": round(time.time() - t0)})
            r = rows[-1]
            print(f"  mcs={mcs:>2}{' (dasar)' if r['dasar'] else '        '}: {r['n_topik']} topik "
                  f"({r['n_topik_min']}-{r['n_topik_maks']} antar-seed, {r['topik_<10_paper']} topik <10 paper), "
                  f"outlier {r['outlier_pct']}%, terbesar {r['topik_terbesar_pct']}%, AMI {r['ami_rata2']}, "
                  f"lolos {r['n_seed_lolos']}/{1 + len(SEED_TAMBAHAN)} ({r['detik']} dtk)")
    t = pd.DataFrame(rows)
    acuan = t[t["dasar"]].set_index("model")["ami_rata2"]
    t["layak_dibandingkan"] = (~t["dasar"] & t["lolos_seed42"] & (t["n_seed_lolos"] >= n_min)
                               & (t["ami_rata2"] >= t["model"].map(acuan) - TOL_AMI_B))
    t.to_csv(d / "uji_mcs.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 100 + "\nUJI min_cluster_size\n" + "=" * 100)
    print(t.drop(columns=["detik"]).to_string(index=False))
    lay = t[t["layak_dibandingkan"]]
    print(f"\nLayak dibandingkan isinya dengan nilai dasar (aturan butir 3): "
          f"{', '.join(f'{a} mcs{b}' for a, b in zip(lay['model'], lay['min_cluster_size'])) or 'tidak ada'}")
    print(f"File: {d / 'uji_mcs.csv'} | intip: {d / 'intip'}")


# ─────────────────────────────────────────────
# MODE METRIK (v3.9): HDBSCAN euclidean vs cosine
# ─────────────────────────────────────────────
_BUAT_KLASTER_ASLI = None


def _buat_klaster_metrik(cfg: dict):
    """Seperti topic_modeling.buat_klaster, tetapi menerima cfg['metrik']. Cosine -> algorithm='generic'
    (matriks jarak penuh; 2 ribu dokumen masih ringan) tanpa prediction_data (tidak didukung untuk cosine)."""
    metrik = cfg.get("metrik", "euclidean")
    if cfg["metode"] != "hdbscan" or metrik == "euclidean":
        return _BUAT_KLASTER_ASLI({k: v for k, v in cfg.items() if k != "metrik"})
    from hdbscan import HDBSCAN

    class HDBSCANGeneric(HDBSCAN):
        """Jalur generic hdbscan butuh float64 (UMAP menghasilkan float32)."""

        def fit(self, X, y=None, **kw):
            return super().fit(np.asarray(X, dtype=np.float64), y, **kw)

    return HDBSCANGeneric(min_cluster_size=cfg["min_cluster_size"], min_samples=cfg.get("min_samples"), metric=metrik,
                          algorithm="generic", cluster_selection_method=cfg.get("seleksi", "eom"),
                          prediction_data=False)


def tulis_aturan_metrik(d):
    f = d / "aturan_metrik.txt"
    if f.exists():
        return
    n_min = min(MIN_SEED_LOLOS, 1 + len(SEED_TAMBAHAN))
    dasar = "; ".join(f"{m} nn{nn} d{dim} {tm_mod.nama_cfg(c)}" for m, nn, dim, c in KONFIG_MCS)
    teks = (f"Aturan uji metric HDBSCAN, ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil keluar.\n\n"
            f"Latar: hipotesis pembimbing (11 Nov 2026) bahwa HDBSCAN dengan jarak euclidean kurang cocok di ruang UMAP\n"
            f"berdimensi besar (32-50 d); dicoba jarak cosine. Catatan: UMAP sudah memakai cosine pada embedding asli;\n"
            f"metric di sini hanya jarak di ruang hasil UMAP yang dipakai HDBSCAN.\n"
            f"1. Konfigurasi dasar (terbaik per embedding): {dasar}. Hanya metric HDBSCAN yang diganti\n"
            f"   ({', '.join(METRIK_UJI)}); ruang UMAP, min_cluster_size, min_samples, metode seleksi TETAP.\n"
            f"   Seed {tm_mod.SEED} + {', '.join(map(str, SEED_TAMBAHAN))}. Uji sensitivitas satu parameter, bukan grid ulang.\n"
            f"   Cosine dijalankan dengan algorithm='generic' (hdbscan tidak mendukung cosine dengan pohon KD/Ball).\n"
            f"2. Ukuran sama dengan tahap B dan uji mcs: SYARAT (outlier <= {SYARAT['outlier_maks']:g}%, topik terbesar <= "
            f"{SYARAT['topik_terbesar_maks']:g}%,\n   {SYARAT['topik_min']}-{SYARAT['topik_maks']} topik), stabilitas = AMI rata-rata seed lain "
            f"terhadap seed {tm_mod.SEED}. Dicatat juga AMI euclidean vs cosine\n   (seberapa beda pembagian topiknya).\n"
            f"3. Euclidean tetap dipakai, KECUALI cosine lolos SYARAT di seed {tm_mod.SEED} dan >= {n_min} seed, AMI >= AMI\n"
            f"   euclidean - {TOL_AMI_B}, DAN isi topiknya (file intip) lebih baik: topik campuran berkurang tanpa menambah\n"
            f"   topik yang tidak bisa diberi nama. Selisih isi tidak jelas = tetap euclidean.\n"
            f"4. C_v, NPMI, diversity dilaporkan, tidak menentukan. Silhouette & DBCV dihitung dengan jarak euclidean di\n"
            f"   ruang UMAP sehingga berpihak pada euclidean -> hanya dicatat, tidak dipakai membandingkan.\n")
    f.write_text(teks, encoding="utf-8")
    print(f"Aturan ditulis: {f}")


def uji_metrik():
    global _BUAT_KLASTER_ASLI
    d = DIR_GRID / "uji_metrik"
    (d / "intip").mkdir(parents=True, exist_ok=True)
    tulis_aturan_metrik(d)
    if _BUAT_KLASTER_ASLI is None:
        _BUAT_KLASTER_ASLI = tm_mod.buat_klaster
        tm_mod.buat_klaster = _buat_klaster_metrik          # jalankan_bertopic memakai fungsi ini
    ktx = Konteks()
    n_min = min(MIN_SEED_LOLOS, 1 + len(SEED_TAMBAHAN))
    rows = []
    for model, nn, dim, dasar in KONFIG_MCS:
        print(f"\n{model} nn{nn} d{dim} {tm_mod.nama_cfg(dasar)} | metric {list(METRIK_UJI)} x {1 + len(SEED_TAMBAHAN)} seed")
        ref_eu = None
        for met in METRIK_UJI:
            cfg = dict(dasar, metrik=met)
            t0 = time.time()
            tm, topics, m = jalankan(ktx, model, nn, dim, cfg)
            ref = np.asarray(topics)
            if met == "euclidean":
                ref_eu = ref
            top0 = ce.himpunan(ref)
            info, ami, muncul = [_info_label(ref)], [], []
            for sd in SEED_TAMBAHAN:
                lab = np.asarray(tm_mod.buat_klaster(cfg).fit_predict(ktx.R(model, nn, dim, sd)))
                ami.append(adjusted_mutual_info_score(ref, lab))
                tv = ce.himpunan(lab)
                muncul.append(np.mean([ce.jaccard_terbaik(A, tv) >= JACCARD_STABIL for A in top0.values()])
                              if top0 else 0.0)
                info.append(_info_label(lab))
            inf = pd.DataFrame(info)
            ukuran = pd.Series(ref[ref != -1]).value_counts()
            nama = f"{model}_{_nama_b(nn, dim, dasar)}_{met}"
            t = intip(ktx, model, tm, topics).drop(columns=["nilai", "catatan"])
            t.insert(2, "pct_korpus", (100 * t["jumlah"] / len(topics)).round(1))
            t.sort_values("jumlah", ascending=False).to_csv(d / "intip" / f"intip_{nama}.csv", index=False,
                                                            encoding="utf-8-sig")
            rows.append({"model": model, "umap": f"nn{nn} d{dim}", "hdbscan": tm_mod.nama_cfg(dasar), "metrik": met,
                         "dasar": met == "euclidean", "n_topik": m["n_topik"],
                         "topik_<10_paper": int((ukuran < 10).sum()),
                         "outlier_pct": m["outlier_pct"], "topik_terbesar_pct": m["topik_terbesar_pct"],
                         "lolos_seed42": bool(lolos(inf.iloc[[0]]).iloc[0]), "n_seed_lolos": int(lolos(inf).sum()),
                         "ami_rata2": round(float(np.mean(ami)), 4), "ami_min": round(float(np.min(ami)), 4),
                         "pct_topik_muncul_ulang": round(100 * float(np.mean(muncul)), 1),
                         "n_topik_min": int(inf["n_topik"].min()), "n_topik_maks": int(inf["n_topik"].max()),
                         "ami_vs_euclidean": round(float(adjusted_mutual_info_score(ref_eu, ref)), 4),
                         "c_v": m["c_v"], "c_npmi": m["c_npmi"], "diversity": m["diversity"],
                         "silhouette_eu": m["silhouette"], "dbcv_umap_eu": m.get("dbcv"),
                         "detik": round(time.time() - t0)})
            r = rows[-1]
            print(f"  {met:9s}: {r['n_topik']} topik ({r['n_topik_min']}-{r['n_topik_maks']} antar-seed), outlier "
                  f"{r['outlier_pct']}%, terbesar {r['topik_terbesar_pct']}%, AMI antar-seed {r['ami_rata2']}, "
                  f"lolos {r['n_seed_lolos']}/{1 + len(SEED_TAMBAHAN)}, AMI vs euclidean {r['ami_vs_euclidean']}, "
                  f"c_v {r['c_v']} ({r['detik']} dtk)")
    t = pd.DataFrame(rows)
    acuan = t[t["dasar"]].set_index("model")["ami_rata2"]
    t["layak_dibandingkan"] = (~t["dasar"] & t["lolos_seed42"] & (t["n_seed_lolos"] >= n_min)
                               & (t["ami_rata2"] >= t["model"].map(acuan) - TOL_AMI_B))
    t.to_csv(d / "uji_metrik.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 100 + "\nUJI METRIC HDBSCAN (euclidean vs cosine)\n" + "=" * 100)
    print(t.drop(columns=["detik"]).to_string(index=False))
    lay = t[t["layak_dibandingkan"]]
    print(f"\nCosine yang layak dibandingkan isinya dengan euclidean (aturan butir 3): "
          f"{', '.join(lay['model']) or 'tidak ada -> euclidean tetap'}")
    print(f"File: {d / 'uji_metrik.csv'} | intip: {d / 'intip'} | aturan: {d / 'aturan_metrik.txt'}")


# ─────────────────────────────────────────────
# MODE STABIL (v3.10): stabilitas per topik, euclidean vs cosine
# ─────────────────────────────────────────────
MIN_SEED_STABIL = 3          # topik stabil = muncul ulang (Jaccard >= JACCARD_STABIL) di >= sekian dari 4 seed lain
PORSI_PECAHAN_STABIL = 2 / 3  # isi cosine dianggap kokoh bila >= porsi ini dari topik BARU-nya stabil


def tulis_aturan_stabil(d):
    f = d / "aturan_stabil_topik.txt"
    if f.exists():
        return
    teks = (f"Aturan baca stabilitas per topik, ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil keluar.\n\n"
            f"Latar: pembimbing (11 Nov 2026): metrik hanya membantu, hasil klaster dinilai dari isinya. Uji metric\n"
            f"menunjukkan SPECTER2 cosine memecah topik besar (isi tampak lebih rinci) tetapi AMI antar-seed lebih rendah.\n"
            f"Pertanyaan: apakah topik-topik BARU hasil pecahan itu muncul ulang di seed lain?\n"
            f"1. Untuk tiap model x metric: setiap topik seed {tm_mod.SEED} dicari padanan terbaiknya (Jaccard anggota) di\n"
            f"   {len(SEED_TAMBAHAN)} seed lain ({', '.join(map(str, SEED_TAMBAHAN))}). Topik STABIL = Jaccard >= {JACCARD_STABIL} di\n"
            f"   >= {MIN_SEED_STABIL} dari {len(SEED_TAMBAHAN)} seed.\n"
            f"2. Topik cosine disebut BARU bila Jaccard terbaiknya dengan topik euclidean (seed {tm_mod.SEED}) < {JACCARD_STABIL}.\n"
            f"3. Isi cosine dianggap kokoh bila >= {PORSI_PECAHAN_STABIL:.0%} topik BARU-nya stabil. Kalau tidak, kerincian\n"
            f"   cosine dianggap bergantung seed. Hasil ini bahan keputusan pembimbing, bukan pengganti aturan_metrik.txt.\n")
    f.write_text(teks, encoding="utf-8")
    print(f"Aturan ditulis: {f}")


def stabil_topik():
    global _BUAT_KLASTER_ASLI
    d = DIR_GRID / "uji_metrik"
    d.mkdir(parents=True, exist_ok=True)
    tulis_aturan_stabil(d)
    if _BUAT_KLASTER_ASLI is None:
        _BUAT_KLASTER_ASLI = tm_mod.buat_klaster
        tm_mod.buat_klaster = _buat_klaster_metrik
    ktx = Konteks()
    ringkas = []
    for model, nn, dim, dasar in KONFIG_MCS:
        rows, ref_eu, kata_eu = [], None, {}
        for met in METRIK_UJI:
            cfg = dict(dasar, metrik=met)
            tm, topics, _ = jalankan(ktx, model, nn, dim, cfg)
            ref = np.asarray(topics)
            top0 = ce.himpunan(ref)
            lain = [ce.himpunan(np.asarray(tm_mod.buat_klaster(cfg).fit_predict(ktx.R(model, nn, dim, sd))))
                    for sd in SEED_TAMBAHAN]
            kata = {t: ", ".join(w for w, _ in (tm.get_topic(int(t)) or [])[:6]) for t in top0}
            if met == "euclidean":
                ref_eu, kata_eu = top0, kata
            for t, A in sorted(top0.items(), key=lambda kv: -len(kv[1])):
                jac = [ce.jaccard_terbaik(A, tv) for tv in lain]
                n_ok = int(sum(j >= JACCARD_STABIL for j in jac))
                if ref_eu:
                    pas = max(ref_eu, key=lambda u: len(A & ref_eu[u]) / len(A | ref_eu[u]))
                    j_eu = len(A & ref_eu[pas]) / len(A | ref_eu[pas])
                else:
                    pas, j_eu = None, np.nan
                rows.append({"model": model, "metrik": met, "topik": int(t), "jumlah": len(A), "kata_kunci": kata[t],
                             "muncul_ulang_seed": f"{n_ok}/{len(lain)}", "stabil": n_ok >= MIN_SEED_STABIL,
                             "jaccard_rata2_seed_lain": round(float(np.mean(jac)), 3),
                             "jaccard_min_seed_lain": round(float(np.min(jac)), 3),
                             "padanan_euclidean": "" if met == "euclidean" else int(pas),
                             "jaccard_vs_euclidean": "" if met == "euclidean" else round(j_eu, 3),
                             "baru_di_cosine": False if met == "euclidean" else bool(j_eu < JACCARD_STABIL),
                             "kata_padanan_euclidean": "" if met == "euclidean" else kata_eu[pas]})
        t = pd.DataFrame(rows)
        t.to_csv(d / f"stabil_topik_{model}.csv", index=False, encoding="utf-8-sig")
        for met in METRIK_UJI:
            x = t[t["metrik"] == met]
            r = {"model": model, "metrik": met, "n_topik": len(x), "topik_stabil": int(x["stabil"].sum()),
                 "pct_stabil": round(100 * x["stabil"].mean(), 1)}
            if met != "euclidean":
                b = x[x["baru_di_cosine"]]
                r.update(topik_baru=len(b), topik_baru_stabil=int(b["stabil"].sum()),
                         pct_baru_stabil=round(100 * b["stabil"].mean(), 1) if len(b) else np.nan,
                         isi_cosine_kokoh=bool(len(b) and b["stabil"].mean() >= PORSI_PECAHAN_STABIL))
            ringkas.append(r)
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 60)
        print("\n" + "=" * 100 + f"\n{model}: topik cosine yang BARU (tidak ada padanan di euclidean)\n" + "=" * 100)
        b = t[t["baru_di_cosine"]]
        print(b[["topik", "jumlah", "kata_kunci", "muncul_ulang_seed", "stabil", "kata_padanan_euclidean"]]
              .to_string(index=False) if len(b) else "(tidak ada)")
        tdk = t[~t["stabil"]]
        print(f"\n{model}: topik TIDAK stabil (< {MIN_SEED_STABIL} dari {len(SEED_TAMBAHAN)} seed)")
        print(tdk[["metrik", "topik", "jumlah", "kata_kunci", "muncul_ulang_seed"]].to_string(index=False)
              if len(tdk) else "(tidak ada)")
    r = pd.DataFrame(ringkas)
    r.to_csv(d / "stabil_topik_ringkas.csv", index=False, encoding="utf-8-sig")
    print("\n" + "=" * 100 + "\nRINGKAS\n" + "=" * 100)
    print(r.to_string(index=False))
    print(f"\nFile: {d}\\stabil_topik_<model>.csv, stabil_topik_ringkas.csv | aturan: aturan_stabil_topik.txt")


def kekokohan(grid: pd.DataFrame):
    """Apakah kesimpulan antar-embedding bergantung pada konfigurasi HDBSCAN tahap A?"""
    global KONFIG_A
    utama = DIR_GRID / "seleksi" / "tahapA_regresi.csv"
    if not utama.exists():
        raise SystemExit("Jalankan MODE 'seleksi' (konfigurasi bawaan) dulu.")
    asal = dict(KONFIG_A)
    folder = {"seleksi": tm_mod.nama_cfg(KONFIG_A_BAWAAN)}
    for k in KONFIG_KEKOKOHAN:
        KONFIG_A = dict(KONFIG_A_BAWAAN, **k)
        nama = folder_seleksi()
        folder[nama] = tm_mod.nama_cfg(KONFIG_A)
        print("\n" + "#" * 100 + f"\nUJI KEKOKOHAN: {folder[nama]} -> folder {nama}\n" + "#" * 100)
        seleksi(grid)
    KONFIG_A = asal

    rows = []
    noise_utama = {}
    f_n = DIR_GRID / "seleksi" / "tahapA_noise.csv"
    if f_n.exists():
        nz = pd.read_csv(f_n)
        noise_utama = dict(zip(nz["metrik"], nz["sd_antar_seed_median"]))
    for nama, cfg in folder.items():
        r = pd.read_csv(DIR_GRID / nama / "tahapA_regresi.csv")
        r = r[r["suku"].str.startswith("model=")]
        r.insert(0, "konfigurasi", cfg)
        rows.append(r)
    t = pd.concat(rows, ignore_index=True)
    t["model"] = t["suku"].str.replace("model=", "", regex=False)
    t["batas_kecil"] = t["metrik"].map(lambda m: BATAS_KOKOH_X_NOISE * noise_utama.get(m, np.nan))
    t["kecil"] = t["koefisien"].abs() <= t["batas_kecil"]
    t.to_csv(DIR_GRID / "kekokohan_regresi.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 230)
    print("\n" + "=" * 100 + f"\nKEKOKOHAN: koefisien model (selisih thd {MODEL_ACUAN}) per konfigurasi tahap A\n" + "=" * 100)
    for spes in t["spesifikasi"].unique():
        for m_ in METRIK_TEKS:
            pv = t[(t["spesifikasi"] == spes) & (t["metrik"] == m_)].pivot_table(
                index="model", columns="konfigurasi", values="koefisien", aggfunc="first")
            print(f"\n-- {m_} | spesifikasi: {spes} | 'kecil' = |koef| <= {BATAS_KOKOH_X_NOISE:g} x noise "
                  f"({BATAS_KOKOH_X_NOISE * noise_utama.get(m_, np.nan):.4f})")
            print(pv.round(4).to_string())
    ring = t.groupby(["spesifikasi", "metrik", "model"]).agg(
        tanda_sama=("koefisien", lambda v: bool((v > 0).all() or (v < 0).all())),
        semua_kecil=("kecil", "all"), koef_min=("koefisien", "min"), koef_maks=("koefisien", "max")).reset_index()
    ring.to_csv(DIR_GRID / "kekokohan_ringkas.csv", index=False, encoding="utf-8-sig")
    print("\nRINGKAS (tanda_sama = arah sama di semua konfigurasi; semua_kecil = selalu di dalam batas noise):")
    print(ring.to_string(index=False))
    print("\nAturan baca (ditetapkan sebelum hasil): kesimpulan 'embedding tidak bisa dibedakan secara otomatis' dianggap\n"
          "  KOKOH bila untuk C_v dan NPMI semua model 'semua_kecil' = True. Model yang konsisten di luar batas dengan\n"
          "  arah sama di semua konfigurasi = beda yang nyata; laporkan.")
    print(f"Disimpan: {DIR_GRID / 'kekokohan_regresi.csv'}, {DIR_GRID / 'kekokohan_ringkas.csv'}")


def pindahkan_nama_lama():
    """Folder dari versi lama dipindah ke nama baru (isi, termasuk penilaian & kunci, tidak berubah)."""
    if not DIR_GRID.exists():
        return
    for p in sorted(DIR_GRID.iterdir()):
        if not p.is_dir():
            continue
        for lama, baru in NAMA_LAMA.items():
            if p.name == lama or p.name.startswith(lama + "_"):
                tujuan = DIR_GRID / (baru + p.name[len(lama):])
                if tujuan.exists():
                    print(f"[!] {p.name} dan {tujuan.name} sama-sama ada -> {p.name} dibiarkan; periksa manual.")
                else:
                    shutil.move(str(p), str(tujuan))
                    print(f"[i] Folder versi lama {p.name} dipindah ke {tujuan.name}.")


def baca_argumen():
    """python analisis_embedding.py [MODE] [mcs=20] [ms=5] [model=e5q]"""
    global MODE, KONFIG_A, PAKSA, MODEL_TUNING
    for x in sys.argv[1:]:
        if x == "paksa":
            PAKSA = True
        elif x.startswith("mcs="):
            KONFIG_A = dict(KONFIG_A, min_cluster_size=int(x[4:]))
        elif x.startswith("model="):
            MODEL_TUNING = x[len("model="):].strip()
            if MODEL_TUNING not in ge.semua_model():
                raise SystemExit(f"model={MODEL_TUNING} tidak dikenal (pilihan: {', '.join(ge.semua_model())})")
        elif x.startswith("ms="):
            KONFIG_A = dict(KONFIG_A, min_samples=None if x[3:].lower() in ("none", "") else int(x[3:]))
        elif x in ("seleksi", "eksplorasi", "kurva_k", "kekokohan", "sendiri", "validasi", "cek", "rekap", "tuning",
                   "dimensi", "dosen", "mcs", "metrik", "stabil"):
            MODE = x
        else:
            raise SystemExit(f"Argumen tidak dikenal: {x} (pakai: [MODE] [mcs=..] [ms=..] [paksa])")


PAKSA = False
MODEL_TUNING = None


def main():
    baca_argumen()
    pindahkan_nama_lama()
    if MODE == "sendiri":
        sendiri(PAKSA)
        return
    if MODE == "validasi":
        validasi()
        return
    if MODE == "tuning":
        d = dir_tuning(MODEL_TUNING or MODEL_TERPILIH)
        d.mkdir(parents=True, exist_ok=True)
        sys.stdout = ce.Tee(d / f"log_{datetime.now():%Y%m%d_%H%M}.txt")
        print(f"MODE tuning (tahap B) {MODEL_TUNING or MODEL_TERPILIH} | {ge.versi_pustaka()}")
        tuning(MODEL_TUNING)
        return
    if MODE == "mcs":
        (DIR_GRID / "uji_mcs").mkdir(parents=True, exist_ok=True)
        sys.stdout = ce.Tee(DIR_GRID / "uji_mcs" / f"log_{datetime.now():%Y%m%d_%H%M}.txt")
        print(f"MODE mcs | {ge.versi_pustaka()}")
        uji_mcs()
        return
    if MODE == "metrik":
        (DIR_GRID / "uji_metrik").mkdir(parents=True, exist_ok=True)
        sys.stdout = ce.Tee(DIR_GRID / "uji_metrik" / f"log_{datetime.now():%Y%m%d_%H%M}.txt")
        print(f"MODE metrik | {ge.versi_pustaka()}")
        uji_metrik()
        return
    if MODE == "stabil":
        (DIR_GRID / "uji_metrik").mkdir(parents=True, exist_ok=True)
        sys.stdout = ce.Tee(DIR_GRID / "uji_metrik" / f"log_stabil_{datetime.now():%Y%m%d_%H%M}.txt")
        print(f"MODE stabil | {ge.versi_pustaka()}")
        stabil_topik()
        return
    if MODE == "dosen":
        (DIR_GRID / "seleksi_dosen").mkdir(parents=True, exist_ok=True)
        sys.stdout = ce.Tee(DIR_GRID / "seleksi_dosen" / f"log_{datetime.now():%Y%m%d_%H%M}.txt")
        print(f"MODE dosen | {ge.versi_pustaka()}")
        seleksi_dosen()
        return
    if MODE == "dimensi":
        (DIR_GRID / "tuning" / "dimensi").mkdir(parents=True, exist_ok=True)
        sys.stdout = ce.Tee(DIR_GRID / "tuning" / "dimensi" / f"log_{datetime.now():%Y%m%d_%H%M}.txt")
        print(f"MODE dimensi | {ge.versi_pustaka()}")
        uji_dimensi()
        return
    if MODE == "rekap":
        rekap(PAKSA)
        return
    if MODE == "cek":
        cek()
        return
    if MODE == "kurva_k":
        kurva_k()
        return
    if MODE not in ("seleksi", "eksplorasi", "kekokohan"):
        raise SystemExit('MODE harus "seleksi", "eksplorasi", "kurva_k", "kekokohan", "sendiri", "validasi", "cek", "rekap", "tuning", "dimensi", "dosen", "mcs", "metrik", atau "stabil"')
    f = DIR_GRID / "grid_semua.csv"
    if not f.exists():
        raise SystemExit("grid_semua.csv belum ada -> jalankan grid_embedding.py dulu.")
    grid = pd.read_csv(f)
    hilang = [m for m in ge.semua_model() if m not in set(grid["model"])]
    if hilang:
        raise SystemExit(f"Model {hilang} belum ada di grid_semua.csv -> jalankan grid_embedding.py dulu.")
    if MODE == "kekokohan":
        sys.stdout = ce.Tee(DIR_GRID / f"log_kekokohan_{datetime.now():%Y%m%d_%H%M}.txt")
        print(f"MODE kekokohan | {ge.versi_pustaka()}")
        kekokohan(grid)
        return
    folder = folder_seleksi() if MODE == "seleksi" else MODE
    if sudah_dinilai(DIR_GRID / folder) and not TIMPA_PENILAIAN:     # cek di awal, sebelum perhitungan panjang
        raise SystemExit(f"Sudah ada penilaian di {DIR_GRID / folder}. Jalankan MODE 'rekap', atau set "
                         f"TIMPA_PENILAIAN = True kalau memang mau membuat kandidat baru (yang lama diarsipkan).")
    (DIR_GRID / folder).mkdir(parents=True, exist_ok=True)
    sys.stdout = ce.Tee(DIR_GRID / folder / f"log_{datetime.now():%Y%m%d_%H%M}.txt")
    print(f"MODE {MODE} | {tm_mod.nama_cfg(KONFIG_A) if MODE == 'seleksi' else ''} | {ge.versi_pustaka()}")
    if MODE == "eksplorasi":
        eksplorasi(grid)
    else:
        seleksi(grid)


if __name__ == "__main__":
    np.random.seed(tm_mod.SEED)
    main()