"""
Generate Test Case untuk Evaluasi LLM Classifier
=================================================
Tujuan:
  Ambil 50 paper yang ground truth-nya confident (dosen dari jurusan
  yang sangat spesifik dan tidak ambigu) → label manual →
  bandingkan dengan LLM → kalau accuracy >= 85%, LLM layak dipakai full.

Strategi sampling:
  - Hanya ambil paper dari dosen "pure" — dosen yang jurusannya spesifik
    dan tidak ambigu lintas domain
  - Stratified: proporsional per fakultas dari pool yang tersedia
  - Minimum 3 paper per fakultas (kalau poolnya ada)
  - Total target: 50 paper
"""

import os
import math
import pandas as pd

# ── CONFIG ────────────────────────────────────────────────────────────────────
BASE_DIR       = r"C:\KULIAH\SKRIPSI\pcu-research-topic-mapping\data"

MATCHED_PATH   = os.path.join(BASE_DIR, "publikasi", "hasil_matching_indo_papers.csv")
PUBLIKASI_PATH = os.path.join(BASE_DIR, "publikasi", "data_publikasi_petra_20260529_1646.csv")
DOSEN_PATH     = os.path.join(BASE_DIR, "dosen", "dosen_dedup.csv")
OUTPUT_PATH    = os.path.join(BASE_DIR, "publikasi", "testcase_50_labeling.csv")

TARGET_TOTAL   = 50
RANDOM_SEED    = 42   # fix seed supaya hasil reproducible

# ── JURUSAN PURE PER FAKULTAS ─────────────────────────────────────────────────
# Jurusan yang topiknya sangat spesifik dan tidak ambigu lintas domain.
# Paper dari dosen jurusan ini hampir pasti domain-nya sesuai fakultasnya.
PURE_JURUSAN = {
    "Civil Engineering & Planning": [
        "Civil Engineering",
        "Architecture",
        "Architecture of Sustainable Housing and Real Estate",
    ],
    "Industrial Technology": [
        "Artificial Intelligence",
        "Food Technology",
        "Electrical Engineering",
        "Internet of Things",
        "Automotive",
    ],
    "Business & Management": [
        "Tax Accounting",
        "Hotel Management",
        "Business Accounting",
        "Culinary Business Management",
        "Creative Tourism",
    ],
    "Humanities & Creative Industries": [
        "Visual Communication Design",
        "Textile and Fashion Design",
        "Chinese",
        "English for Creative Industry",
        "English for Business",
    ],
    "Teacher Education": [
        "Elementary Teacher Education",
        "Early Childhood Teacher Education",
    ],
    "Medicine": [
        "Program Studi Sarjana Kedokteran",
        "Program Studi Pendidikan Profesi Kedokteran",
    ],
    "Dentistry": [
        "Program Studi Sarjana Kedokteran Gigi",
        "Program Studi Pendidikan Profesi Dokter Gigi",
    ],
}


# ── LOAD DATA ─────────────────────────────────────────────────────────────────
df_matched  = pd.read_csv(MATCHED_PATH)
df_pub      = pd.read_csv(PUBLIKASI_PATH)
df_dosen    = pd.read_csv(DOSEN_PATH)

# Ambil hanya paper yang ter-match ke dosen (exclude unmatched/mahasiswa)
df_matched  = df_matched[df_matched["match_method"] != "unmatched"].copy()

# Merge dengan abstract dari publikasi (hasil_matching tidak menyimpan abstract)
df_matched  = df_matched.merge(
    df_pub[["paper_id", "abstract"]],
    on="paper_id", how="left"
)


# ── BUILD DOSEN → JURUSAN PURE LOOKUP ────────────────────────────────────────
df_dosen["jurusan_list"] = (
    df_dosen["jurusan"]
    .str.replace("\n", " ", regex=False)
    .str.split(" | ", regex=False)
)
df_exp = df_dosen.explode("jurusan_list")
df_exp["jurusan_clean"] = df_exp["jurusan_list"].str.strip()

# Untuk tiap dosen, cek apakah ada jurusan yang masuk kategori pure
dosen_pure_fakultas = {}
for fakultas, jurusans in PURE_JURUSAN.items():
    pure_dosen = df_exp[df_exp["jurusan_clean"].isin(jurusans)]["nama_dosen"].unique()
    for nama in pure_dosen:
        # Kalau dosen masuk lebih dari satu fakultas pure (jarang tapi mungkin),
        # skip — ambiguous
        if nama not in dosen_pure_fakultas:
            dosen_pure_fakultas[nama] = fakultas
        else:
            dosen_pure_fakultas[nama] = "AMBIGUOUS"

# Hapus yang ambiguous
dosen_pure_fakultas = {k: v for k, v in dosen_pure_fakultas.items() if v != "AMBIGUOUS"}
dosen_pure_lower    = {k.strip().lower(): v for k, v in dosen_pure_fakultas.items()}


# ── TAG PAPER BERDASARKAN APAKAH PENULISNYA DOSEN PURE ───────────────────────
def get_pure_fakultas(penulis_str):
    """Return fakultas kalau salah satu penulis adalah dosen pure, else None."""
    if pd.isna(penulis_str):
        return None
    for author in penulis_str.split(","):
        key = author.strip().lower()
        if key in dosen_pure_lower:
            return dosen_pure_lower[key]
    return None

df_matched["pure_fakultas"] = df_matched["penulis"].apply(get_pure_fakultas)

# Hanya paper yang bisa dikonfirmasi pure
df_pure = df_matched[df_matched["pure_fakultas"].notna()].copy()

print("=" * 60)
print("POOL PAPER PURE PER FAKULTAS")
print("=" * 60)
pool_dist = df_pure["pure_fakultas"].value_counts()
for fak, cnt in pool_dist.items():
    print(f"  {fak:<40} {cnt:>4} paper tersedia")
print(f"\n  Total pool pure: {len(df_pure)}")


# ── STRATIFIED SAMPLING ───────────────────────────────────────────────────────
# Proporsional dari pool, minimum 3 per fakultas, total 50
total_pool  = len(df_pure)
samples     = {}

for fakultas in PURE_JURUSAN.keys():
    pool_size   = pool_dist.get(fakultas, 0)
    if pool_size == 0:
        samples[fakultas] = 0
        continue
    # Proporsional
    proportional = math.ceil((pool_size / total_pool) * TARGET_TOTAL)
    # Minimum 3, maksimum pool yang tersedia
    n = max(3, min(proportional, pool_size))
    samples[fakultas] = n

# Adjust supaya total tidak melebihi TARGET_TOTAL
# Kurangi dari yang terbesar dulu
while sum(samples.values()) > TARGET_TOTAL:
    max_fak = max(samples, key=lambda k: samples[k])
    if samples[max_fak] <= 3:
        break
    samples[max_fak] -= 1

print()
print("=" * 60)
print("RENCANA SAMPLING (stratified proporsional, min 3 per fakultas)")
print("=" * 60)
for fak, n in samples.items():
    print(f"  {fak:<40} {n:>3} paper")
print(f"\n  Total yang akan disampling: {sum(samples.values())}")


# ── AMBIL SAMPLE ─────────────────────────────────────────────────────────────
sampled_dfs = []
for fakultas, n in samples.items():
    if n == 0:
        continue
    pool = df_pure[df_pure["pure_fakultas"] == fakultas]
    # Prioritaskan paper dengan abstract yang tidak kosong dan bukan Title_Fallback
    pool_good = pool[pool["abstract_status"] == "OpenAlex"] if "abstract_status" in pool.columns else pool
    if len(pool_good) >= n:
        sampled = pool_good.sample(n=n, random_state=RANDOM_SEED)
    else:
        # Kalau kurang, ambil semua yang good + sisanya dari pool biasa
        sampled = pd.concat([
            pool_good,
            pool[~pool.index.isin(pool_good.index)].sample(
                n=n - len(pool_good), random_state=RANDOM_SEED
            )
        ])
    sampled_dfs.append(sampled)

df_sample = pd.concat(sampled_dfs).reset_index(drop=True)


# ── FORMAT OUTPUT UNTUK LABELING MANUAL ──────────────────────────────────────
# Kolom 'your_label' dikosongkan —  isi manual
# Kolom 'ground_truth' diisi dari pure_fakultas — ini yang dibandingkan dengan LLM nanti
df_output = df_sample[[
    "paper_id", "judul", "penulis", "abstract",
    "pure_fakultas",   # ground truth — jangan lihat ini sebelum labeling kalau mau blind
    "tahun",
]].copy()

df_output.rename(columns={"pure_fakultas": "ground_truth"}, inplace=True)
df_output["your_label"] = ""   # kolom kosong untuk isi
df_output["notes"]       = ""  # opsional — kalau ada paper yang ambigu, catat di sini

# Urutkan per ground_truth supaya mudah dikerjakan per domain
df_output = df_output.sort_values("ground_truth").reset_index(drop=True)
df_output.index += 1   # nomor mulai dari 1

df_output.to_csv(OUTPUT_PATH, index_label="no")

print()
print("=" * 60)
print("OUTPUT")
print("=" * 60)
print(f"  File test case disimpan ke: {OUTPUT_PATH}")
print(f"  Total paper: {len(df_output)}")
print()
print("DISTRIBUSI FINAL:")
for fak, cnt in df_output["ground_truth"].value_counts().items():
    print(f"  {fak:<40} {cnt:>3} paper")
print()
print("INSTRUKSI:")
print("  1. Buka file CSV di Excel")
print("  2. Baca judul + abstract tiap paper")
print("  3. Isi kolom 'your_label' dengan salah satu dari:")
for fak in PURE_JURUSAN.keys():
    print(f"       - {fak}")
print("  4. Kalau ambigu, tulis di kolom 'notes'")
print("  5. Simpan dan jalankan evaluate_testcase.py untuk cek accuracy LLM")