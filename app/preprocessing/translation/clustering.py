"""
Analisis Distribusi Paper & LLM Domain Classification
======================================================
Tujuan:
  1. Match paper Bahasa Indonesia ke dosen Petra → assign ke fakultas
  2. Jalankan LLM classification (Gemini) untuk SEMUA paper Indo:
       - Cross-check paper yang sudah ter-match (deteksi mismatch antara
         fakultas penulis vs topik aktual paper)
       - Klasifikasi utama untuk paper unmatched
  3. Output: kolom 'fakultas_llm' untuk semua paper + 'conflict_flag'
     untuk paper di mana LLM tidak setuju dengan hasil matching dosen

Tiga strategi matching nama penulis:
  1. Exact match  : nama penulis == nama dosen (lowercase, normalized)
  2. Fuzzy normal : token_sort_ratio >= 88
  3. Fuzzy abbrev : token_sort_ratio >= 78, hanya kalau first name identik
                    (handle Ryan P. Sutanto → Ryan Pratama Sutanto)
  + Normalisasi nama dobel (Erandaru Erandaru → Erandaru)
"""

import os
import time
import statistics
import pandas as pd
from rapidfuzz import fuzz, process
from google import genai
from google.genai import types

# ── CONFIG ────────────────────────────────────────────────────────────────────
BASE_DIR       = r"C:\KULIAH\SKRIPSI\pcu-research-topic-mapping\data"

PUBLIKASI_PATH = os.path.join(BASE_DIR, "publikasi", "data_publikasi_petra_20260529_1646.csv")
DOSEN_PATH     = os.path.join(BASE_DIR, "dosen", "dosen_dedup.csv")
OUTPUT_PATH    = os.path.join(BASE_DIR, "publikasi", "hasil_matching_indo_papers.csv")

FUZZY_THRESHOLD = 88
FUZZY_ABBREV    = 78

API_KEY    = "AIzaSyDSck1idhWR2Tk58f2ugKurfPz7d0JakxE"
MODEL_NAME = "gemini-3.1-flash-lite"

# Delay antar request LLM (detik) — sesuaikan kalau kena rate limit
LLM_DELAY  = 1.0

# ── FAKULTAS MAPPING ──────────────────────────────────────────────────────────
FAKULTAS_MAP = {
    # Civil Engineering & Planning
    "Civil Engineering":                                        "Civil Engineering & Planning",
    "Architecture":                                             "Civil Engineering & Planning",
    "Architecture of Sustainable Housing and Real Estate":      "Civil Engineering & Planning",
    "Master's Program in Civil Engineering POSTGRADUATE":       "Civil Engineering & Planning",
    "Master's Program in Architecture POSTGRADUATE":            "Civil Engineering & Planning",
    "Doctoral Program in Civil Engineering POSTGRADUATE":       "Civil Engineering & Planning",

    # Industrial Technology
    "Electrical Engineering":                                   "Industrial Technology",
    "Internet of Things":                                       "Industrial Technology",
    "Sustainable Mechanical Engineering and Design":            "Industrial Technology",
    "Automotive":                                               "Industrial Technology",
    "Industrial Engineering":                                   "Industrial Technology",
    "Global Logistics and Supply Chain":                        "Industrial Technology",
    "International Business Engineering INTERNATIONAL":         "Industrial Technology",
    "Informatics":                                              "Industrial Technology",
    "Business Information System":                              "Industrial Technology",
    "Data Science and Analytics":                               "Industrial Technology",
    "Food Technology":                                          "Industrial Technology",
    "Artificial Intelligence":                                  "Industrial Technology",
    "Master's Program in Industrial Engineering POSTGRADUATE":  "Industrial Technology",
    "Engineer Profession Education POSTGRADUATE":               "Industrial Technology",

    # Business & Management
    "Creative Tourism":                                         "Business & Management",
    "Hotel Management":                                         "Business & Management",
    "Finance and Investment":                                   "Business & Management",
    "Branding & Digital Marketing":                             "Business & Management",
    "Business Management":                                      "Business & Management",
    "Culinary Business Management":                             "Business & Management",
    "Business Accounting":                                      "Business & Management",
    "Tax Accounting":                                           "Business & Management",
    "Retail Business Management":                               "Business & Management",
    "Digital Business Transformation":                          "Business & Management",
    "International Business Accounting INTERNATIONAL":          "Business & Management",
    "International Trade & Finance":                            "Business & Management",
    "International Business Management INTERNATIONAL":          "Business & Management",
    "International Digital Accounting & Fraud INTERNATIONAL":   "Business & Management",
    "Master's Program in Management POSTGRADUATE":              "Business & Management",
    "Doctoral Program in Leadership & Management POSTGRADUATE": "Business & Management",
    "NUS Sandwich Program":                                     "Business & Management",
    "Global Entrepreneurship and Innovation":                   "Business & Management",
    "Applied Finance":                                          "Business & Management",

    # Humanities & Creative Industries
    "English for Creative Industry":                            "Humanities & Creative Industries",
    "English for Business":                                     "Humanities & Creative Industries",
    "Chinese":                                                  "Humanities & Creative Industries",
    "Interior Design":                                          "Humanities & Creative Industries",
    "International Program in Digital Media INTERNATIONAL":     "Humanities & Creative Industries",
    "Textile and Fashion Design":                               "Humanities & Creative Industries",
    "Visual Communication Design":                              "Humanities & Creative Industries",
    "Strategic Communication":                                  "Humanities & Creative Industries",
    "Creative Media Communication":                             "Humanities & Creative Industries",
    "Interactive Media & Imagineering":                         "Humanities & Creative Industries",
    "Master's Program in Applied Literature & Language POSTGRADUATE":   "Humanities & Creative Industries",
    "Master's Program in Scriptwriting & Copywriting POSTGRADUATE":     "Humanities & Creative Industries",
    "Master's Program in Design POSTGRADUATE":                  "Humanities & Creative Industries",

    # Teacher Education
    "Elementary Teacher Education":                             "Teacher Education",
    "Early Childhood Teacher Education":                        "Teacher Education",

    # Medicine & Dentistry
    "Program Studi Sarjana Kedokteran":                         "Medicine",
    "Program Studi Pendidikan Profesi Kedokteran":              "Medicine",
    "Program Studi Sarjana Kedokteran Gigi":                    "Dentistry",
    "Program Studi Pendidikan Profesi Dokter Gigi":             "Dentistry",
}

# Label fakultas yang valid — dipakai untuk validasi output LLM
VALID_FAKULTAS = [
    "Civil Engineering & Planning",
    "Industrial Technology",
    "Business & Management",
    "Humanities & Creative Industries",
    "Teacher Education",
    "Medicine",
    "Dentistry",
    "Other",   # fallback kalau LLM tidak bisa classify ke 6 fakultas di atas
]


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1: MATCHING NAMA PENULIS → DOSEN PETRA
# ══════════════════════════════════════════════════════════════════════════════

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
df_pub   = pd.read_csv(PUBLIKASI_PATH)
df_dosen = pd.read_csv(DOSEN_PATH)

# ── BUILD DOSEN LOOKUP ────────────────────────────────────────────────────────
df_dosen["jurusan_list"] = (
    df_dosen["jurusan"]
    .str.replace("\n", " ", regex=False)
    .str.split(" | ", regex=False)
)
df_dosen_exp = df_dosen.explode("jurusan_list")
df_dosen_exp["jurusan_clean"] = df_dosen_exp["jurusan_list"].str.strip()
df_dosen_exp["fakultas"] = df_dosen_exp["jurusan_clean"].map(FAKULTAS_MAP)

dosen_fakultas_map = (
    df_dosen_exp[df_dosen_exp["fakultas"].notna()]
    .groupby("nama_dosen")["fakultas"]
    .first()
    .to_dict()
)

dosen_exact = {k.strip().lower(): v for k, v in dosen_fakultas_map.items()}


# ── NORMALIZE HELPER ──────────────────────────────────────────────────────────
def normalize_author(name: str) -> str:
    """
    1. Strip & lowercase
    2. Hapus gelar umum di depan (Dr, Prof, Ir, dll)
    3. Deduplikasi kata berulang — 'Erandaru Erandaru' → 'erandaru'
    """
    name = name.strip().lower()
    for prefix in ["dr.", "dr ", "prof.", "prof ", "ir.", "ir ", "drs.", "drs "]:
        if name.startswith(prefix):
            name = name[len(prefix):].strip()
    words = name.split()
    seen, deduped = [], []
    for w in words:
        if w not in seen:
            seen.append(w)
            deduped.append(w)
    return " ".join(deduped)


dosen_exact_norm = {normalize_author(k): v for k, v in dosen_exact.items()}
dosen_names_norm = list(dosen_exact_norm.keys())


# ── MATCHING FUNCTIONS ────────────────────────────────────────────────────────
def exact_match(penulis_str: str) -> str | None:
    if pd.isna(penulis_str):
        return None
    for author in penulis_str.split(","):
        key   = author.strip().lower()
        key_n = normalize_author(author)
        if key in dosen_exact:
            return dosen_exact[key]
        if key_n in dosen_exact_norm:
            return dosen_exact_norm[key_n]
    return None


def fuzzy_match(penulis_str: str) -> tuple[str | None, str | None, int]:
    if pd.isna(penulis_str):
        return None, None, 0
    for author in penulis_str.split(","):
        author_n = normalize_author(author)
        result = process.extractOne(
            author_n, dosen_names_norm,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=FUZZY_THRESHOLD,
        )
        if result:
            matched, score, _ = result
            return dosen_exact_norm[matched], matched, score
        result_loose = process.extractOne(
            author_n, dosen_names_norm,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=FUZZY_ABBREV,
        )
        if result_loose:
            matched, score, _ = result_loose
            f1 = author_n.split()[0] if author_n.split() else ""
            f2 = matched.split()[0]  if matched.split()  else ""
            if f1 and f1 == f2:
                return dosen_exact_norm[matched], matched, score
    return None, None, 0


# ── APPLY MATCHING ────────────────────────────────────────────────────────────
indo = df_pub[df_pub["category_bahasa"] == "Murni Indo"].copy()
indo["fakultas_exact"] = indo["penulis"].apply(exact_match)

def apply_fuzzy(row):
    if pd.notna(row["fakultas_exact"]):
        return row["fakultas_exact"], None, 0
    return fuzzy_match(row["penulis"])

fuzzy_results = indo.apply(apply_fuzzy, axis=1, result_type="expand")
fuzzy_results.columns = ["fakultas_fuzzy", "fuzzy_matched_name", "fuzzy_score"]
indo = pd.concat([indo, fuzzy_results], axis=1)

indo["fakultas_dosen"] = indo["fakultas_exact"].fillna(indo["fakultas_fuzzy"])
indo["match_method"] = indo.apply(
    lambda r: "exact"   if pd.notna(r["fakultas_exact"])
              else ("fuzzy" if pd.notna(r["fakultas_fuzzy"])
              else "unmatched"),
    axis=1
)

# ── RINGKASAN MATCHING ────────────────────────────────────────────────────────
print("=" * 60)
print("RINGKASAN HASIL MATCHING")
print("=" * 60)
total       = len(indo)
n_exact     = (indo["match_method"] == "exact").sum()
n_fuzzy     = (indo["match_method"] == "fuzzy").sum()
n_unmatched = (indo["match_method"] == "unmatched").sum()

print(f"Total paper Bahasa Indonesia : {total}")
print(f"  Exact match                : {n_exact}  ({n_exact/total*100:.1f}%)")
print(f"  Fuzzy match (recovered)    : {n_fuzzy}  ({n_fuzzy/total*100:.1f}%)")
print(f"  Unmatched (no dosen found) : {n_unmatched}  ({n_unmatched/total*100:.1f}%)")

print()
print("DISTRIBUSI PER FAKULTAS (dari matching dosen):")
dist = indo[indo["fakultas_dosen"].notna()]["fakultas_dosen"].value_counts()
for fak, count in dist.items():
    print(f"  {fak:<40} {count:>4}  ({count/total*100:4.1f}%)")
print(f"  {'[Unmatched]':<40} {n_unmatched:>4}  ({n_unmatched/total*100:4.1f}%)")


# ── DISTRIBUSI UNMATCHED PER TAHUN + VERDICT ─────────────────────────────────
print()
print("=" * 60)
print("DISTRIBUSI UNMATCHED PER TAHUN")
print("=" * 60)
unmatched_df = indo[indo["match_method"] == "unmatched"]
yr_dist = unmatched_df["tahun"].value_counts().sort_index()
for yr, cnt in yr_dist.items():
    print(f"  {yr}: {cnt:>3}  {'█' * cnt}")

if len(yr_dist) > 1:
    cv = statistics.stdev(yr_dist.values.tolist()) / statistics.mean(yr_dist.values.tolist())
    if cv < 0.40:
        print(f"\n  DEFENSIBLE ✓  (CV={cv:.2f}) — distribusi merata, exclusion tidak bias sistematis.")
    elif cv < 0.70:
        print(f"\n  BORDERLINE ⚠  (CV={cv:.2f}) — sebutkan sebagai limitasi di metodologi.")
    else:
        print(f"\n  PERLU HATI-HATI ✗  (CV={cv:.2f}) — variasi tinggi, cek apakah terkonsentrasi satu bidang.")


# ══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2: LLM CLASSIFICATION (GEMINI)
# ══════════════════════════════════════════════════════════════════════════════

print()
print("=" * 60)
print("LLM CLASSIFICATION — Gemini domain classify untuk semua paper")
print("=" * 60)

client = genai.Client(api_key=API_KEY)

# Prompt khusus untuk classification — berbeda dari prompt translasi
CLASSIFY_SYSTEM = """You are an academic domain classifier. Given a paper title and abstract in Indonesian, 
classify it into exactly ONE of these faculty domains:

1. Civil Engineering & Planning  — civil engineering, architecture, structural, construction, urban planning, interior design
2. Industrial Technology         — informatics, computer science, AI, IoT, electrical, mechanical, industrial engineering, food technology
3. Business & Management         — management, accounting, finance, marketing, supply chain, entrepreneurship, hotel, tourism
4. Humanities & Creative Industries — visual communication, design, media, language, communication, fashion, creative arts
5. Teacher Education             — teaching, pedagogy, elementary education, early childhood education
6. Medicine                      — medicine, clinical, health, disease, patient
7. Dentistry                     — dentistry, dental, oral health
8. Other                         — does not fit any of the above

Reply with ONLY the faculty name, exactly as written above. No explanation."""


def classify_domain(title: str, abstract: str, max_retries: int = 3) -> str:
    """
    Kirim judul + abstrak ke Gemini, minta classify ke salah satu dari 8 label.
    Return label fakultas (string), atau 'ERROR' kalau gagal semua retry.
    """
    prompt = f"TITLE: {title}\nABSTRACT: {abstract[:800]}"  # cap 800 char abstrak

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=CLASSIFY_SYSTEM,
                    temperature=0.0,   # deterministic — classification tidak butuh variasi
                    top_p=1.0,
                ),
            )
            result = response.text.strip()

            # Validasi output — harus salah satu dari label yang valid
            for label in VALID_FAKULTAS:
                if label.lower() in result.lower():
                    return label
            # Kalau LLM balas sesuatu yang tidak dikenali, return Other
            return "Other"

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                wait = 20 * (attempt + 1)
                print(f"  [!] Rate limit. Retry {attempt+1}/{max_retries} dalam {wait}s...")
                time.sleep(wait)
            else:
                print(f"  [!] Error: {error_str[:80]}")
                return "ERROR"

    return "ERROR"


# ── JALANKAN CLASSIFICATION UNTUK SEMUA PAPER ────────────────────────────────
print(f"  Memproses {total} paper... (estimasi ~{total * LLM_DELAY / 60:.0f} menit)")
print()

llm_results = []
for i, (_, row) in enumerate(indo.iterrows(), 1):
    if row["match_method"] == "unmatched":
        llm_results.append(None)
        continue
    label = classify_domain(str(row["judul"]), str(row["abstract"]))
    llm_results.append(label)

    # Progress setiap 50 paper
    if i % 50 == 0 or i == total:
        n_done_unmatched = sum(
            1 for j, r in enumerate(llm_results)
            if indo.iloc[j]["match_method"] == "unmatched"
        )
        print(f"  [{i}/{total}] selesai — contoh terakhir: '{str(row['judul'])[:50]}' → {label}")

    time.sleep(LLM_DELAY)

indo["fakultas_llm"] = llm_results


# ── CONFLICT DETECTION ────────────────────────────────────────────────────────
# Flag paper di mana LLM classify berbeda dari hasil matching dosen
# Hanya relevan untuk paper yang ter-match (exact/fuzzy) — unmatched tidak punya baseline
def flag_conflict(row):
    if row["match_method"] == "unmatched":
        return False  # tidak ada yang bisa dikonflik
    if row["fakultas_llm"] in ("ERROR", "Other"):
        return False  # LLM tidak confident, tidak di-flag
    return row["fakultas_dosen"] != row["fakultas_llm"]

indo["conflict_flag"] = indo.apply(flag_conflict, axis=1)


# ── TENTUKAN FAKULTAS FINAL ───────────────────────────────────────────────────
# Logika:
# - Kalau unmatched → pakai LLM
# - Kalau matched tapi ada conflict → pakai LLM (konten lebih relevan dari afiliasi penulis)
# - Kalau matched dan tidak ada conflict → pakai dosen (sudah konsisten)
def get_final_fakultas(row):
    # Paper unmatched ke dosen → exclude (None)
    if row["match_method"] == "unmatched":
        return None

    # LLM gagal → fallback ke dosen
    if row["fakultas_llm"] in ("ERROR", "Other"):
        return row["fakultas_dosen"]

    # Ada conflict → LLM menang (konten > afiliasi)
    if row["conflict_flag"]:
        return row["fakultas_llm"]

    # Tidak ada conflict → dosen (sudah konsisten)
    return row["fakultas_dosen"]

indo["fakultas_final"] = indo.apply(get_final_fakultas, axis=1)


# ── RINGKASAN LLM ─────────────────────────────────────────────────────────────
n_conflict = indo["conflict_flag"].sum()
n_errors   = (indo["fakultas_llm"] == "ERROR").sum()

print()
print("=" * 60)
print("RINGKASAN LLM CLASSIFICATION")
print("=" * 60)
print(f"  Total paper diproses       : {total}")
print(f"  Error LLM                  : {n_errors}")
print(f"  Conflict (dosen ≠ LLM)     : {n_conflict}  ({n_conflict/(total-n_unmatched)*100:.1f}% dari yang ter-match)")
print()

if n_conflict > 0:
    print("  Sample conflict — dosen vs LLM:")
    conflicts = indo[indo["conflict_flag"]][
        ["judul", "penulis", "fakultas_dosen", "fakultas_llm"]
    ].head(10)
    for _, row in conflicts.iterrows():
        print(f"    Judul   : {str(row['judul'])[:60]}")
        print(f"    Dosen   : {row['fakultas_dosen']}")
        print(f"    LLM     : {row['fakultas_llm']}")
        print()

print("DISTRIBUSI FINAL PER FAKULTAS:")
dist_final = indo[indo["fakultas_final"].notna()]["fakultas_final"].value_counts()
for fak, count in dist_final.items():
    bar = "█" * (count // 5)
    print(f"  {fak:<40} {count:>4}  ({count/total*100:4.1f}%)  {bar}")

n_still_unknown = indo["fakultas_final"].isna().sum() + (indo["fakultas_final"] == "Other").sum() + (indo["fakultas_final"] == "ERROR").sum()
print(f"  {'[Other/Error/Unknown]':<40} {n_still_unknown:>4}  ({n_still_unknown/total*100:4.1f}%)")


# ── EXPORT ────────────────────────────────────────────────────────────────────
indo[[
    "paper_id", "judul", "penulis", "tahun", "category_bahasa", "abstract_status",
    "fakultas_final",    # ← kolom utama yang dipakai untuk sampling
    "fakultas_dosen",    # ← dari matching nama penulis
    "fakultas_llm",      # ← dari LLM classification
    "conflict_flag",     # ← True kalau dosen ≠ LLM
    "match_method",      # ← exact / fuzzy / unmatched
    "fuzzy_matched_name", "fuzzy_score"
]].to_csv(OUTPUT_PATH, index=False)
print(f"\nFile lengkap disimpan ke  : {OUTPUT_PATH}")

# Export terpisah: conflict papers untuk review manual kalau perlu
conflict_path = os.path.join(BASE_DIR, "publikasi", "conflict_papers.csv")
indo[indo["conflict_flag"]][[
    "paper_id", "judul", "penulis", "tahun",
    "fakultas_dosen", "fakultas_llm"
]].to_csv(conflict_path, index=False)
print(f"Conflict papers disimpan  : {conflict_path}  ({n_conflict} paper)")

# Export terpisah: unmatched untuk dokumentasi
unmatched_path = os.path.join(BASE_DIR, "publikasi", "unmatched_papers.csv")
indo[indo["match_method"] == "unmatched"][[
    "paper_id", "judul", "penulis", "tahun",
    "fakultas_llm", "abstract_status"
]].to_csv(unmatched_path, index=False)
print(f"Unmatched papers disimpan : {unmatched_path}  ({n_unmatched} paper)")