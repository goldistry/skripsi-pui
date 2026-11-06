import pandas as pd
from pathlib import Path
import re

# BASE_DIR otomatis mengarah ke: C:\Users\ASUS\Downloads\TA_Jessica\pcu-research-topic-mapping-main
BASE_DIR = Path(__file__).resolve().parents[3]

# ─────────────────────────────────────────────
# DETEKSI MARKER ABSTRAK/ABSTRACT (Dipakai Bersama)
# ─────────────────────────────────────────────

def find_abstract_markers(text: str) -> list[tuple[int, str]]:
    if not isinstance(text, str):
        return []

    markers = []
    # Deteksi untuk versi bahasa Inggris
    for m in re.finditer(r"\bABSTRACT\b|\bAbstract\b", text):
        matched = m.group()
        followed_by_colon = bool(re.match(r"\s*:", text[m.end():m.end() + 3]))
        if matched.isupper() or followed_by_colon:
            markers.append((m.start(), "en"))

    # Deteksi untuk versi bahasa Indonesia
    for m in re.finditer(r"\bABSTRAK\b|\bAbstrak\b", text):
        matched = m.group()
        followed_by_colon = bool(re.match(r"\s*:", text[m.end():m.end() + 3]))
        if matched.isupper() or followed_by_colon:
            markers.append((m.start(), "id"))

    return sorted(markers, key=lambda x: x[0])


# ─────────────────────────────────────────────
# CATEGORY BAHASA
# ─────────────────────────────────────────────
def categorize_language(text: str | None) -> str:
    if pd.isna(text) or not str(text).strip():
        return "Kosong"

    markers = find_abstract_markers(str(text))

    if len(markers) >= 2:
        return "Bilingual"

    if len(markers) == 1:
        pos = markers[0][0]
        if pos > 100:
            return "Bilingual"

    text_lower = str(text).lower()
    kata_khas_indo = [" yang ", " dan ", " dengan ", " untuk ", " penelitian ", " ini "]
    if sum(1 for kata in kata_khas_indo if kata in text_lower) >= 2:
        return "Murni Indo"

    return "Inggris/Lainnya"


# ─────────────────────────────────────────────
# SPLIT BILINGUAL
# ─────────────────────────────────────────────

def split_bilingual(text: str) -> dict[str, str]:
    if not isinstance(text, str):
        return {"indo": "", "english": ""}

    text_clean = text.strip()
    all_markers = find_abstract_markers(text_clean)

    _clean = lambda s: re.sub(
        r"^(ABSTRACT|Abstract|abstract|ABSTRAK|Abstrak|abstrak)\s*[:\-–—\.]?\s*",
        "", s
    ).strip()

    # Skenario 1: Pola Simetris (Dua Header Ditemukan)
    if len(all_markers) >= 2:
        pos1, lang1 = all_markers[0]
        pos2, lang2 = all_markers[1]
        segment1 = _clean(text_clean[pos1:pos2].strip())
        segment2 = _clean(text_clean[pos2:].strip())
        return {"english": segment1, "indo": segment2} if lang1 == "en" else {"indo": segment1, "english": segment2}

    # Skenario 2: Pola Asimetris (Hanya Satu Header Ditemukan)
    if len(all_markers) == 1:
        pos1, lang1 = all_markers[0]
        segment_before = text_clean[:pos1].strip()
        segment_after = _clean(text_clean[pos1:].strip())

        if len(segment_before) < 100:
            return {"indo": "", "english": ""}

        if lang1 == "en":
            return {"indo": segment_before, "english": segment_after}
        else:
            return {"english": segment_before, "indo": segment_after}

    # Default gagal
    return {"indo": "", "english": ""}


df = pd.read_csv(BASE_DIR / "data" / "publikasi" / "data_publikasi_dengan_deteksi_bahasa.csv")
df["category_bahasa_baru"] = df["abstract"].apply(categorize_language)

print(df["category_bahasa_baru"].value_counts())
n_baru = ((df["category_bahasa_baru"] == "Bilingual") & (df["category_bahasa"] != "Bilingual")).sum()
print(f"Baris yang BARU ke-flag Bilingual (sebelumnya bukan): {n_baru}")

# Test split_bilingual utk baris-baris baru ini -- cek apakah hasilnya masuk akal
baris_baru = df[(df["category_bahasa_baru"] == "Bilingual") & (df["category_bahasa"] != "Bilingual")]
for _, row in baris_baru.head(10).iterrows():
    hasil = split_bilingual(row["abstract"])
    print(f"\n{row['paper_id']}: english={len(hasil['english'])} chars, indo={len(hasil['indo'])} chars")

# --- PENAMBAHAN KODE PENYIMPANAN DI SINI ---

# 1. Tentukan folder target dan buat jika belum ada
OUTPUT_DIR = BASE_DIR / "data" / "review"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Tentukan nama file lengkap
OUTPUT_FILE = OUTPUT_DIR / "review_hasil_klasifikasi_test.csv"

# 3. Simpan DataFrame ke dalam file CSV
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
print(f"\nFile hasil klasifikasi berhasil disimpan di:\n{OUTPUT_FILE}")