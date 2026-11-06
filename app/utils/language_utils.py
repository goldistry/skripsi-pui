"""
utils/language_utils.py
Utilitas deteksi dan pemrosesan bahasa abstrak akademik.
"""

import re
import pandas as pd


# ─────────────────────────────────────────────
# DETEKSI MARKER ABSTRAK/ABSTRACT (dipakai bersama, konsisten)
# ─────────────────────────────────────────────

def find_abstract_markers(text: str) -> list[tuple[int, str]]:
    """
    Cari marker 'abstrak'/'abstract' yang GENUINELY berfungsi sbg header
    penanda bagian dokumen, bukan kata biasa dalam kalimat (mis. "abstract
    categories", "konsep abstrak", atau kalimat meta "Abstrak dalam Bahasa
    Indonesia dan Tionghoa...").

    Syarat genuine header (salah satu):
      (a) ditulis SEMUA HURUF BESAR (ABSTRACT/ABSTRAK) -- sinyal kuat sengaja
      (b) diikuti LANGSUNG tanda titik dua, dengan/tanpa spasi (mis. "Abstrak:")
    Kata biasa dalam kalimat nyaris tidak pernah diikuti titik dua persis
    setelah kata itu, jadi ini disambiguator yang murah dan cukup andal.

    PENTING: dicek pada teks ASLI (bukan di-lowercase dulu) -- supaya sinyal
    huruf kapital tidak hilang. Ini titik yang sebelumnya jadi sumber bug:
    categorize_language() melakukan .lower() lebih dulu sehingga tidak bisa
    membedakan "Abstrak" (header valid) dari "abstrak" (kata biasa).

    Return: list of (posisi_mulai, "id"/"en"), terurut berdasarkan posisi.
    """
    if not isinstance(text, str):
        return []

    markers = []
    for m in re.finditer(r"\bABSTRACT\b|\bAbstract\b", text):
        matched = m.group()
        followed_by_colon = bool(re.match(r"\s*:", text[m.end():m.end() + 3]))
        if matched.isupper() or followed_by_colon:
            markers.append((m.start(), "en"))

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
    """
    Mengategorikan bahasa sebuah abstrak:
      - 'Bilingual'       : ditemukan marker genuine (lihat find_abstract_markers)
                             -- baik pola simetris (2 marker) maupun asimetris
                             (1 marker, dengan bagian substansial sebelum marker)
      - 'Murni Indo' / 'Inggris/Lainnya' / 'Kosong' : seperti sebelumnya,
                             berdasarkan heuristik stopword (SUDAH DIGANTIKAN
                             check_lang_detection.py utk keputusan translate --
                             kategori ini cuma sisa historis)
    """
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


def language_distribution_analysis(df: pd.DataFrame, kolom: str = "abstract") -> pd.DataFrame:
    if kolom not in df.columns:
        raise ValueError(f"Kolom '{kolom}' tidak ada di DataFrame.")

    df = df.copy()
    df["category_bahasa"] = df[kolom].apply(categorize_language)
    distribusi = df["category_bahasa"].value_counts()

    total = df[kolom].notna().sum()
    murni_indo = distribusi.get("Murni Indo", 0)
    bilingual  = distribusi.get("Bilingual", 0)
    inggris    = distribusi.get("Inggris/Lainnya", 0)
    kosong     = distribusi.get("Kosong", 0)

    print("📊 DISTRIBUSI BAHASA ABSTRAK:")
    print(f"  Total abstrak tersedia       : {total}")
    print("-" * 48)
    print(f"  Murni Indo  (wajib translate) : {murni_indo:>5}  ({murni_indo/total*100:.1f}%)")
    print(f"  Bilingual   (perlu di-split)  : {bilingual:>5}  ({bilingual/total*100:.1f}%)")
    print(f"  Inggris     (siap pakai)      : {inggris:>5}  ({inggris/total*100:.1f}%)")
    print(f"  Kosong                        : {kosong:>5}")
    print("-" * 48)

    return df


def filter_by_category(df: pd.DataFrame, category: str, kolom: str = "abstract") -> pd.DataFrame:
    if "category_bahasa" not in df.columns:
        df = language_distribution_analysis(df, kolom)
    return df[df["category_bahasa"] == category].copy()


# ─────────────────────────────────────────────
# SPLIT BILINGUAL
# ─────────────────────────────────────────────

def split_bilingual(text: str) -> dict[str, str]:
    if not isinstance(text, str):
        return {"indo": "", "english": ""}

    text_clean = text.strip()
    all_markers = find_abstract_markers(text_clean)  # <-- sekarang pakai helper yg SAMA

    _clean = lambda s: re.sub(
        r"^(ABSTRACT|Abstract|abstract|ABSTRAK|Abstrak|abstrak)\s*[:\-–—\.]?\s*",
        "", s
    ).strip()

    if len(all_markers) >= 2:
        pos1, lang1 = all_markers[0]
        pos2, lang2 = all_markers[1]
        segment1 = _clean(text_clean[pos1:pos2].strip())
        segment2 = _clean(text_clean[pos2:].strip())
        return {"english": segment1, "indo": segment2} if lang1 == "en" else {"indo": segment1, "english": segment2}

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

    return {"indo": "", "english": ""}


def apply_split_bilingual(df: pd.DataFrame, kolom: str = "abstract") -> pd.DataFrame:
    df = df.copy()
    splits = df[kolom].apply(split_bilingual)
    df["abstract_indo"] = splits.apply(lambda x: x["indo"])
    df["abstract_english"] = splits.apply(lambda x: x["english"])
    n_success = (df["abstract_indo"].str.len() > 20).sum()
    print(f"  Split bilingual berhasil: {n_success} dari {len(df)} baris")
    return df


def clean_abstract_text(text):
    """
    Bersihkan residu HTML/CSS/whitespace dari abstract. Aman diotomatisasi
    krn pola-pola ini (CSS Word 'mso-'/'@font-face', tag HTML, entitas)
    tidak pernah muncul di teks abstract riset asli.
    """
    if not isinstance(text, str):
        return text

    # 1. Buang blok CSS Microsoft Word (@font-face{...}, p.MsoNormal{...}, dll)
    #    Pola: apapun yang mengandung deklarasi CSS dalam kurung kurawal.
    text = re.sub(r"@font-face\s*\{[^}]*\}", " ", text)
    text = re.sub(r"[.\w]+\s*\{[^}]*mso-[^}]*\}", " ", text)   # aturan CSS ber-'mso-'
    text = re.sub(r"\{[^}]*mso-[^}]*\}", " ", text)            # sisa blok ber-'mso-'
    # Buang sisa properti mso- / panose yang mungkin lepas dari kurung
    text = re.sub(r"mso-[\w-]+:[^;]+;?", " ", text)
    text = re.sub(r"panose-1:[^;]+;?", " ", text)

    # 2. Buang tag HTML & entitas
    text = re.sub(r"<[^>]+>", " ", text)                       # <p>, <br>, dll
    text = re.sub(r"&[a-zA-Z]+;", " ", text)                   # &amp;, &lt;, &nbsp;
    text = re.sub(r"&#\d+;", " ", text)                        # &#123;

    # 3. Rapikan whitespace (\n, \t, spasi ganda -> satu spasi)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

def remove_duplicated_half(text):
    """
    Deteksi & perbaiki teks yang isinya SAMA diulang dua kali (mis. abstrak
    Indonesia diulang Indonesia, atau English diulang English -- artefak
    copy-paste). Kalau paruh pertama ~sama dengan paruh kedua, kembalikan
    SATU paruh saja. Kalau tidak, kembalikan teks apa adanya.

    Aman: hanya memotong kalau kedua paruh benar-benar mirip (>0.9),
    jadi teks normal (dua paruh beda) tidak akan terpotong.
    """
    if not isinstance(text, str) or len(text) < 200:
        return text  # terlalu pendek utk dianggap dobel

    import difflib
    text = text.strip()
    mid = len(text) // 2

    # Coba beberapa titik potong di sekitar tengah (dobel tidak selalu pas 50%)
    best_ratio = 0.0
    for offset in range(-30, 31, 10):
        cut = mid + offset
        if cut <= 0 or cut >= len(text):
            continue
        first, second = text[:cut].strip(), text[cut:].strip()
        ratio = difflib.SequenceMatcher(None, first, second).ratio()
        if ratio > best_ratio:
            best_ratio = ratio

    if best_ratio > 0.90:
        # Dobel terkonfirmasi -> ambil paruh pertama saja
        return text[:mid].strip()
    return text

def strip_leading_abstract_header(text):
    """
    Buang kata 'Abstract'/'Abstrak'/'摘要' yang muncul sebagai HEADER di
    AWAL teks (bukan konten). Hanya di awal -- marker di tengah (pemisah
    bilingual) TIDAK disentuh, itu urusan split_bilingual/deteksi bilingual.
    """
    if not isinstance(text, str):
        return text
    # Buang di awal: "Abstract", "ABSTRAK", "Abstract:", "摘要", diikuti spasi/kolon
    text = re.sub(r"^\s*(ABSTRACT|ABSTRAK|Abstract|Abstrak|摘要)\s*[:：\-—–]?\s+", "", text)
    return text.strip()