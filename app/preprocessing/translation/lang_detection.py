"""
app/preprocessing/translation/lang_detection.py

Analisis bahasa judul & abstrak via Gemini, dengan AUTO-SAVE per-batch + resume +
PRE-FILTER bilingual (fastText lokal). Abstrak berisiko bilingual diproses per-item
dgn prompt fokus; sisanya batch normal.

Input : data/publikasi/final/corpus_gabungan_tier.csv   (korpus final, 1 baris = 1 paper unik)
Output: data/publikasi/final/corpus_bahasa.csv          (semua baris; kolom bahasa hanya diisi utk layak_topik=True)

Perubahan dari versi lama:
  - Input = korpus final; BASE_DIR dicari otomatis (tak bergantung kedalaman folder).
  - Hanya baris layak_topik=True yang dikirim ke Gemini (yang lain TIDAK dibuang, cuma ditandai
    'tidak_diproses' -> tetap ada utk skor/analisis).
  - paper_id WAJIB ada & unik (tidak lagi membuat GARUDA_TEMP_ dari index: ID itu berubah tiap
    run dan bisa menimpa baris yang salah saat resume).
  - Resume aman: hasil lama dipakai ulang lewat HASH TEKS (judul/abstrak identik -> hasil sama),
    bukan sekadar 'file output sudah ada'. Hasil dari file lama (data_publikasi_with_language_detection.csv)
    juga dipakai ulang -> hemat kuota Gemini.
  - Kolom bool dibaca ulang dengan benar dari CSV ("True"/"False" string).
"""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import fasttext
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
load_dotenv(dotenv_path=BASE_DIR / ".env")

sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from language_utils import categorize_language  # noqa: E402

FINAL_DIR = BASE_DIR / "data" / "publikasi" / "final"
INPUT_PATH = FINAL_DIR / "corpus_gabungan_tier.csv"
OUTPUT_PATH = FINAL_DIR / "corpus_bahasa.csv"
# Hasil deteksi lama (pipeline sebelumnya) -> dipakai ulang kalau teksnya identik
OLD_RESULTS = [BASE_DIR / "data" / "publikasi" / "data_publikasi_with_language_detection.csv"]
FASTTEXT_MODEL = BASE_DIR / "models" / "lid.176.ftz"

MODEL_NAME = "gemini-3.5-flash-lite"
BATCH_SIZE = 20
SLEEP_BETWEEN_BATCH = 3
DEBUG = True

KOLOM_HASIL = ["bahasa_judul_asli", "bahasa_abstrak_asli", "bilingual_duplicate_abstrak",
               "duplicate_langs_abstrak"]
TIDAK_DIPROSES = "tidak_diproses"
GAGAL = "gagal_klasifikasi"

_VALID_LANG_CODE = re.compile(r"^[a-z]{2}$")

# Marker HEADER bilingual: "Abstract"/"Abstrak" yang berfungsi sbg penanda bagian:
#   (a) ALL-CAPS: "ABSTRACT" / "ABSTRAK" (nempel/tidak) -> "ABSTRAKMetode", "ABSTRACTThe"
#   (b) Title-case diikuti huruf KAPITAL langsung (spasi hilang) -> "AbstractThe", "ToddlerAbstrak—"
#   (c) diikuti tanda ":" atau "—" -> "Abstrak:", "Abstrak —"
# TIDAK menangkap kata biasa: "abstracts the", "thesis abstracts", "abstraction".
# Sengaja case-SENSITIVE: "Abstract"(judul bagian) vs "abstract"(kata biasa) dibedakan.
_MARKER_HEADER = re.compile(
    r"ABSTRAK|ABSTRACT"
    r"|(?:Abstrak|Abstract)(?=[A-Z一-鿿])"
    r"|(?:Abstrak|Abstract)\s*[:—–-]"
    r"|摘要|关键词|关键字"
    r"|(?:Kata\s+Kunci|Key\s?words?)\s*[:—–-]"
)
_HAN_CHAR = re.compile(r"[一-鿿]")

SYSTEM_PROMPT_TITLE = """You are a language classifier for an Indonesian academic institution's publication corpus. For each academic TITLE, return its ISO 639-1 two-letter language code (e.g. "id", "en", "zh", "fr").

RULES:
- Classify by the grammatical language of the words, NOT by subject matter. A title in English discussing Indonesia or Indonesian terms (e.g. "BISINDO") is still "en".
- Embedded foreign technical terms, method names, acronyms, or quoted work/program titles woven into a sentence (e.g. "Penerapan Technology Acceptance Model (TAM)...", or an English title quoting "Merdeka Belajar") do NOT change the language.

Respond with ONLY a valid JSON object mapping each input id to {"lang": "xx"}. No explanation, no markdown, no extra text.
"""

SYSTEM_PROMPT_ABSTRACT = """You are a language analyzer for an Indonesian academic institution's publication corpus. For each academic ABSTRACT, return a JSON object with three fields:

1. "lang": ISO 639-1 two-letter code of the DOMINANT language.
2. "bilingual_duplicate": true ONLY if the abstract contains the SAME content written twice in TWO DIFFERENT languages. Otherwise false.
3. "duplicate_langs": if true, list of the TWO DIFFERENT ISO codes (e.g. ["id","en"]). Must be different. If false, [].

RULES:
- Classify "lang" by sentence structure, not topic. English text about Indonesia is "en".
- Foreign terms, names, quoted work titles, or examples woven into sentences do NOT make it bilingual.
- bilingual_duplicate = true ONLY for two separate blocks conveying the SAME meaning in DIFFERENT languages.
- SAME-language repetition = NOT bilingual -> false.

Respond with ONLY a valid JSON object mapping each id to {"lang": "xx", "bilingual_duplicate": bool, "duplicate_langs": [...]}. No markdown, no extra text.
"""

SYSTEM_PROMPT_ABSTRACT_FOCUS = """You are carefully analyzing ONE academic abstract SUSPECTED to be bilingual (same content written twice in two different languages -- common in Indonesian journals: an English version followed by an Indonesian version, or vice versa, sometimes separated by markers like "ABSTRAK", "Kata Kunci", "摘要", or with the separator glued to a word without space).

Examine the WHOLE text from start to end. Return a JSON object:
1. "lang": ISO 639-1 code of the dominant language.
2. "bilingual_duplicate": true if it genuinely contains the SAME content in TWO DIFFERENT languages (two full versions). false if actually one language (foreign names/terms/quotes inside one language do NOT count).
3. "duplicate_langs": if true, the two DIFFERENT ISO codes (e.g. ["id","en"], ["id","zh"]). Must be two different codes. If false, [].

Respond with ONLY a valid JSON object: {"lang": "xx", "bilingual_duplicate": bool, "duplicate_langs": [...]}. No markdown, no extra text.
"""


# ─────────────────────────────────────────────
# UTILITAS
# ─────────────────────────────────────────────
def build_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(f"GEMINI_API_KEY tidak ditemukan (terminal maupun {BASE_DIR / '.env'}).")
    print(f"GEMINI_API_KEY terbaca ({api_key[:4]}...{api_key[-2:]})")
    return genai.Client(api_key=api_key)


def is_true(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def blank(v) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip().lower() in ("", "nan", "none")


def text_key(teks) -> str:
    """Hash teks yang dinormalisasi (spasi & huruf besar-kecil). Teks identik -> hasil bahasa identik."""
    t = re.sub(r"\s+", " ", str(teks or "")).strip().lower()
    return hashlib.md5(t.encode("utf-8")).hexdigest() if t else ""


def perlu_proses(v) -> bool:
    return blank(v) or str(v) == GAGAL


# ─────────────────────────────────────────────
# PRE-FILTER (fastText lokal)
# ─────────────────────────────────────────────
def _ft_lang(model, text: str) -> str:
    t = text.replace("\n", " ").strip()
    if not t:
        return ""
    label, _ = model.predict(t, k=1)
    return label[0].replace("__label__", "")


def _has_midtext_marker(text: str) -> bool:
    """True kalau ada marker HEADER bilingual di TENGAH teks (zona 15%-88%).
    Marker di awal = header normal 1 bahasa; di akhir = penutup; di tengah = pemisah dua versi."""
    n = len(text)
    if n < 200:
        return False
    start_zone, end_zone = int(n * 0.15), int(n * 0.88)
    return any(start_zone <= m.start() <= end_zone for m in _MARKER_HEADER.finditer(text))


def is_bilingual_suspect(model, text: str) -> bool:
    if not isinstance(text, str) or len(text) < 200:
        return False
    if _has_midtext_marker(text) or _HAN_CHAR.search(text):
        return True
    n = len(text)
    return _ft_lang(model, text[: n // 4]) != _ft_lang(model, text[-(n // 4):])


# ─────────────────────────────────────────────
# PARSING RESPONS
# ─────────────────────────────────────────────
def _strip_markdown_json(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()


def _parse_response(raw: str):
    result = json.loads(_strip_markdown_json(raw))
    if isinstance(result, list):
        converted = {str(item.pop("id")): item for item in result if isinstance(item, dict) and "id" in item}
        if converted:
            result = converted
    return result


def _is_rate_limit(es: str) -> bool:
    return "429" in es or "RESOURCE_EXHAUSTED" in es or "quota" in es.lower() or "rate" in es.lower()


def _is_server_busy(es: str) -> bool:
    """503/500/overloaded = server Gemini sibuk (bukan salah kita). Tunggu lebih lama, jangan pecah per-item."""
    es_l = es.lower()
    return any(k in es for k in ("503", "500", "UNAVAILABLE", "INTERNAL", "DEADLINE")) or "overloaded" in es_l \
        or "high demand" in es_l


def _jeda_error(es: str, attempt: int) -> int:
    if _is_server_busy(es):
        return min(30 * (2 ** attempt), 240)     # 30, 60, 120, 240 detik
    if _is_rate_limit(es):
        return 20 * (attempt + 1)
    return 5


class ServerSibuk(Exception):
    """Dilempar kalau server Gemini terus sibuk -> program berhenti rapi (progres sudah tersimpan)."""


_gagal_beruntun = {"n": 0}
MAKS_GAGAL_BERUNTUN = 3   # batch berturut-turut gagal krn server sibuk -> berhenti, jalankan ulang nanti


# ─────────────────────────────────────────────
# CORE
# ─────────────────────────────────────────────
def _call_batch(client, batch, system_prompt, validate_fn, max_retries=4):
    prompt_lines = [f'<item id="{pid}">{text}</item>' for pid, text in batch.items()]
    user_prompt = "Analyze each of the following:\n\n" + "\n".join(prompt_lines)
    sibuk = False
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME, contents=user_prompt,
                config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.0,
                                                   response_mime_type="application/json"))
            raw = response.text.strip()
            if DEBUG and attempt == 0:
                print(f"  [DEBUG] raw (120): {raw[:120]!r}")
            result = _parse_response(raw)
            if not isinstance(result, dict):
                print(f"  [!] Bukan JSON object ({type(result).__name__}), attempt {attempt + 1}.")
                continue
            if set(result.keys()) != set(batch.keys()):
                print(f"  [!] Keys mismatch, attempt {attempt + 1}.")
                continue
            invalid = validate_fn(result)
            if invalid:
                print(f"  [!] Nilai tidak valid, attempt {attempt + 1}: {list(invalid.keys())}")
                continue
            _gagal_beruntun["n"] = 0
            return result
        except Exception as e:  # noqa: BLE001 (JSONDecodeError termasuk)
            es = str(e)
            sibuk = _is_server_busy(es)
            jeda = _jeda_error(es, attempt)
            print(f"  [x] Error attempt {attempt + 1}: {es[:120]} -> tunggu {jeda} dtk")
            time.sleep(jeda)
    if sibuk:
        _gagal_beruntun["n"] += 1
        if _gagal_beruntun["n"] >= MAKS_GAGAL_BERUNTUN:
            raise ServerSibuk()
    return None


def _call_single(client, pid, text, system_prompt, validate_fn, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME, contents=f"ABSTRACT:\n{text}",
                config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.0,
                                                   response_mime_type="application/json"))
            result = _parse_response(response.text.strip())
            if not isinstance(result, dict) or validate_fn({pid: result}):
                continue
            _gagal_beruntun["n"] = 0
            return result
        except Exception as e:  # noqa: BLE001
            es = str(e)
            jeda = _jeda_error(es, attempt)
            print(f"  [x] Error single {pid}, attempt {attempt + 1}: {es[:100]} -> tunggu {jeda} dtk")
            time.sleep(jeda)
            if _is_server_busy(es) and attempt == max_retries - 1:
                _gagal_beruntun["n"] += 1
                if _gagal_beruntun["n"] >= MAKS_GAGAL_BERUNTUN:
                    raise ServerSibuk()
    return None


def _validate_title(result):
    return {k: v for k, v in result.items()
            if not (isinstance(v, dict) and isinstance(v.get("lang"), str) and _VALID_LANG_CODE.match(v["lang"]))}


def _validate_abstract(result):
    bad = {}
    for k, v in result.items():
        if (not isinstance(v, dict)
                or not (isinstance(v.get("lang"), str) and _VALID_LANG_CODE.match(v.get("lang", "")))
                or not isinstance(v.get("bilingual_duplicate"), bool)
                or not isinstance(v.get("duplicate_langs"), list)):
            bad[k] = v
    return bad


def _batch_with_fallback(client, batch, system_prompt, validate_fn, failure_value):
    result = _call_batch(client, batch, system_prompt, validate_fn)
    if result is not None:
        return result
    if _gagal_beruntun["n"] > 0:
        # gagal karena server sibuk -> pecah per-item cuma buang kuota; tandai gagal, diulang saat run berikut
        print(f"  [!] Batch gagal (server sibuk) -- {len(batch)} item ditandai gagal, diulang saat run berikutnya")
        return {pid: failure_value for pid in batch}
    print(f"  [!] Batch gagal -- fallback per-item ({len(batch)} item)")
    out = {}
    for pid, text in batch.items():
        single = _call_batch(client, {pid: text}, system_prompt, validate_fn, max_retries=2)
        out[pid] = single[pid] if single is not None else failure_value
        time.sleep(2)
    return out


# ─────────────────────────────────────────────
# PROCESS
# ─────────────────────────────────────────────
def _write_abstract_result(df, idx, v):
    lang = v.get("lang", GAGAL)
    bil = v.get("bilingual_duplicate", False)
    dup = v.get("duplicate_langs", [])
    if bil and len(dup) == 2 and dup[0] == dup[1]:
        bil, dup = False, []
    df.at[idx, "bahasa_abstrak_asli"] = lang
    df.at[idx, "bilingual_duplicate_abstrak"] = bool(bil)
    df.at[idx, "duplicate_langs_abstrak"] = ";".join(dup)


def process_titles(client, df, target):
    todo = df.index[target & df["bahasa_judul_asli"].apply(perlu_proses) & (df["judul"].str.strip() != "")]
    if not len(todo):
        print("=== JUDUL: sudah selesai, skip ===")
        return df
    print(f"=== JUDUL ({len(todo)} belum) ===")
    idx_of = dict(zip(df.loc[todo, "paper_id"], todo))
    ids = list(idx_of)
    for i in range(0, len(ids), BATCH_SIZE):
        batch = {pid: df.at[idx_of[pid], "judul"] for pid in ids[i:i + BATCH_SIZE]}
        res = _batch_with_fallback(client, batch, SYSTEM_PROMPT_TITLE, _validate_title, {"lang": GAGAL})
        for pid, v in res.items():
            df.at[idx_of[pid], "bahasa_judul_asli"] = v.get("lang", GAGAL)
        df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
        print(f"  [judul] {min(i + BATCH_SIZE, len(ids))}/{len(ids)} (saved)")
        time.sleep(SLEEP_BETWEEN_BATCH)
    return df


def process_abstracts(client, df, ft_model, target):
    todo = df.index[target & df["bahasa_abstrak_asli"].apply(perlu_proses) & (df["abstract"].str.strip() != "")]
    if not len(todo):
        print("\n=== ABSTRAK: sudah selesai, skip ===")
        return df
    idx_of = dict(zip(df.loc[todo, "paper_id"], todo))
    suspect_ids, normal_ids = [], []
    for pid, idx in idx_of.items():
        (suspect_ids if is_bilingual_suspect(ft_model, df.at[idx, "abstract"]) else normal_ids).append(pid)
    print(f"\n=== ABSTRAK: {len(normal_ids)} normal (batch) + {len(suspect_ids)} suspect (per-item) ===")

    gagal_v = {"lang": GAGAL, "bilingual_duplicate": False, "duplicate_langs": []}
    for i in range(0, len(normal_ids), BATCH_SIZE):
        batch = {pid: df.at[idx_of[pid], "abstract"] for pid in normal_ids[i:i + BATCH_SIZE]}
        res = _batch_with_fallback(client, batch, SYSTEM_PROMPT_ABSTRACT, _validate_abstract, gagal_v)
        for pid, v in res.items():
            _write_abstract_result(df, idx_of[pid], v)
        df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
        print(f"  [abstrak-normal] {min(i + BATCH_SIZE, len(normal_ids))}/{len(normal_ids)} (saved)")
        time.sleep(SLEEP_BETWEEN_BATCH)

    for k, pid in enumerate(suspect_ids, 1):
        v = _call_single(client, pid, df.at[idx_of[pid], "abstract"], SYSTEM_PROMPT_ABSTRACT_FOCUS,
                         _validate_abstract) or gagal_v
        _write_abstract_result(df, idx_of[pid], v)
        df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
        print(f"  [abstrak-suspect] {k}/{len(suspect_ids)} {pid} bil={v.get('bilingual_duplicate')} (saved)")
        time.sleep(SLEEP_BETWEEN_BATCH)
    return df


# ─────────────────────────────────────────────
# PERSIAPAN DATA + PAKAI ULANG HASIL LAMA
# ─────────────────────────────────────────────
def load_input() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH, dtype=str, keep_default_na=False).astype(object)
    pd.crosstab(df["layak_topik"], df["abstract"].str.strip() == "")
    df["paper_id"] = df["paper_id"].astype(str).str.strip()
    kosong = df["paper_id"].str.lower().isin(["", "nan", "none", "<na>"])
    if kosong.any():
        raise SystemExit(f"{int(kosong.sum())} baris tanpa paper_id di {INPUT_PATH} -> perbaiki di tahap merge dulu.")
    dup = df["paper_id"].duplicated(keep=False)
    if dup.any():
        raise SystemExit(f"paper_id duplikat: {sorted(df.loc[dup, 'paper_id'].unique())[:10]} -> perbaiki dulu.")
    for c in ["judul", "abstract"]:
        df[c] = df[c].fillna("").astype(str)
    for c in KOLOM_HASIL:
        df[c] = None
    return df


def reuse_results(df: pd.DataFrame, target) -> None:
    """Isi hasil dari checkpoint (OUTPUT_PATH) + file lama, dicocokkan lewat hash teks."""
    judul_map, abs_map = {}, {}
    sumber = [p for p in [OUTPUT_PATH, *OLD_RESULTS] if p.exists()]
    for p in sumber:
        old = pd.read_csv(p, dtype=str, keep_default_na=False)
        if not {"judul", "abstract"}.issubset(old.columns):
            continue
        for _, r in old.iterrows():
            kj = text_key(r["judul"])
            bj = r.get("bahasa_judul_asli", "")
            if kj and _VALID_LANG_CODE.match(str(bj)) and kj not in judul_map:
                judul_map[kj] = bj
            ka = text_key(r["abstract"])
            ba = r.get("bahasa_abstrak_asli", "")
            if ka and _VALID_LANG_CODE.match(str(ba)) and ka not in abs_map:
                abs_map[ka] = (ba, is_true(r.get("bilingual_duplicate_abstrak", "")),
                               r.get("duplicate_langs_abstrak", ""))
        print(f"  hasil lama dibaca: {p.name}")
    n_j = n_a = 0
    for idx in df.index[target]:
        kj = text_key(df.at[idx, "judul"])
        if kj in judul_map:
            df.at[idx, "bahasa_judul_asli"] = judul_map[kj]
            n_j += 1
        ka = text_key(df.at[idx, "abstract"])
        if ka in abs_map:
            lang, bil, dup = abs_map[ka]
            df.at[idx, "bahasa_abstrak_asli"] = lang
            df.at[idx, "bilingual_duplicate_abstrak"] = bil
            df.at[idx, "duplicate_langs_abstrak"] = dup
            n_a += 1
    print(f"  dipakai ulang: judul {n_j}, abstrak {n_a} (tidak perlu dikirim ke Gemini lagi)")


def main():
    print(f"INPUT : {INPUT_PATH}\nOUTPUT: {OUTPUT_PATH}")
    df = load_input()
    if "layak_topik" not in df.columns:
        raise SystemExit("Kolom layak_topik tidak ada -> jalankan merge_three_sources.py versi terbaru.")
    target = df["layak_topik"].apply(is_true)
    print(f"Total {len(df)} paper | layak_topik=True: {int(target.sum())} (hanya ini yang diproses)")

    reuse_results(df, target)
    for c in ["bahasa_judul_asli", "bahasa_abstrak_asli"]:
        df.loc[~target, c] = TIDAK_DIPROSES
    df["category_bahasa"] = df["abstract"].apply(categorize_language)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    client = build_client()
    print("Memuat model fastText...")
    ft_model = fasttext.load_model(str(FASTTEXT_MODEL))

    try:
        df = process_titles(client, df, target)
        df = process_abstracts(client, df, ft_model, target)
    except ServerSibuk:
        df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
        raise SystemExit(f"\n[STOP] Server Gemini sibuk {MAKS_GAGAL_BERUNTUN} batch berturut-turut (503). "
                         f"Progres tersimpan di {OUTPUT_PATH}.\n"
                         f"Jalankan ulang beberapa menit/jam lagi -> otomatis lanjut dari yang belum.")

    t = df[target]
    print("\n--- Distribusi bahasa JUDUL (layak_topik) ---")
    print(t["bahasa_judul_asli"].value_counts(dropna=False).to_string())
    print("\n--- Distribusi bahasa ABSTRAK (layak_topik) ---")
    print(t["bahasa_abstrak_asli"].value_counts(dropna=False).to_string())
    bil = t["bilingual_duplicate_abstrak"].apply(is_true)
    print(f"\n--- bilingual_duplicate: {int(bil.sum())} ---")
    print(t.loc[bil, "duplicate_langs_abstrak"].value_counts().to_string())
    n_gagal = int((t["bahasa_judul_asli"] == GAGAL).sum() + (t["bahasa_abstrak_asli"] == GAGAL).sum())
    if n_gagal:
        print(f"\n[!] {n_gagal} klasifikasi gagal -> jalankan ulang (hanya yang gagal yang dikirim lagi).")

    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()