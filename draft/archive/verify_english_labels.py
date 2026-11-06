"""
app/preprocessing/translation/verify_english_labels.py

Alat PENEMUAN sekali-pakai: verifikasi ulang baris yang dilabeli "en" oleh
lang_detection.py. Baris "en" adalah SATU-SATUNYA yang di-skip translate,
jadi kalau ada yang salah label (sebenarnya id / campur), ia lolos ke
topic modeling sebagai teks non-English mentah = noise. Ini titik paling
berisiko, maka diverifikasi ulang secara khusus.

Bertanya ke Gemini dengan sudut BERBEDA dari lang_detection: bukan "bahasa
apa" tapi "benarkah ini English MURNI, atau ada porsi bahasa lain?". Sudut
berbeda lebih efektif menangkap kesalahan daripada mengulang pertanyaan sama.

Output: CSV kandidat yang MERAGUKAN utk diverifikasi manual & dimasukkan ke
apply_manual_override.py. TIDAK mengubah data langsung.
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[3]
env_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_path)

DATA_PATH = BASE_DIR / "data" / "publikasi" / "data_publikasi_dengan_deteksi_bahasa.csv"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "gemini-3.5-flash-lite"
BATCH_SIZE = 20
SLEEP_BETWEEN_BATCH = 3

SYSTEM_PROMPT = """You are verifying whether academic texts are written in PURE English. Each text was previously labeled as English -- your job is to double-check and catch mistakes.

For each text, return a JSON object with:
- "verdict": one of:
    "pure_en"    -> the text is entirely (or almost entirely) English. Foreign proper nouns, place names, or a few technical terms are still "pure_en".
    "not_en"     -> the text is actually mostly a NON-English language (e.g. Indonesian) that was mislabeled.
    "mixed"      -> the text genuinely contains substantial blocks of BOTH English and another language (e.g. an English part AND an Indonesian part).
- "other_lang": if verdict is "not_en" or "mixed", the ISO 639-1 code of the other language (e.g. "id", "zh"). If "pure_en", empty string "".

RULES:
- Judge by the language the SENTENCES are written in, not the topic. English text about Indonesia is "pure_en".
- A few Indonesian proper nouns/names inside English sentences = still "pure_en".
- Only "not_en" or "mixed" if there are real non-English SENTENCES/CLAUSES.

Respond with ONLY a valid JSON object mapping each input id to {"verdict": "...", "other_lang": "..."}. No explanation, no markdown.
"""


def build_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not found.")
    return genai.Client(api_key=api_key)


def verify_batch(client, batch, max_retries=3):
    prompt_lines = [f'<item id="{pid}">{text}</item>' for pid, text in batch.items()]
    user_prompt = "Verify each of the following:\n\n" + "\n".join(prompt_lines)
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME, contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT, temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            result = json.loads(response.text.strip())
            if not isinstance(result, dict) or set(result.keys()) != set(batch.keys()):
                continue
            if not all(isinstance(v, dict) and v.get("verdict") in ("pure_en", "not_en", "mixed")
                       for v in result.values()):
                continue
            return result
        except Exception as e:
            es = str(e)
            if "429" in es or "RESOURCE_EXHAUSTED" in es:
                time.sleep(20 * (attempt + 1))
            else:
                print(f"  [x] Error: {es[:150]}")
    return {pid: {"verdict": "gagal", "other_lang": ""} for pid in batch.keys()}


def verify_column(client, df, text_col, label_col):
    """Verifikasi baris yg label_col == 'en' DAN belum ditandai bilingual.
    Yang sudah bilingual_duplicate=True dikecualikan -- statusnya sudah jelas,
    tidak perlu diverifikasi ulang."""
    subset = df[
        (df[label_col] == "en")
        & (df["bilingual_duplicate_abstrak"] != True)   # <-- kecualikan yg sudah bilingual
    ]
    id_to_text = dict(zip(subset["paper_id"], subset[text_col].fillna("")))
    ids = list(id_to_text.keys())
    print(f"Verifikasi {len(ids)} baris berlabel 'en' (non-bilingual) pada kolom '{text_col}'...")

    hasil = {}
    for i in range(0, len(ids), BATCH_SIZE):
        batch = {pid: id_to_text[pid] for pid in ids[i:i + BATCH_SIZE]}
        hasil.update(verify_batch(client, batch))
        print(f"  {min(i+BATCH_SIZE, len(ids))}/{len(ids)} done")
        time.sleep(SLEEP_BETWEEN_BATCH)
    return hasil


def main():
    client = build_client()
    df = pd.read_csv(DATA_PATH, encoding="utf-8")

    print("=== Verifikasi JUDUL berlabel 'en' ===")
    hasil_judul = verify_column(client, df, "judul", "bahasa_judul_asli")

    print("\n=== Verifikasi ABSTRAK berlabel 'en' ===")
    hasil_abstrak = verify_column(client, df, "abstract", "bahasa_abstrak_asli")

    # Kumpulkan yang MERAGUKAN (bukan pure_en) -> perlu cek manual
    rows = []
    for pid, v in hasil_judul.items():
        if v["verdict"] != "pure_en":
            r = df[df["paper_id"] == pid].iloc[0]
            rows.append({"paper_id": pid, "field": "judul", "verdict": v["verdict"],
                         "other_lang": v["other_lang"], "teks": str(r["judul"])[:200]})
    for pid, v in hasil_abstrak.items():
        if v["verdict"] != "pure_en":
            r = df[df["paper_id"] == pid].iloc[0]
            rows.append({"paper_id": pid, "field": "abstract", "verdict": v["verdict"],
                         "other_lang": v["other_lang"], "teks": str(r["abstract"])[:300]})

    df_flag = pd.DataFrame(rows)
    out_path = REVIEW_DIR / "verify_english_flagged.csv"
    df_flag.to_csv(out_path, index=False, encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"Baris berlabel 'en' tapi MERAGUKAN: {len(df_flag)}")
    if not df_flag.empty:
        print(df_flag["verdict"].value_counts().to_string())
    print(f"Tersimpan: {out_path}")
    print("Buka file ini, cek manual. Yang benar salah -> masukkan ke apply_manual_override.py")


if __name__ == "__main__":
    main()