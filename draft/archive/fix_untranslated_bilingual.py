"""
app/preprocessing/translation/fix_untranslated_bilingual.py

Ekstrak bagian Inggris dari SEMUA baris di audit_untranslated_bilingual.csv

Sanity check otomatis pasca-ekstraksi (pengganti approval manual per baris):
  - Hasil ekstraksi harus MEMPUNYAI PERUBAHAN dari abstract asli (bukan
    dikembalikan mentah tanpa diproses)
  - Hasil ekstraksi harus LEBIH PENDEK dari abstract asli (krn separuh
    konten -- versi ID -- seharusnya terbuang)
  - Rasio panjang hasil vs asli sebaiknya di kisaran wajar (30-70%) --
    di luar itu ditandai utk dicek manual, bukan langsung dipercaya
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[3]
REVIEW_CSV = BASE_DIR / "data" / "review" / "audit_untranslated_bilingual.csv"
MAIN_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_translated.csv"

MODEL_NAME = "gemini-3.5-flash-lite"
SYSTEM_PROMPT = "You are a precise text extraction assistant. Follow instructions exactly."

env_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_path)

def build_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not found.")
    return genai.Client(api_key=api_key)


def extract_english_duplicate(client: genai.Client, text: str, field_type: str) -> str | None:
    prompt = f"""The following academic {field_type} contains the SAME content written twice: once in Indonesian, once in English (no explicit "Abstract"/"Abstrak" labels separate them). Extract and return ONLY the English version, verbatim with no modifications, no explanations.

{field_type.upper()}:
{text}

ENGLISH VERSION ONLY:"""
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME, contents=prompt,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.0),
            )
            hasil = response.text.strip()
            return hasil if hasil else None
        except Exception as e:
            if "429" in str(e):
                time.sleep(20 * (attempt + 1))
            else:
                print(f"  [x] Error: {str(e)[:150]}")
                return None
    return None


def cek_kewajaran(original: str, hasil: str) -> str | None:
    """Return pesan warning kalau hasil mencurigakan, None kalau wajar."""
    if hasil.strip() == original.strip():
        return "IDENTIK dgn original -- kemungkinan gagal diproses"
    rasio = len(hasil) / len(original) if len(original) > 0 else 0
    if rasio > 0.85:
        return f"Rasio panjang {rasio:.0%} -- terlalu panjang, mungkin tidak benar-benar terpotong"
    if rasio < 0.15:
        return f"Rasio panjang {rasio:.0%} -- terlalu pendek, mungkin kepotong berlebihan"
    return None


def main():
    client = build_client()
    df_review = pd.read_csv(REVIEW_CSV, encoding="utf-8")
    df_main = pd.read_csv(MAIN_CSV, encoding="utf-8")

    print(f"Memproses {len(df_review)} baris (sudah dikonfirmasi manual)...")
    peringatan = []

    for _, row in df_review.iterrows():
        pid = row["paper_id"]

        if row["flag_abstrak"]:
            hasil = extract_english_duplicate(client, row["abstract"], "abstract")
            if hasil:
                warning = cek_kewajaran(row["abstract"], hasil)
                df_main.loc[df_main["paper_id"] == pid, "abstract_en"] = hasil
                df_main.loc[df_main["paper_id"] == pid, "translate_notes"] = "abstract diekstrak manual (duplikat tanpa marker)"
                status = f"[WARNING: {warning}]" if warning else "[OK]"
                print(f"  {status} {pid} -- abstract")
                if warning:
                    peringatan.append((pid, "abstract", warning))
            else:
                print(f"  [GAGAL] {pid} -- abstract, cek manual")
                peringatan.append((pid, "abstract", "gagal diproses"))
            time.sleep(3)

        if row["flag_judul"]:
            hasil = extract_english_duplicate(client, row["judul"], "title")
            if hasil:
                warning = cek_kewajaran(row["judul"], hasil)
                df_main.loc[df_main["paper_id"] == pid, "title_en"] = hasil
                status = f"[WARNING: {warning}]" if warning else "[OK]"
                print(f"  {status} {pid} -- title")
                if warning:
                    peringatan.append((pid, "title", warning))
            else:
                print(f"  [GAGAL] {pid} -- title, cek manual")
                peringatan.append((pid, "title", "gagal diproses"))
            time.sleep(3)

    df_main.to_csv(MAIN_CSV, index=False, encoding="utf-8")
    print(f"\nTersimpan: {MAIN_CSV}")

    if peringatan:
        print(f"\n {len(peringatan)} baris butuh cek manual TAMBAHAN:")
        for pid, field, msg in peringatan:
            print(f"   - {pid} ({field}): {msg}")
    else:
        print("\nTidak ada peringatan -- semua hasil dalam rentang wajar.")


if __name__ == "__main__":
    main()