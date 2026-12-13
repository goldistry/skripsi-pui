"""
app/preprocessing/translation/validate_translation.py

Validasi kualitas hasil preprocessing bahasa, DIPISAH jadi dua jalur
sesuai jenis prosesnya:

  1. Baris hasil EKSTRAKSI/SPLIT (split_bilingual otomatis ATAU ekstraksi
     manual via fix_untranslated_bilingual.py) -- tidak ada translasi
     genuine yang terjadi, cuma pemotongan teks. Risikonya adalah potongan
     salah tempat, BUKAN makna melenceng. Dicek pakai OVERLAP TEKS
     (murah, presisi tinggi utk masalah ini) -- TIDAK perlu SPECTER2.

  2. Baris hasil TRANSLATE GENUINE (Gemini benar2 menyusun ulang kalimat
     dari Indonesia ke Inggris). Risikonya makna melenceng. Dicek pakai
     cosine similarity SPECTER2 (proposal 7.4.6, jalur 1).

Jalur 2 (validasi manual pakar, proposal 7.4.6) HANYA relevan utk populasi
translate genuine -- pakar menilai akurasi terminologi TEKNIS TERJEMAHAN,
sedangkan baris ekstraksi tidak ada apa pun yang diterjemahkan utk dinilai
terminologinya.
"""

import difflib
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from specter2_embedder import Specter2Embedder

INPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_translated.csv"
OUTPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_validated.csv"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

STATUS_SUCCESS = "success"
KATA_KUNCI_EKSTRAKSI = ["split_bilingual", "diekstrak manual"]


def content_changed(original: str, translated: str) -> bool:
    a = str(original).strip() if pd.notna(original) else ""
    b = str(translated).strip() if pd.notna(translated) else ""
    return a != b


def is_extraction_row(translate_notes: str) -> bool:
    """True kalau baris ini hasil ekstraksi/split (bukan translate genuine),
    dikenali dari kata kunci di translate_notes."""
    notes = str(translate_notes).lower() if pd.notna(translate_notes) else ""
    return any(kw in notes for kw in KATA_KUNCI_EKSTRAKSI)


def compute_extraction_overlap(original: str, extracted: str) -> float:
    """
    Rasio overlap teks antara hasil ekstraksi dan teks asli -- pakai
    SequenceMatcher (bukan exact substring match) supaya tetap toleran
    thd sedikit perbedaan whitespace/tanda baca dari proses pembersihan
    marker, tapi tetap sensitif kalau ekstraksi genuinely menyimpang
    (mis. LLM menambah/mengubah kata saat "ekstraksi manual").
    """
    a = str(original) if pd.notna(original) else ""
    b = str(extracted) if pd.notna(extracted) else ""
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def split_populasi(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pisahkan baris yang berubah kontennya jadi 2 kelompok: ekstraksi vs translate genuine."""
    judul_berubah = df.apply(lambda r: content_changed(r["judul"], r["title_en"]), axis=1)
    abstrak_berubah = df.apply(lambda r: content_changed(r["abstract"], r["abstract_en"]), axis=1)
    mask_berubah = (df["translate_status"] == STATUS_SUCCESS) & (judul_berubah | abstrak_berubah)

    df_berubah = df[mask_berubah].copy()
    mask_ekstraksi = df_berubah["translate_notes"].apply(is_extraction_row)

    df_ekstraksi = df_berubah[mask_ekstraksi].copy()
    df_translate = df_berubah[~mask_ekstraksi].copy()
    return df_ekstraksi, df_translate


def validasi_ekstraksi(df_ekstraksi: pd.DataFrame) -> pd.DataFrame:
    """Jalur murah: cek overlap teks, TANPA SPECTER2."""
    if df_ekstraksi.empty:
        return df_ekstraksi

    df_ekstraksi["extraction_overlap"] = df_ekstraksi.apply(
        lambda r: compute_extraction_overlap(r["abstract"], r["abstract_en"]), axis=1
    )

    q1, q3 = df_ekstraksi["extraction_overlap"].quantile([0.25, 0.75])
    lower_bound = q1 - 1.5 * (q3 - q1)

    print(f"\n[Ekstraksi/Split] {len(df_ekstraksi)} baris -- distribusi overlap:")
    print(df_ekstraksi["extraction_overlap"].describe())
    print(f"Ambang batas (Q1 - 1.5*IQR): {lower_bound:.4f}")

    df_ekstraksi["perlu_cek_manual"] = df_ekstraksi["extraction_overlap"] < lower_bound
    print(f"Ditandai perlu cek manual: {df_ekstraksi['perlu_cek_manual'].sum()}")
    return df_ekstraksi


def validasi_translate(df_translate: pd.DataFrame) -> pd.DataFrame:
    """Jalur SPECTER2: cuma utk baris translate genuine."""
    if df_translate.empty:
        return df_translate

    print(f"\n[Translate genuine] {len(df_translate)} baris -- embedding SPECTER2...")
    embedder = Specter2Embedder()

    emb_original = embedder.embed(titles=df_translate["judul"].tolist(), abstracts=df_translate["abstract"].tolist())
    emb_translated = embedder.embed(titles=df_translate["title_en"].tolist(), abstracts=df_translate["abstract_en"].tolist())

    df_translate["translation_similarity"] = [
        cosine_similarity(emb_original[i:i+1], emb_translated[i:i+1])[0][0]
        for i in range(len(df_translate))
    ]

    q1, q3 = df_translate["translation_similarity"].quantile([0.25, 0.75])
    lower_bound = q1 - 1.5 * (q3 - q1)

    print("Distribusi translation_similarity:")
    print(df_translate["translation_similarity"].describe())
    print(f"Ambang batas (Q1 - 1.5*IQR): {lower_bound:.4f}")

    df_translate["perlu_cek_manual"] = df_translate["translation_similarity"] < lower_bound
    print(f"Ditandai perlu cek manual: {df_translate['perlu_cek_manual'].sum()}")
    return df_translate


def generate_manual_review_sample(df_translate: pd.DataFrame, n_sample: int = 30, random_state: int = 42) -> None:
    """
    Sample validasi PAKAR (proposal 7.4.6, jalur 2) -- HANYA dari populasi
    translate genuine. Baris ekstraksi tidak relevan utk dinilai akurasi
    terminologi terjemahan, krn tidak ada yang diterjemahkan.
    """
    kandidat = df_translate[df_translate["translation_similarity"].notna()].copy()
    if kandidat.empty:
        print("\nTidak ada kandidat translate genuine utk sample pakar.")
        return

    flagged = kandidat[kandidat["perlu_cek_manual"]]
    sisa = kandidat[~kandidat["perlu_cek_manual"]]
    n_flag = min(len(flagged), n_sample // 2)
    n_sisa = min(len(sisa), n_sample - n_flag)

    bagian = []
    if n_flag > 0:
        bagian.append(flagged.sample(n=n_flag, random_state=random_state))
    if n_sisa > 0:
        bagian.append(sisa.sample(n=n_sisa, random_state=random_state))
    sample = pd.concat(bagian) if bagian else kandidat.head(0)

    kolom = ["paper_id", "judul", "title_en", "abstract", "abstract_en", "translation_similarity", "perlu_cek_manual"]
    sample = sample[kolom].copy()
    sample["penilaian_terminologi"] = ""
    sample["catatan_pakar"] = ""

    out_path = REVIEW_DIR / "sample_validasi_manual_pakar.csv"
    sample.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSample pakar ({len(sample)} baris): {out_path}")


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")

    df_ekstraksi, df_translate = split_populasi(df)
    print(f"Total berubah: {len(df_ekstraksi) + len(df_translate)}")
    print(f"  - Ekstraksi/split (jalur overlap) : {len(df_ekstraksi)}")
    print(f"  - Translate genuine (jalur SPECTER2): {len(df_translate)}")

    df_ekstraksi = validasi_ekstraksi(df_ekstraksi)
    df_translate = validasi_translate(df_translate)

    df = df.merge(
        pd.concat([
            df_ekstraksi[["paper_id", "extraction_overlap", "perlu_cek_manual"]] if not df_ekstraksi.empty else pd.DataFrame(columns=["paper_id", "extraction_overlap", "perlu_cek_manual"]),
        ]).rename(columns={"perlu_cek_manual": "perlu_cek_manual_ekstraksi"}),
        on="paper_id", how="left"
    )
    df = df.merge(
        pd.concat([
            df_translate[["paper_id", "translation_similarity", "perlu_cek_manual"]] if not df_translate.empty else pd.DataFrame(columns=["paper_id", "translation_similarity", "perlu_cek_manual"]),
        ]).rename(columns={"perlu_cek_manual": "perlu_cek_manual_translate"}),
        on="paper_id", how="left"
    )

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nTersimpan: {OUTPUT_CSV}")

    generate_manual_review_sample(df_translate)


if __name__ == "__main__":
    main()