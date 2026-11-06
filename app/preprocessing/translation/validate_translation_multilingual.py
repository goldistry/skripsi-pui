"""
app/preprocessing/translation/validate_translation_multilingual.py

Validasi PEMBANDING menggunakan LaBSE (multilingual, lintas-bahasa) di
samping validasi utama SPECTER2 (validate_translation.py). LaBSE dipilih
krn dirancang khusus utk perbandingan semantik lintas-bahasa (dilatih pada
miliaran pasangan kalimat terjemahan) -- berbeda dari SPECTER2 yang
English-centric.

CAKUPAN: HANYA baris translate GENUINE (translation_similarity tidak
kosong, hasil dari validate_translation.py) -- SAMA SEPERTI SPECTER2,
baris hasil ekstraksi/split TIDAK relevan divalidasi lintas-bahasa krn
tidak ada translasi yg terjadi (teks Inggris-nya sudah asli sejak awal,
bukan hasil translasi dari apa pun).

Hasil dipakai utk cross-check: baris yang SPECTER2 anggap outlier tapi
LaBSE anggap wajar atau sebaliknya, diprioritaskan utk validasi manual
pakar, krn itu sinyal ketidaksepakatan antar metode.
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from multilingual_embedder import MultilingualEmbedder

INPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_validated.csv"  # output validate_translation.py
OUTPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_validated_v2.csv"


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")

    # HANYA baris translate genuine -- ditandai lewat translation_similarity
    # yang terisi (kosong/NaN utk baris ekstraksi, krn validate_translation.py
    # tidak pernah menghitung SPECTER2 utk populasi itu).
    df_translate = df[df["translation_similarity"].notna()].copy()
    print(f"Baris translate genuine (divalidasi LaBSE): {len(df_translate)}")
    print(f"Baris ekstraksi/split (DIKECUALIKAN, tidak relevan): "
          f"{df['perlu_cek_manual_ekstraksi'].notna().sum()}")

    if df_translate.empty:
        print("Tidak ada baris translate genuine -- lewati validasi LaBSE.")
        return

    embedder = MultilingualEmbedder()

    emb_original = embedder.embed(
        titles=df_translate["judul"].tolist(), abstracts=df_translate["abstract"].tolist()
    )
    emb_translated = embedder.embed(
        titles=df_translate["title_en"].tolist(), abstracts=df_translate["abstract_en"].tolist()
    )

    similarities = [
        cosine_similarity(emb_original[i:i + 1], emb_translated[i:i + 1])[0][0]
        for i in range(len(df_translate))
    ]
    df_translate["translation_similarity_labse"] = similarities

    df = df.merge(
        df_translate[["paper_id", "translation_similarity_labse"]],
        on="paper_id", how="left"
    )

    print("\nDistribusi similarity LaBSE:")
    print(df["translation_similarity_labse"].dropna().describe())

    both = df.dropna(subset=["translation_similarity", "translation_similarity_labse"])
    korelasi = both["translation_similarity"].corr(both["translation_similarity_labse"])
    print(f"\nKorelasi SPECTER2 vs LaBSE: {korelasi:.3f}")
    print("(korelasi tinggi -> kedua metode sepakat, memperkuat kepercayaan hasil;")
    print(" korelasi rendah -> perlu ditelusuri baris mana yang tidak sepakat)")

    # Baris yg tidak sepakat: satu metode anggap outlier, satu tidak
    labse_lower_bound = both["translation_similarity_labse"].quantile(0.25) - 1.5 * (
        both["translation_similarity_labse"].quantile(0.75) - both["translation_similarity_labse"].quantile(0.25)
    )
    both = both.copy()
    both["outlier_labse"] = both["translation_similarity_labse"] < labse_lower_bound
    tidak_sepakat = both[both["perlu_cek_manual_translate"] != both["outlier_labse"]]
    print(f"\nBaris SPECTER2 & LaBSE TIDAK sepakat soal status outlier: {len(tidak_sepakat)}")
    if not tidak_sepakat.empty:
        print(tidak_sepakat[["paper_id", "translation_similarity", "translation_similarity_labse"]].to_string(index=False))

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nTersimpan: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()