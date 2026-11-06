"""
app/preprocessing/cleaning_data/find_content_duplicates.py

Cari SEMUA kandidat duplikat konten (paper sama terindeks >1x dgn DOI beda/
kosong) secara sistematis -- tidak mengandalkan "yang kebetulan ketangkap
mata". Membandingkan tiap pasang berdasarkan kemiripan judul & abstrak.

Output: CSV daftar pasangan kandidat + skor, utk DIVERIFIKASI MANUAL.
TIDAK menghapus apa pun -- cuma menemukan kandidat. Yang terkonfirmasi
dimasukkan ke CONTENT_DUPLICATE_TO_REMOVE di clean_corpus.py.

Strategi 2 layer supaya efisien (tidak membandingkan 2634x2634 penuh):
  1. Blocking: kelompokkan dulu by judul yang dinormalkan (huruf kecil,
     tanpa tanda baca). Pasangan dgn awalan judul mirip jadi kandidat.
  2. Skoring: hitung kemiripan abstrak (SequenceMatcher) utk tiap kandidat.
"""

import difflib
import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
INPUT_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_dengan_deteksi_bahasa.csv"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_CSV = REVIEW_DIR / "content_duplicate_candidates.csv"

# Ambang -- sengaja agak longgar utk MENEMUKAN kandidat (recall tinggi);
# keputusan final tetap manual. Jangan terlalu ketat, nanti duplikat lolos.
TITLE_SIM_THRESHOLD = 0.80      # kemiripan judul minimum utk jadi kandidat
ABSTRACT_SIM_THRESHOLD = 0.85   # kemiripan abstrak minimum utk jadi kandidat


def normalize_text(t: str) -> str:
    if not isinstance(t, str):
        return ""
    t = t.lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    df = df.reset_index(drop=True)

    df["_judul_norm"] = df["judul"].apply(normalize_text)
    df["_abstract_norm"] = df["abstract"].apply(normalize_text)

    # --- Blocking: kelompokkan by 40 karakter pertama judul ternormalisasi ---
    # Duplikat (termasuk judul terpotong) hampir pasti berbagi awalan judul.
    # Ini memangkas jumlah perbandingan drastis dibanding all-pairs.
    df["_block"] = df["_judul_norm"].str[:40]

    candidates = []
    for block_key, group in df.groupby("_block"):
        if len(group) < 2 or block_key == "":
            continue
        rows = group.to_dict("records")
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                title_sim = sim(a["_judul_norm"], b["_judul_norm"])
                abs_sim = sim(a["_abstract_norm"], b["_abstract_norm"])
                # Kandidat kalau judul ATAU abstrak sangat mirip
                if title_sim >= TITLE_SIM_THRESHOLD or abs_sim >= ABSTRACT_SIM_THRESHOLD:
                    penulis_sama = str(a.get("penulis", "")).strip() == str(b.get("penulis", "")).strip()
                    candidates.append({
                        "paper_id_1": a["paper_id"], "paper_id_2": b["paper_id"],
                        "title_sim": round(title_sim, 3),
                        "abstract_sim": round(abs_sim, 3),
                        "penulis_sama": penulis_sama,
                        "sitasi_1": a.get("total_kutipan"), "sitasi_2": b.get("total_kutipan"),
                        "doi_1": a.get("doi"), "doi_2": b.get("doi"),
                        "judul_1": str(a["judul"])[:80], "judul_2": str(b["judul"])[:80],
                    })

    df_cand = pd.DataFrame(candidates)
    if df_cand.empty:
        print("Tidak ada kandidat duplikat konten ditemukan.")
        return

    df_cand = df_cand.sort_values("abstract_sim", ascending=False)
    df_cand.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print(f"Ditemukan {len(df_cand)} pasangan KANDIDAT duplikat konten.")
    print(f"Tersimpan: {OUTPUT_CSV}")
    print("\nRingkasan (abstract_sim tertinggi):")
    print(df_cand.head(30)[["paper_id_1", "paper_id_2", "title_sim", "abstract_sim", "penulis_sama"]].to_string(index=False))
    print("\nWAJIB cek manual tiap pasangan sebelum masukkan ke daftar hapus.")
    print("Perhatikan: abstract_sim tinggi + penulis_sama = hampir pasti duplikat.")
    print("abstract_sim ~0.85-0.90 bisa jadi versi extended (BEDA paper) -- cek teliti.")


if __name__ == "__main__":
    main()