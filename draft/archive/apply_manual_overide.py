"""
app/preprocessing/translation/apply_manual_override.py

Koreksi manual TERDOKUMENTASI atas hasil lang_detection.py, berdasarkan
verifikasi manual. Bukan edit CSV diam-diam -- override eksplisit dalam
pipeline supaya tetap reprodusibel & auditable.

Dijalankan SETELAH lang_detection.py, SEBELUM translate.py.

Dua jenis koreksi:
  1. LANG_OVERRIDE      -> perbaiki label bahasa yang salah (kode 2: id
     terbaca en atau sebaliknya). Bisa koreksi judul, abstrak, atau keduanya.
  2. BILINGUAL_OVERRIDE -> perbaiki flag bilingual yang tak terdeteksi
     (kode 1: abstrak duplikat 2 bahasa tapi lolos deteksi otomatis).

Tiap entri WAJIB punya alasan (tercatat di komentar) -- ini dilaporkan di
metodologi sebagai lapisan validasi manual atas klasifikasi otomatis.

Input & Output: data_publikasi_dengan_deteksi_bahasa.csv (ditimpa in-place).
"""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_PATH = BASE_DIR / "data" / "publikasi" / "data_publikasi_dengan_deteksi_bahasa.csv"
LOG_DIR = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# KODE 2: koreksi label bahasa yang salah
# ─────────────────────────────────────────────
# Format: paper_id -> {kolom: nilai_benar}
# Kolom yang bisa dikoreksi: "bahasa_judul_asli", "bahasa_abstrak_asli"
# Isi HANYA kolom yang perlu dikoreksi (yang benar biarkan tidak disebut).
LANG_OVERRIDE = {
    # contoh (GANTI dgn hasil verifikasi manual Anda):
    # "W3138505146": {"bahasa_abstrak_asli": "id"},   # terdeteksi en, sebenarnya id
    # "W4390945151": {"bahasa_judul_asli": "id"},      # terdeteksi en, sebenarnya id
}


# ─────────────────────────────────────────────
# KODE 1: koreksi flag bilingual yang tak terdeteksi
# ─────────────────────────────────────────────
# Format: paper_id -> {"bilingual_duplicate": bool, "duplicate_langs": "id;en"}
# Utk abstrak yang SEBENARNYA duplikat 2 bahasa tapi lolos deteksi otomatis.
# duplicate_langs pakai format string dipisah ";" (mis. "id;en", "id;zh").
# Kalau tidak ada English (mis. "id;zh"), translate.py otomatis translate
# penuh (bukan ekstrak) -- pastikan duplicate_langs diisi benar.
BILINGUAL_OVERRIDE = {
    # contoh (GANTI dgn hasil verifikasi manual Anda):
    # "W3198873698": {"bilingual_duplicate": True, "duplicate_langs": "id;en"},
    # "W3187582342": {"bilingual_duplicate": True, "duplicate_langs": "id;zh"},
}

# Sekaligus: koreksi FALSE-POSITIVE (LLM tandai bilingual padahal bukan).
# Format: paper_id -> False (set bilingual_duplicate jadi False)
BILINGUAL_FALSE_POSITIVE = {
    # "W4307630648": False,  # id;id
    # "W4328010604": False,  # en;en
}


def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    log_rows = []

    # --- KODE 2: label bahasa ---
    for pid, corrections in LANG_OVERRIDE.items():
        mask = df["paper_id"] == pid
        if not mask.any():
            print(f"LANG_OVERRIDE: {pid} tidak ditemukan.")
            continue
        for col, new_val in corrections.items():
            old_val = df.loc[mask, col].iloc[0]
            df.loc[mask, col] = new_val
            log_rows.append({"paper_id": pid, "kolom": col, "dari": old_val, "jadi": new_val,
                             "jenis": "lang_override"})

    # --- KODE 1: flag bilingual tak terdeteksi ---
    for pid, corrections in BILINGUAL_OVERRIDE.items():
        mask = df["paper_id"] == pid
        if not mask.any():
            print(f"BILINGUAL_OVERRIDE: {pid} tidak ditemukan.")
            continue
        df.loc[mask, "bilingual_duplicate_abstrak"] = corrections["bilingual_duplicate"]
        df.loc[mask, "duplicate_langs_abstrak"] = corrections["duplicate_langs"]
        log_rows.append({"paper_id": pid, "kolom": "bilingual_duplicate_abstrak",
                         "dari": "(auto)", "jadi": corrections["bilingual_duplicate"],
                         "jenis": "bilingual_override"})

    # --- KODE 1b: false-positive bilingual ---
    for pid, new_val in BILINGUAL_FALSE_POSITIVE.items():
        mask = df["paper_id"] == pid
        if not mask.any():
            print(f"BILINGUAL_FALSE_POSITIVE: {pid} tidak ditemukan.")
            continue
        old_val = df.loc[mask, "bilingual_duplicate_abstrak"].iloc[0]
        df.loc[mask, "bilingual_duplicate_abstrak"] = new_val
        df.loc[mask, "duplicate_langs_abstrak"] = ""
        log_rows.append({"paper_id": pid, "kolom": "bilingual_duplicate_abstrak",
                         "dari": old_val, "jadi": new_val, "jenis": "bilingual_false_positive"})

    n_total = len(LANG_OVERRIDE) + len(BILINGUAL_OVERRIDE) + len(BILINGUAL_FALSE_POSITIVE)
    print(f"Total override diterapkan: {len(log_rows)} dari {n_total} target")

    if log_rows:
        pd.DataFrame(log_rows).to_csv(
            LOG_DIR / "manual_override_applied.csv", index=False, encoding="utf-8")
        print(f"Audit trail: {LOG_DIR / 'manual_override_applied.csv'}")

    df.to_csv(DATA_PATH, index=False, encoding="utf-8")
    print(f"Tersimpan: {DATA_PATH}")


if __name__ == "__main__":
    main()