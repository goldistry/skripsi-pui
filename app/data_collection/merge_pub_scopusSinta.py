import pandas as pd
from pathlib import Path

# ── 1. Setup Jalur Direktori (Path) ───────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PUBLIKASI = BASE_DIR / "data" / "publikasi" / "data_publikasi_petra_20260828_1453.csv"
LOG_SCOPUS     = BASE_DIR / "data" / "logs" / "hasil_pemetaan_scopus_lengkap.csv"
LOG_SINTA      = BASE_DIR / "data" / "logs" / "hasil_scraping_sinta.csv"

OUTPUT_FILE    = BASE_DIR / "data" / "publikasi" / "data_publikasi_terindeks_final.csv"

def main():
    print("Membaca file data publikasi dan log indeks...")
    
    # ── 2. Ekstraksi Data (Hanya Mengambil Kolom Esensial) ────────────────────
    df_pub = pd.read_csv(DATA_PUBLIKASI, encoding="utf-8")
    
    # Membaca log, menyeleksi kolom, dan menghapus duplikat untuk mencegah ledakan baris
    df_scopus = pd.read_csv(LOG_SCOPUS, encoding="utf-8")[['jurnal', 'scopus_tier', 'scopus_status']].drop_duplicates(subset=['jurnal'])
    df_sinta = pd.read_csv(LOG_SINTA, encoding="utf-8")[['jurnal', 'sinta_tier', 'sinta_status']].drop_duplicates(subset=['jurnal'])

    # ── 3. Penggabungan Himpunan (Left Join) ──────────────────────────────────
    print("Menggabungkan data metrik Scopus dan SINTA...")
    df_merge1 = pd.merge(df_pub, df_scopus, on='jurnal', how='left')
    df_final = pd.merge(df_merge1, df_sinta, on='jurnal', how='left')

    # ── 4. Normalisasi Nilai Kosong (NaN) ─────────────────────────────────────
    df_final['scopus_tier'] = df_final['scopus_tier'].fillna("0")
    df_final['scopus_status'] = df_final['scopus_status'].fillna("tidak_dicek/kosong")
    
    df_final['sinta_tier'] = df_final['sinta_tier'].fillna("0")
    df_final['sinta_status'] = df_final['sinta_status'].fillna("tidak_dicek/kosong")

    # ── 5. Logika Klasifikasi Status Akhir ────────────────────────────────────
    def determine_index_category(row):
        scopus = str(row['scopus_tier']).strip().upper()
        sinta = str(row['sinta_tier']).strip().upper()

        ada_scopus = scopus in ["Q1", "Q2", "Q3", "Q4"]
        ada_sinta = sinta in ["S1", "S2", "S3", "S4", "S5", "S6"]

        if ada_scopus and ada_sinta:
            return "Terindeks Scopus & SINTA"
        elif ada_scopus:
            return "Terindeks Scopus"
        elif ada_sinta:
            return "Terindeks SINTA"
        else:
            return "Tidak Terindeks"

    # Terapkan fungsi ke setiap baris data untuk membentuk kolom ke-3
    df_final['status_indeks_akhir'] = df_final.apply(determine_index_category, axis=1)

    # ── 6. Pencetakan dan Penyimpanan ─────────────────────────────────────────
    df_final.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    
    print("\n" + "=" * 60)
    print("REKAPITULASI STATUS INDEKSASI AKHIR")
    print("=" * 60)
    print(df_final['status_indeks_akhir'].value_counts())
    print("-" * 60)
    print(f"File publikasi final tersimpan di:\n{OUTPUT_FILE}")
    print("=" * 60)

if __name__ == "__main__":
    main()