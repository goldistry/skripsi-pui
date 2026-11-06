import pandas as pd
import numpy as np
from pathlib import Path

# ── 1. Setup Path Direktori ───────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]
SCOPUS_PATH = BASE_DIR / "data" / "logs" / "hasil_pemetaan_scopus_lengkap.csv"
SJR_PATH = BASE_DIR / "data" / "referensi" / "sjr_2025.csv"
OUTPUT_DIR = BASE_DIR / "data" / "logs"

def normalize_issn(issn_str):
    """
    Mengubah string ISSN kotor menjadi list berisi 8 digit angka bersih.
    SJR menggunakan koma (,), Scopus/OpenAlex menggunakan titik koma (;).
    """
    if pd.isna(issn_str) or str(issn_str).strip() == "":
        return []
    
    # Ganti titik koma dengan koma agar seragam, lalu pecah
    raw_issns = str(issn_str).replace(";", ",").split(",")
    # Hapus spasi dan tanda hubung
    clean_issns = [x.strip().replace("-", "") for x in raw_issns if x.strip()]
    return clean_issns

if __name__ == "__main__":
    print("Memuat dataset Scopus API dan SCImago JR...")
    
    # ── 2. Membaca & Membersihkan Data Scopus API ─────────────────────────────
    df_scopus = pd.read_csv(SCOPUS_PATH, encoding="utf-8")
    
    # Buat kolom baru berbentuk list of string
    df_scopus['issn_clean'] = df_scopus['issn_all'].apply(normalize_issn)
    
    # Fungsi explode() memecah baris dengan 2 ISSN menjadi 2 baris terpisah
    # Ini sangat penting agar proses merge (pencocokan) Pandas tidak meleset
    df_scopus_exploded = df_scopus.explode('issn_clean').dropna(subset=['issn_clean'])
    
    # ── 3. Membaca & Membersihkan Data SJR ────────────────────────────────────
    # SJR menggunakan format Eropa: pemisah titik koma, desimal koma
    df_sjr = pd.read_csv(SJR_PATH, sep=";", decimal=",", encoding="utf-8")
    
    df_sjr['issn_clean'] = df_sjr['Issn'].apply(normalize_issn)
    df_sjr_exploded = df_sjr.explode('issn_clean').dropna(subset=['issn_clean'])
    
    # Ambil kolom yang relevan saja dari SJR
    df_sjr_target = df_sjr_exploded[['issn_clean', 'Title', 'SJR Best Quartile', 'SJR', 'Type']].copy()
    
    # ── 4. Penggabungan Data (Merge/Intersection) ─────────────────────────────
    print("Mencocokkan data berdasarkan ISSN...")
    
    # Gabungkan data berdasarkan ISSN bersih (Left Join: Prioritas data Scopus)
    df_merged = pd.merge(
        df_scopus_exploded, 
        df_sjr_target, 
        on='issn_clean', 
        how='left'
    )
    
    # Karena explode bisa menghasilkan duplikat jika P-ISSN dan E-ISSN sama-sama cocok,
    # kita hapus duplikat berdasarkan nama jurnal Scopus
    df_final = df_merged.drop_duplicates(subset=['jurnal']).copy()
    
    # ── 5. Analisis Selisih (Discrepancy Logic) ───────────────────────────────
    def tentukan_discrepancy(row):
        api_tier = str(row['scopus_tier']).strip().upper()
        sjr_tier = str(row['SJR Best Quartile']).strip().upper()
        api_status = str(row['scopus_status']).lower()
        
        # Skenario 1: SJR Kosong (Jurnal terbuang atau tidak terindeks SJR)
        if sjr_tier == "NAN" or sjr_tier == "NONE" or pd.isna(row['SJR Best Quartile']):
            if api_tier in ["Q1", "Q2", "Q3", "Q4"]:
                return "Scopus API Punya Tier, SJR Kosong"
            elif api_status == "discontinued":
                return "Validasi Discontinued (Sama-sama kosong)"
            else:
                return "Sama-sama Kosong/Unranked"
                
        # Skenario 2: API Scopus Kosong, tetapi SJR memiliki Kuartil
        if api_tier not in ["Q1", "Q2", "Q3", "Q4"]:
            return "SJR Punya Tier, API Scopus Gagal/Unranked"
            
        # Skenario 3: Ada perbedaan tingkat Kuartil
        if api_tier != sjr_tier:
            return f"Beda Kuartil (API: {api_tier} vs SJR: {sjr_tier})"
            
        return "Sama Persis (Match)"

    df_final['status_discrepancy'] = df_final.apply(tentukan_discrepancy, axis=1)
    
    # ── 6. Pembuatan Laporan Detail ───────────────────────────────────────────
    output_cols = [
        'jurnal', 'Title', 'issn_all', 'scopus_status', 
        'scopus_tier', 'SJR Best Quartile', 'status_discrepancy', 'SJR'
    ]
    df_report = df_final[output_cols].rename(columns={'Title': 'nama_jurnal_sjr'})
    
    # Urutkan agar yang berbeda (discrepancy) muncul di atas
    df_report = df_report.sort_values(by='status_discrepancy')
    
    report_path = OUTPUT_DIR / "analisis_discrepancy_scopus_sjr.csv"
    df_report.to_csv(report_path, index=False)
    
    # ── 7. Ringkasan Terminal ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("HASIL ANALISIS DISCREPANCY SCOPUS API vs SCIMAGO JR")
    print("=" * 60)
    print(df_report['status_discrepancy'].value_counts())
    print("-" * 60)
    print(f"Laporan detail tersimpan di: {report_path}")
    print("=" * 60)