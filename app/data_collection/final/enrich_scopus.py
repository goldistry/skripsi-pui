import pandas as pd
import requests
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import numpy as np
from pathlib import Path

# ── 1. Setup Direktori File & API Scopus ──────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parents[3]
INPUT_FILE = BASE_DIR / "data" / "publikasi" / "data_publikasi_petra_20260927_1725.csv"
OUTPUT_FILE = BASE_DIR / "data" / "publikasi" / "data_publikasi_petra_enriched_scopus.csv"

API_KEY = "712ebe2e11321a3ffdbc162f8e71caad"  
SCOPUS_SERIAL_URL = "https://api.elsevier.com/content/serial/title"

session = requests.Session()
retries = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retries))
session.headers.update({
    "X-ELS-APIKey": API_KEY,
    "Accept": "application/json"
})

journal_metrics_cache = {}

# ── 2. Fungsi Utilitas ────────────────────────────────────────────────────────
def percentile_to_quartile(percentile_val) -> str:
    """Mengubah persentil Scopus menjadi Kuartil."""
    try:
        p = float(percentile_val)
        if p >= 75.0: return "Q1"
        if p >= 50.0: return "Q2"
        if p >= 25.0: return "Q3"
        if p >= 0.0:  return "Q4"
        return "Unranked"
    except (ValueError, TypeError):
        return "Unranked"

# ── 3. Fungsi Pencari Metrik Historis (Sesuai Tahun Terbit) ───────────────────
def fetch_historical_journal_metric(issn: str, target_year: str) -> dict:
    """
    Menarik data dari Scopus berdasarkan ISSN.
    Mencari data persis pada target_year.
    Jika ada multi-kategori, nilai Q akan dirata-rata.
    """
    # Membersihkan ISSN dari tanda hubung atau jika bentuknya list/array string
    if pd.isna(issn) or not str(issn).strip():
        return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": "Tidak ada ISSN"}
    
    # Ambil ISSN pertama jika ada banyak, dan buang tanda strip '-'
    issn_utama = str(issn).split(",")[0].replace("-", "").strip()
    
    # Kadang OpenAlex memberikan ISSN berupa list string literal seperti "['1234-5678', ...]"
    if issn_utama.startswith("['"):
        issn_utama = issn_utama.strip("[]'\"").split("',")[0].replace("-", "").strip()

    params = {"issn": issn_utama, "view": "CITESCORE"}
    bobot_q = {"Q1": 1.0, "Q2": 2.0, "Q3": 3.0, "Q4": 4.0}
    
    try:
        response = session.get(SCOPUS_SERIAL_URL, params=params, timeout=15)
        if response.status_code != 200:
            return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": f"Error API {response.status_code}"}
            
        data = response.json()
        entries = data.get("serial-metadata-response", {}).get("entry", [])
        
        if not entries:
            return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": "Tidak ditemukan di Scopus"}
            
        journal_data = entries[0]
        year_info_list = journal_data.get("citeScoreYearInfoList", {}).get("citeScoreYearInfo", [])
        
        # Penelusuran tahun yang spesifik dengan tahun terbit
        for year_data in year_info_list:
            if str(year_data.get("@year")) == str(target_year):
                highest_pct = 0.0
                rincian_bidang = []
                total_skor_q = 0.0
                jumlah_bidang = 0
                
                info_list = year_data.get("citeScoreInformationList", [])
                for info in info_list:
                    for score in info.get("citeScoreInfo", []):
                        for rank in score.get("citeScoreSubjectRank", []):
                            pct = rank.get("percentile")
                            kode_bidang = rank.get("subjectCode", "Unknown")
                            
                            if pct:
                                pct_float = float(pct)
                                if pct_float > highest_pct:
                                    highest_pct = pct_float
                                
                                q_tier = percentile_to_quartile(pct_float)
                                rincian_bidang.append(f"Bidang {kode_bidang}: {q_tier}")
                                
                                # Proses perata-rataan jika multi-kategori
                                if q_tier in bobot_q:
                                    total_skor_q += bobot_q[q_tier]
                                    jumlah_bidang += 1
                
                if highest_pct > 0:
                    tier_akhir = percentile_to_quartile(highest_pct)
                    rata_rata = round(total_skor_q / jumlah_bidang, 2) if jumlah_bidang > 0 else 0.0
                    return {
                        "tier_tertinggi": tier_akhir,
                        "rata_rata_q": str(rata_rata),
                        "detail_bidang": " | ".join(rincian_bidang)
                    }
                else:
                    return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": "Persentil kosong di Scopus"}
                    
        return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": f"Belum terindeks pada tahun {target_year}"}
        
    except Exception as e:
        return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": f"Koneksi gagal: {str(e)}"}

# ── 4. main executor
if __name__ == "__main__":
    print(f"Membaca file OpenAlex: {INPUT_FILE}")
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print("File tidak ditemukan. Pastikan path sudah benar.")
        exit()

    KOLOM_TAHUN = "tahun"
    KOLOM_ISSN = "issn_l"

    print(f"Ditemukan {len(df)} baris data. Memulai injeksi metrik Scopus...")
    
    tier_tertinggi_list = []
    rata_rata_q_list = []
    detail_bidang_list = []
    
    # [BARU] Menambahkan variabel counter untuk menghitung jumlah yang berhasil
    total_berhasil_ditemukan = 0 

    # Iterasi setiap baris di CSV
    for index, row in df.iterrows():
        tahun = row.get(KOLOM_TAHUN)
        issn = row.get(KOLOM_ISSN)
        
        # Validasi 1: Jika tahun kosong, skip
        if pd.isna(tahun):
            tier_tertinggi_list.append("Unranked")
            rata_rata_q_list.append("0")
            detail_bidang_list.append("Tahun publikasi tidak diketahui")
            continue
            
        tahun_str = str(int(tahun))
        cache_key = (str(issn), tahun_str)
        
        # Cek Cache
        if cache_key in journal_metrics_cache:
            metric = journal_metrics_cache[cache_key]
        else:
            metric = fetch_historical_journal_metric(issn, tahun_str)
            journal_metrics_cache[cache_key] = metric
            time.sleep(0.5) 
            
        # [BARU] Logika Pengecekan Keberhasilan
        # Jika tier_tertinggi BUKAN "Unranked", berarti jurnal berhasil ditemukan di Scopus pada tahun tersebut
        if metric["tier_tertinggi"] != "Unranked":
            total_berhasil_ditemukan += 1
            
        tier_tertinggi_list.append(metric["tier_tertinggi"])
        rata_rata_q_list.append(metric["rata_rata_q"])
        detail_bidang_list.append(metric["detail_bidang"])
        
        # Cetak progress setiap 50 baris
        if (index + 1) % 50 == 0:
            print(f"    -> Memproses baris {index + 1} / {len(df)}")

    # Menambahkan list ke DataFrame
    df["scopus_tier_akhir"] = tier_tertinggi_list
    df["scopus_rata_rata_q"] = rata_rata_q_list
    df["scopus_detail_bidang"] = detail_bidang_list

    # Menyimpan file baru
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    
    # [BARU] Cetak Laporan Keberhasilan di Akhir Eksekusi
    print("\n" + "=" * 60)
    print("RINGKASAN EKSEKUSI:")
    print(f"    - Total Data Awal        : {len(df)} publikasi")
    print(f"    - Berhasil di Scopus     : {total_berhasil_ditemukan} publikasi")
    print(f"    - Tidak Terindeks/Gagal  : {len(df) - total_berhasil_ditemukan} publikasi")
    print(f"    - Total Cache RAM Jurnal : {len(journal_metrics_cache)} jurnal unik")
    print("=" * 60)
    print(f"File hasil disimpan di:\n{OUTPUT_FILE}")