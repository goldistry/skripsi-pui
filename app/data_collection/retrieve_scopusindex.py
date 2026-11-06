import requests
import pandas as pd
import time
import json
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ── 1. Setup Direktori & Sesi ─────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]
LOG_DIR  = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Konfigurasi API Scopus
API_KEY = "712ebe2e11321a3ffdbc162f8e71caad"
# URL Endpoint khusus untuk pencarian metrik Jurnal/Serial
SCOPUS_SERIAL_URL = "https://api.elsevier.com/content/serial/title"

session = requests.Session()
retries = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retries))
session.headers.update({
    "X-ELS-APIKey": API_KEY,
    "Accept": "application/json"
})

# ── 2. Fungsi Konversi Matematis (Persentil ke Kuartil) ───────────────────────
def percentile_to_quartile(percentile_val) -> str:
    """Mengonversi nilai persentil Scopus (0-99) menjadi format Kuartil (Q1-Q4)."""
    try:
        p = float(percentile_val)
        if p >= 75.0:
            return "Q1"
        elif p >= 50.0:
            return "Q2"
        elif p >= 25.0:
            return "Q3"
        elif p >= 0.0:
            return "Q4"
        return "Unranked"
    except (ValueError, TypeError):
        return "Unranked"

# 1. Fungsi Pembersihan Khusus Scopus (MEMPERTAHANKAN TANDA HUBUNG)
def clean_issn_scopus(issn_str: str) -> set:
    """Membersihkan spasi, tetapi mutlak mempertahankan tanda hubung (format XXXX-XXXX)."""
    if pd.isna(issn_str) or not issn_str:
        return set()
    # Perintah .replace("-", "") TELAH DIHAPUS agar format asli OpenAlex terjaga
    return {x.strip() for x in str(issn_str).split(";") if x.strip()}

# ── 3. Fungsi Inti Ekstraksi API Scopus ───────────────────────────────────────
def get_scopus_quartile_by_issn(issn_target: str) -> dict:
    """Menembak Scopus Serial API menggunakan satu ISSN murni."""
    params = {
        "issn": issn_target,
        "view": "CITESCORE" # Parameter wajib agar Scopus mengeluarkan data persentil
    }
    
    try:
        response = session.get(SCOPUS_SERIAL_URL, params=params, timeout=15)
        # --- BLOK PELACAKAN LIMITASI API ---
        sisa_kuota = response.headers.get('X-RateLimit-Remaining')
        batas_kuota = response.headers.get('X-RateLimit-Limit')
        
        if sisa_kuota and batas_kuota:
            print(f"[METRIK API] Sisa kuota minggu ini: {sisa_kuota} dari {batas_kuota} request")
            
        # Scopus merespons 404 jika ISSN sama sekali tidak pernah terindeks
        if response.status_code == 404:
            return {"status": "not_found", "tier": "0", "reason": "ISSN tidak terdaftar di Scopus"}
        elif response.status_code != 200:
            return {"status": "error", "tier": None, "reason": f"HTTP {response.status_code}"}
            
        data = response.json()

        # if issn_target == "2169-3536": 
        #     print(f"\n[DEBUG] Membongkar RAW JSON untuk ISSN: {issn_target}")
        #     print(json.dumps(data, indent=4))
        #     print("[DEBUG] Selesai\n")
        
        # Navigasi struktur JSON Scopus
        serial_response = data.get("serial-metadata-response", {})
        entries = serial_response.get("entry", [])
        
        if not entries:
            return {"status": "not_found", "tier": "0", "reason": "JSON entry kosong"}
            
        # Ambil jurnal pertama (karena pencarian ISSN spesifik, biasanya hanya ada 1 hasil)
        journal_data = entries[0]
        
        # Deteksi status Discontinued (Penghentian Indeksasi)
        coverage_end = journal_data.get("coverageEndYear")
        if coverage_end and str(coverage_end) < "2023": 
            # Jika tahun batas akhir berhenti di masa lalu, jurnal telah didepak
            return {"status": "discontinued", "tier": "0", "reason": f"Discontinued sejak {coverage_end}"}
            
        # Ekstraksi Persentil Tertinggi (Satu jurnal bisa punya banyak bidang ilmu)
        # GANTI BLOK PENCARIAN HIGHEST_PERCENTILE DENGAN VERSI INI:
        highest_percentile = 0.0
        
        # 1. Masuk ke daftar tahunan
        year_info_list = journal_data.get("citeScoreYearInfoList", {}).get("citeScoreYearInfo", [])
        
        for year_data in year_info_list:
            # 2. Tembus lapisan "citeScoreInformationList"
            info_list = year_data.get("citeScoreInformationList", [])
            for info_item in info_list:
                
                # 3. Tembus lapisan "citeScoreInfo"
                score_info = info_item.get("citeScoreInfo", [])
                for score in score_info:
                    
                    # 4. Ambil array subject rank
                    subject_ranks = score.get("citeScoreSubjectRank", [])
                    for rank in subject_ranks:
                        pct = rank.get("percentile")
                        if pct:
                            try:
                                pct_float = float(pct)
                                if pct_float > highest_percentile:
                                    highest_percentile = pct_float
                            except ValueError:
                                continue
                        
        if highest_percentile > 0:
            quartile = percentile_to_quartile(highest_percentile)
            return {"status": "success", "tier": quartile, "reason": f"Percentile: {highest_percentile}"}
            
        return {"status": "unranked", "tier": "0", "reason": "Terindeks tapi belum memiliki CiteScore"}

    except requests.exceptions.RequestException as e:
        return {"status": "error", "tier": None, "reason": f"Koneksi gagal: {str(e)}"}

# ── 4. Alur Integrasi (Fallback Ganda P-ISSN & E-ISSN) ────────────────────────
def process_scopus_tier(row) -> dict:
    issn_all_str = str(row['issn_all'])
    # Panggil fungsi yang baru (tanpa menghapus tanda hubung)
    target_issns = clean_issn_scopus(issn_all_str)
    
    if not target_issns:
        return {"status": "skipped", "tier": "0", "reason": "Data publikasi tidak memiliki ISSN"}
        
    last_reason = "Gagal ditemukan" # Variabel penyimpan log asli dari API
    
    for issn_query in target_issns:
        # Jaring Pengaman: Jika data OpenAlex tidak punya '-', kita sisipkan otomatis
        if len(issn_query) == 8 and "-" not in issn_query:
            issn_query = f"{issn_query[:4]}-{issn_query[4:]}"
            
        result = get_scopus_quartile_by_issn(issn_query)
        
        # Jika berhasil (sukses), statusnya discontinued, atau error koneksi -> langsung return
        if result["status"] in ["success", "discontinued", "unranked", "error"]:
            return result
            
        # Jika gagal (not_found), simpan alasan sebenarnya dari API untuk ditampilkan
        last_reason = result["reason"] 
        time.sleep(1.5) # Jeda aman antar fallback ISSN untuk hindari blokir
        
    # Jika loop habis (semua ISSN gagal), cetak alasan aslinya, bukan teks default
    return {"status": "not_found", "tier": "0", "reason": last_reason}

# ── 5. Eksekutor Utama (Penghitungan & Audit Trail) ───────────────────────────
if __name__ == "__main__":
    DATA_PATH = BASE_DIR / "data" / "publikasi" / "data_publikasi_petra_20260828_0950.csv"
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    
    df_valid = df.dropna(subset=['jurnal']).copy()
    df_unique = df_valid.drop_duplicates(subset=['jurnal']).copy()
    
    # Inisialisasi Penampung Data
    results_all = []
    results_not_found = []
    
    # Inisialisasi Penghitung (Counters)
    count_success = 0
    count_failed = 0
    
    total_jurnal = len(df_unique)
    print(f"Memulai ekstraksi metrik Scopus untuk {total_jurnal} sumber unik...")
    print("-" * 60)
    
    for idx, row in df_unique.iterrows():
        print(f"Mengecek: {row['jurnal']}...", end=" ")
        res = process_scopus_tier(row)
        print(f"[{res['status'].upper()}] Tier: {res['tier']} ({res['reason']})")
        
        # Rangkai format baris data
        row_data = {
            "jurnal": row['jurnal'],
            "issn_all": row['issn_all'], # Disimpan untuk cross-check manual
            "scopus_tier": res["tier"],
            "scopus_status": res["status"],
            "scopus_reason": res["reason"]
        }
        
        # Simpan ke master log
        results_all.append(row_data)
        
        # Logika Pemisahan Audit
        if res["status"] == "success":
            count_success += 1
        else:
            # Mengelompokkan status not_found, unranked, discontinued, error
            count_failed += 1
            results_not_found.append(row_data)
            
        time.sleep(1) 
        
    # ── Pencetakan Laporan CSV ────────────────────────────────────────────────
    df_scopus_results = pd.DataFrame(results_all)
    output_log_master = LOG_DIR / "hasil_pemetaan_scopus_lengkap.csv"
    df_scopus_results.to_csv(output_log_master, index=False)
    
    if results_not_found:
        df_scopus_failed = pd.DataFrame(results_not_found)
        output_log_failed = LOG_DIR / "audit_jurnal_tidak_terindeks_scopus.csv"
        df_scopus_failed.to_csv(output_log_failed, index=False)
    
    # ── Rangkuman Terminal (Audit Trail Ringkas) ──────────────────────────────
    print("\n" + "=" * 60)
    print("REKAPITULASI PENARIKAN DATA SCOPUS")
    print("=" * 60)
    print(f"Total Jurnal Diproses      : {total_jurnal}")
    print(f"Berhasil Ditemukan (Q1-Q4) : {count_success} ({(count_success/total_jurnal)*100:.1f}%)")
    print(f"Tidak Ditemukan / Gagal    : {count_failed} ({(count_failed/total_jurnal)*100:.1f}%)")
    print("-" * 60)
    print(f"File Master tersimpan di : {output_log_master}")
    if count_failed > 0:
        print(f"File Audit tersimpan di  : {output_log_failed}")
    print("=" * 60)