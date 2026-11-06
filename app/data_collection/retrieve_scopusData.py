import requests
import pandas as pd
import time
from datetime import datetime
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ── 1. Setup Direktori & Konfigurasi Dasar ────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2] # Menyesuaikan struktur folder Anda
OUTPUT_DIR = BASE_DIR / "data" / "publikasi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Kredensial & Parameter Scopus
API_KEY = "712ebe2e11321a3ffdbc162f8e71caad"  
AF_ID = "60069404"  # Universitas Kristen Petra                          
SCOPUS_SEARCH_URL = "https://api.elsevier.com/content/search/scopus"
SCOPUS_SERIAL_URL = "https://api.elsevier.com/content/serial/title"

# Rentang Tahun (Bisa disesuaikan dengan kebutuhan skripsi)
TAHUN_MULAI = 2021
TAHUN_AKHIR = 2026

# Manajemen Koneksi (Anti-Putus)
session = requests.Session()
retries = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retries))
session.headers.update({
    "X-ELS-APIKey": API_KEY,
    "Accept": "application/json"
})

# Memori Sementara (Cache) untuk Metrik Jurnal Historis
# Format: { ("ISSN", "Tahun"): {"tier_tertinggi": "Q1", "rata_rata_q": "1.5", "detail_bidang": "..."} }
journal_metrics_cache = {}

# ── 2. Fungsi Utilitas Dasar ──────────────────────────────────────────────────
def percentile_to_quartile(percentile_val) -> str:
    """Konversi Persentil ke Kuartil Standar"""
    try:
        p = float(percentile_val)
        if p >= 75.0: return "Q1"
        if p >= 50.0: return "Q2"
        if p >= 25.0: return "Q3"
        if p >= 0.0:  return "Q4"
        return "Unranked"
    except (ValueError, TypeError):
        return "Unranked"

def extract_link_scopus(links_array) -> str:
    """Mengekstrak URL publik profil Scopus paper tersebut."""
    if isinstance(links_array, list):
        for link in links_array:
            if link.get("@ref") == "scopus":
                return link.get("@href", "")
    return ""

def gabung_issn(print_issn, e_issn) -> str:
    """Menyatukan varian cetak dan elektronik."""
    issns = []
    if print_issn: issns.append(str(print_issn).strip())
    if e_issn: issns.append(str(e_issn).strip())
    return ";".join(issns)

# ── 3. Fungsi Kalkulator Metrik Jurnal (Historis & Rata-Rata) ─────────────────
def fetch_historical_journal_metric(issn: str, target_year: str) -> dict:
    """Mencari kuartil historis, membedah multi-bidang, dan menghitung rata-rata Q."""
    if not issn or pd.isna(issn):
        return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": "Tidak ada ISSN"}
        
    issn_utama = issn.split(";")[0].replace("-", "")
    params = {"issn": issn_utama, "view": "CITESCORE"}
    
    # Skema pembobotan dosen untuk rata-rata
    bobot_q = {"Q1": 1.0, "Q2": 2.0, "Q3": 3.0, "Q4": 4.0}
    
    try:
        response = session.get(SCOPUS_SERIAL_URL, params=params, timeout=15)
        if response.status_code != 200:
            return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": f"Error HTTP {response.status_code}"}
            
        data = response.json()
        entries = data.get("serial-metadata-response", {}).get("entry", [])
        
        if not entries:
            return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": "Jurnal tidak terdaftar di serial Scopus"}
            
        journal_data = entries[0]
        year_info_list = journal_data.get("citeScoreYearInfoList", {}).get("citeScoreYearInfo", [])
        
        for year_data in year_info_list:
            # Pengecekan tahun historis yang spesifik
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
                                rincian_bidang.append(f"Bidang {kode_bidang}: {q_tier} ({pct_float}%)")
                                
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
                    return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": "Persentil kosong di tahun tersebut"}
                    
        return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": f"Belum terindeks pada tahun {target_year}"}
        
    except Exception as e:
        return {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": f"Koneksi gagal: {str(e)}"}

# ── 4. Fungsi Utama Scraping Dokumen ──────────────────────────────────────────
def fetch_scopus_by_year(year: int) -> list:
    """Mengumpulkan dokumen tahunan dan menginjeksikan metrik ke setiap baris."""
    all_entries = []
    start = 0
    count = 25 
    
    print(f"\n[*] Mengumpulkan dokumen dan menghitung metrik untuk tahun {year}...")
    
    while True:
        params = {
            "query": f"AF-ID({AF_ID}) AND PUBYEAR IS {year}",
            "view": "STANDARD",
            "start": start,
            "count": count
        }
        
        try:
            response = session.get(SCOPUS_SEARCH_URL, params=params, timeout=15)
            if response.status_code != 200:
                print(f"[!] Akses tertahan di offset {start}. Melanjutkan ke tahun lain...")
                break
                
            data = response.json()
            search_results = data.get("search-results", {})
            total_results = int(search_results.get("opensearch:totalResults", "0"))
            entries = search_results.get("entry", [])
            
            if start == 0:
                print(f"    -> Ditemukan {total_results} publikasi.")
                if total_results == 0: break
            if not entries: break
                
            for entry in entries:
                issn_gabungan = gabung_issn(entry.get("prism:issn"), entry.get("prism:eIssn"))
                tipe_dokumen = entry.get("subtypeDescription", "")
                
                # ── INJEKSI FILTER DOKUMEN NON-VALID ──────────────────────────
                tipe_sampah = [
                    "erratum", 
                    "note", 
                    "letter", 
                    "editorial", 
                    "retracted", 
                    # "preprint", 
                    # "review"
                ]
                
                # skip 
                if tipe_dokumen.lower() in tipe_sampah:
                    continue
                
                # --- Pengecekan Cache Metrik ---
                cache_key = (issn_gabungan, str(year))
                
                if not issn_gabungan or tipe_dokumen in ["Conference Paper", "Book Chapter"]:
                    metric = {"tier_tertinggi": "Unranked", "rata_rata_q": "0", "detail_bidang": "Prosiding/Buku atau Tanpa ISSN"}
                else:
                    if cache_key in journal_metrics_cache:
                        metric = journal_metrics_cache[cache_key]
                    else:
                        metric = fetch_historical_journal_metric(issn_gabungan, year)
                        journal_metrics_cache[cache_key] = metric
                        time.sleep(1) # Delay krusial anti-blokir Serial API
                
                # --- Pemetaan 20 Kolom Target ---
                row = {
                    "paper_id": entry.get("dc:identifier", "").replace("SCOPUS_ID:", ""),
                    "judul": entry.get("dc:title", ""),
                    "penulis": entry.get("dc:creator", ""), 
                    "penulis_id": "", # Placeholder untuk OpenAlex
                    "tahun": year,
                    "tgl_publikasi": entry.get("prism:coverDate", ""),
                    "total_kutipan": entry.get("citedby-count", "0"),
                    "abstract": "", # Placeholder vital untuk Topic Mapping
                    "doi": entry.get("prism:doi", ""),
                    "link_external": extract_link_scopus(entry.get("link", [])),
                    "jurnal": entry.get("prism:publicationName", ""),
                    
                    # Metrik yang Diinjeksikan
                    "scopus_tier_akhir": metric["tier_tertinggi"],
                    "scopus_rata_rata_q": metric["rata_rata_q"],
                    "scopus_detail_bidang": metric["detail_bidang"],
                    
                    "tipe_publikasi": tipe_dokumen,
                    "tipe_sumber": entry.get("prism:aggregationType", ""),
                    "issn_l": "", # Placeholder untuk OpenAlex
                    "issn_all": issn_gabungan,
                    "penerbit": "", # Placeholder untuk OpenAlex
                    "volume": entry.get("prism:volume", ""),
                    "issue": entry.get("prism:issueIdentifier", ""),
                    "category_bahasa": "", # Placeholder untuk OpenAlex
                    "scraped_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                all_entries.append(row)
            
            start += count
            if start >= total_results: break
            time.sleep(0.5) 
            
        except Exception as e:
            print(f"[!] Error parsial tahun {year} pada offset {start}: {e}")
            break
            
    return all_entries

# ── 5. Eksekutor Utama ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"MEMULAI DATA COLLECTION (SCOPUS MASTER) | AF-ID: {AF_ID}")
    print("=" * 60)
    
    master_data = []
    
    # Menelusuri secara mundur (Terbaru ke Terlama)
    for target_year in range(TAHUN_AKHIR, TAHUN_MULAI - 1, -1):
        hasil = fetch_scopus_by_year(target_year)
        master_data.extend(hasil)
        
    print("\n" + "=" * 60)
    print(f"EKSTRAKSI SELESAI.")
    print(f"Total Dokumen PCU Terkumpul  : {len(master_data)}")
    print(f"Total Jurnal Unik di-Cache   : {len(journal_metrics_cache)}")
    
    if master_data:
        df = pd.DataFrame(master_data)
        
        # Kolom diurutkan sesuai urutan permintaan Anda
        urutan_kolom = [
            "paper_id", "judul", "penulis", "penulis_id", "tahun", "tgl_publikasi",
            "total_kutipan", "abstract", "doi", "link_external", "jurnal", 
            "scopus_tier_akhir", "scopus_rata_rata_q", "scopus_detail_bidang",
            "tipe_publikasi", "tipe_sumber", "issn_l", "issn_all", "penerbit", 
            "volume", "issue", "category_bahasa", "scraped_at"
        ]
        
        # Reorder kolom dan pastikan tidak ada data ganda
        df = df.reindex(columns=urutan_kolom)
        df_clean = df.drop_duplicates(subset=['paper_id']).copy()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        file_path = OUTPUT_DIR / f"scopus_master_pcu_{timestamp}.csv"
        
        df_clean.to_csv(file_path, index=False, encoding="utf-8")
        print(f"Data tersimpan bersih di:\n{file_path}")
    print("=" * 60)