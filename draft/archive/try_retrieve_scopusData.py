import pandas as pd
import requests
import time
import sys
import re
from datetime import datetime
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ── 1. Setup & Configuration ──────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "data" / "publikasi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Ganti dengan API Key Anda yang aktif
API_KEY = "712ebe2e11321a3ffdbc162f8e71caad" 
SCOPUS_SEARCH_URL = "https://api.elsevier.com/content/search/scopus"

# Target Afiliasi dan Rentang Tahun
KAMPUS_TARGET = 'AFFIL("Petra Christian University")'
TAHUN_AWAL = 2021
TAHUN_AKHIR = 2026

session = requests.Session()
retries = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retries))
session.headers.update({
    "X-ELS-APIKey": API_KEY, 
    "Accept": "application/json"
})

# ── 2. Utility Functions ──────────────────────────────────────────────────────
def merge_issn(issn1, issn2) -> str:
    """Menggabungkan P-ISSN dan E-ISSN menjadi satu string jika keduanya ada."""
    v1 = str(issn1).strip() if pd.notna(issn1) and issn1 else ""
    v2 = str(issn2).strip() if pd.notna(issn2) and issn2 else ""
    if v1 and v2: return f"{v1}; {v2}"
    return v1 or v2

# ── 3. Main Fetching Logic ────────────────────────────────────────────────────
# ── 3. Main Fetching Logic ────────────────────────────────────────────────────
def fetch_scopus_by_year(year: int) -> list:
    """Menarik semua data publikasi Scopus untuk satu tahun tertentu."""
    documents = []
    start = 0
    count = 25
    total_results = -1
    
    # BENDERA PINTAR: Secara default kita berasumsi API Key diizinkan
    is_complete_view_allowed = True 
    
    while True:
        params = {
            "query": f"{KAMPUS_TARGET} AND PUBYEAR IS {year}",
            "count": str(count),
            "start": str(start),
            # Jika bendera masih True, pakai COMPLETE. Jika False, otomatis pakai STANDARD
            "view": "COMPLETE" if is_complete_view_allowed else "STANDARD"
        }
        
        try:
            res = session.get(SCOPUS_SEARCH_URL, params=params, timeout=15)
            
            # --- DETEKSI PENOLAKAN COMPLETE VIEW ---
            if res.status_code in [401, 403] and is_complete_view_allowed:
                print(f"\n[-] INFO: Akses 'COMPLETE' ditolak (Status {res.status_code}). API Key membatasi penarikan Abstrak penuh.")
                print(f"[-] Skrip otomatis turun gigi ke 'STANDARD' view untuk sisa tarikan...")
                is_complete_view_allowed = False # Kunci bendera agar tidak mencoba COMPLETE lagi
                params["view"] = "STANDARD"
                res = session.get(SCOPUS_SEARCH_URL, params=params, timeout=15)
                
            # --- DETEKSI ERROR FATAL LAINNYA ---
            if res.status_code != 200:
                print(f"\n[!] ERROR FATAL: Gagal tarik data tahun {year}. Status: {res.status_code}")
                # Cetak pesan asli dari server Scopus agar kita tahu alasan pastinya
                try:
                    print(f"[!] Pesan Scopus: {res.json()}")
                except:
                    print(f"[!] Respon Server: {res.text}")
                break
                
            data = res.json()
            search_results = data.get("search-results", {})
            entries = search_results.get("entry", [])
            
            if total_results == -1:
                total_results = int(search_results.get("opensearch:totalResults", 0))
                if total_results == 0: break
                
            for entry in entries:
                # --- FILTER DOKUMEN SAMPAH (CASE-INSENSITIVE) ---
                doc_type = entry.get("subtypeDescription", "")
                junk_types = ["erratum", "note", "letter", "editorial", "retracted"]
                if doc_type.lower() in junk_types:
                    continue 
                
                # --- EKSTRAKSI ABSTRAK ---
                abstract_text = entry.get("dc:description", "")
                if pd.isna(abstract_text) or not abstract_text:
                    abstract_text = entry.get("abstract", "")
                clean_abstract = str(abstract_text).strip() if pd.notna(abstract_text) else ""
                
                # --- EKSTRAKSI PENULIS ---
                authors_list = entry.get("author", [])
                author_names = "; ".join([a.get("authname", "") for a in authors_list if a.get("authname")])
                author_ids = "; ".join([a.get("authid", "") for a in authors_list if a.get("authid")])
                
                if not author_names: 
                    author_names = entry.get("dc:creator", "")
                
                # --- EKSTRAKSI METADATA LAINNYA ---
                scopus_id = entry.get("dc:identifier", "").replace("SCOPUS_ID:", "")
                doi = entry.get("prism:doi", "")
                link_ext = entry.get("link", [{}])[2].get("@href", "") if len(entry.get("link", [])) > 2 else ""
                issn_gabungan = merge_issn(entry.get("prism:issn"), entry.get("prism:eIssn"))
                
                row = {
                    "paper_id": scopus_id,
                    "judul": entry.get("dc:title", ""),
                    "penulis": author_names,
                    "penulis_id": author_ids,
                    "afiliasi_garuda": "", 
                    "tahun": year,
                    "tgl_publikasi": entry.get("prism:coverDate", ""),
                    "total_kutipan": entry.get("citedby-count", "0"),
                    "abstract": clean_abstract,
                    "doi": doi,
                    "link_external": link_ext,
                    "jurnal": entry.get("prism:publicationName", ""),
                    "penerbit": "", 
                    "scopus_tier_akhir": "Needs API Serial Check",
                    "scopus_rata_rata_q": "",
                    "scopus_detail_bidang": "",
                    "sinta_tier_historis": "", 
                    "tipe_publikasi": doc_type,
                    "tipe_sumber": entry.get("prism:aggregationType", ""),
                    "issn_l": entry.get("prism:issn", ""),
                    "issn_all": issn_gabungan,
                    "volume": entry.get("prism:volume", ""),
                    "issue": entry.get("prism:issueIdentifier", ""),
                    "category_bahasa": "",
                    "scraped_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                documents.append(row)
                
            processed = min(start + count, total_results)
            sys.stdout.write(f"\r    -> Tahun {year}: Menarik {processed} / {total_results} dokumen...")
            sys.stdout.flush()
            
            start += count
            if start >= total_results:
                break
                
            time.sleep(0.5) 
            
        except Exception as e:
            print(f"\n[!] Terjadi kesalahan internal (Crash) pada start {start}: {e}")
            break
            
    print(f"\n       [✓] Selesai untuk tahun {year}. Total dokumen valid ditarik: {len(documents)}")
    return documents
    
# ── 4. Main Execution ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("MEMULAI SCOPUS PUBLICATION SCRAPER (PCU)")
    print("=" * 70)
    
    TEMP_FILE = OUTPUT_DIR / "scopus_master_temp.csv"
    
    column_order = [
        "paper_id", "judul", "penulis", "penulis_id", "afiliasi_garuda", 
        "tahun", "tgl_publikasi", "total_kutipan", "abstract", "doi", 
        "link_external", "jurnal", "penerbit", "scopus_tier_akhir", 
        "scopus_rata_rata_q", "scopus_detail_bidang", "sinta_tier_historis", 
        "tipe_publikasi", "tipe_sumber", "issn_l", "issn_all", 
        "volume", "issue", "category_bahasa", "scraped_at"
    ]
    
    all_data = []
    
    # Loop tahun secara mundur dari 2026 ke 2021
    for current_year in range(TAHUN_AKHIR, TAHUN_AWAL - 1, -1):
        print(f"\n[*] Memproses publikasi Scopus tahun {current_year}...")
        
        yearly_docs = fetch_scopus_by_year(current_year)
        
        if yearly_docs:
            all_data.extend(yearly_docs)
            df_temp = pd.DataFrame(yearly_docs).reindex(columns=column_order)
            
            # Auto-save per tahun
            if not TEMP_FILE.exists():
                df_temp.to_csv(TEMP_FILE, index=False, encoding="utf-8")
            else:
                df_temp.to_csv(TEMP_FILE, mode='a', header=False, index=False, encoding="utf-8")
                
    # ── Finalisasi Data ──
    if TEMP_FILE.exists():
        df_raw = pd.read_csv(TEMP_FILE)
        df_clean = df_raw.drop_duplicates(subset=['paper_id'], keep='first')
        
        FILE_FINAL = OUTPUT_DIR / "scopus_master_pcu_terbaru.csv"
        df_clean.to_csv(FILE_FINAL, index=False, encoding="utf-8")
        
        # Hapus file sementara
        TEMP_FILE.unlink()
        
        print("\n" + "=" * 70)
        print("SCRAPING SCOPUS SELESAI!")
        print(f"Total Dokumen Unik Tersimpan : {len(df_clean)}")
        print(f"File master siap dimerge   : {FILE_FINAL}")
        print("=" * 70)
    else:
        print("\n[!] Tidak ada data yang berhasil ditarik.")