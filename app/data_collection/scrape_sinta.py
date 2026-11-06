import pandas as pd
import requests
import re
import time
from bs4 import BeautifulSoup
from pathlib import Path
from thefuzz import fuzz
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ── 1. Setup & Konfigurasi ────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "data" / "publikasi"
LOG_DIR    = BASE_DIR / "data" / "logs"

session = requests.Session()
retries = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retries))
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
})

# ── 2. Fungsi Utilitas ────────────────────────────────────────────────────────
def clean_issn(issn_str: str) -> set:
    """Membersihkan ISSN dari spasi dan tanda hubung, mengembalikan set."""
    if pd.isna(issn_str) or not issn_str:
        return set()
    return {x.strip().replace("-", "") for x in str(issn_str).split(";") if x.strip()}

def extract_tier_from_text(text: str) -> str:
    """Mengekstrak teks 'S1' hingga 'S6' dari string acak."""
    match = re.search(r'(S[1-6])', text, re.IGNORECASE)
    return match.group(1).upper() if match else None

# ── 3. Fungsi Scraping Inti ───────────────────────────────────────────────────
def scrape_sinta_single_query(keyword: str, target_issns: set, target_name: str, is_issn_search: bool) -> dict:
    """Melakukan satu kali request ke SINTA dan mem-parsing hasilnya."""
    # SINTA mewajibkan pencarian ISSN tanpa tanda hubung
    clean_keyword = keyword.replace("-", "") if is_issn_search else keyword
    url = f"https://sinta.kemdiktisaintek.go.id/journals?q={clean_keyword}"
    
    try:
        response = session.get(url, timeout=15)
        if response.status_code != 200:
            return {"status": "error", "tier": None, "reason": f"HTTP {response.status_code}"}
            
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Cari semua kontainer hasil (list-item)
        items = soup.find_all('div', class_='col-lg meta-side')
        if not items:
            return {"status": "not_found", "tier": None, "reason": "0 results di SINTA"}
            
        for item in items:
            # 1. Ekstrak Nama Jurnal
            name_div = item.find('div', class_='affil-name')
            journal_name = name_div.text.strip() if name_div else ""
            
            # 2. Ekstrak Tier Akreditasi (S1-S6)
            tier_span = item.find('span', class_='num-stat accredited')
            tier_val = extract_tier_from_text(tier_span.text) if tier_span else None
            
            # 3. Ekstrak ISSN dari kotak profile-id
            id_div = item.find('div', class_='profile-id')
            scraped_issns = set()
            if id_div:
                # Cari semua deret 8 angka (bisa ada tanda hubung atau tidak)
                found_numbers = re.findall(r'\d{4}-?\d{4}|\d{8}', id_div.text)
                scraped_issns = {x.replace("-", "") for x in found_numbers}
            
            # 4. Logika Pencocokan (Matching)
            if is_issn_search:
                # Cek irisan himpunan ISSN
                if len(target_issns & scraped_issns) > 0:
                    return {"status": "success", "tier": tier_val, "reason": "Exact ISSN match"}
            else:
                # Fuzzy match nama jurnal (Threshold 90%)
                score = fuzz.token_sort_ratio(target_name.lower(), journal_name.lower())
                if score >= 90:
                    return {"status": "success", "tier": tier_val, "reason": f"Fuzzy name match ({score}%)"}

        return {"status": "not_found", "tier": None, "reason": "Hasil SINTA ada, tapi tidak match dengan data kita"}
        
    except requests.exceptions.RequestException as e:
        return {"status": "error", "tier": None, "reason": "Request Timeout/Error"}

# ── 4. Alur Utama ───────────────────────────────────────
def process_journal_sinta(row) -> dict:
    """Mengeksekusi alur pencarian SINTA dengan fallback P-ISSN -> E-ISSN -> Nama."""
    target_name = str(row['jurnal'])
    issn_all_str = str(row['issn_all'])
    target_issns = clean_issn(issn_all_str)
    
    # Langkah 1 & 2: Loop query untuk SETIAP ISSN yang kita punya (P-ISSN & E-ISSN)
    if target_issns:
        for issn_query in target_issns:
            result = scrape_sinta_single_query(issn_query, target_issns, target_name, is_issn_search=True)
            
            if result["status"] == "success":
                return result
            elif result["status"] == "error":
                # Langkah 6: Gagal koneksi (timeout/500) -> Flag manual
                return result
                
            # Jika "not_found", kode tidak akan return, melainkan lanjut iterasi 
            # untuk mencoba ISSN kedua (E-ISSN) sebagai fallback.
            time.sleep(1) 
            
    # Langkah 3 & 4: Query pakai Nama Jurnal (Fallback terakhir jika semua ISSN gagal)
    time.sleep(1) 
    result_name = scrape_sinta_single_query(target_name, target_issns, target_name, is_issn_search=False)
    
    if result_name["status"] == "success":
        return result_name
    elif result_name["status"] == "error":
        return result_name
        
    # Langkah 5: Tetap tidak ketemu -> Tidak terakreditasi
    return {"status": "tidak_terakreditasi", "tier": "0", "reason": "Tidak ditemukan via ISSN & Nama"}

# ── 5. Contoh Cara Memanggilnya ───────────────────────────────────────────────
if __name__ == "__main__":
    DATA_PATH = OUTPUT_DIR / "data_publikasi_petra_20260828_0950.csv"
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    
    # Filter hanya jurnal (abaikan conference, book, dll)
    df_journals = df[df['tipe_sumber'].str.lower() == 'journal'].copy()
    
    # Ambil daftar unik agar tidak scrape berulang untuk jurnal yang sama
    df_unique = df_journals.drop_duplicates(subset=['jurnal']).copy()
    
    results = []
    print(f"Memulai scraping untuk {len(df_unique)} jurnal unik...")
    
    for idx, row in df_unique.iterrows():
        print(f"Mencari: {row['jurnal']}...", end=" ")
        res = process_journal_sinta(row)
        print(f"[{res['status'].upper()}] Tier: {res['tier']} ({res['reason']})")
        
        results.append({
            "jurnal": row['jurnal'],
            "sinta_tier": res["tier"],
            "sinta_status": res["status"],
            "sinta_reason": res["reason"]
        })
        time.sleep(1.5) # Jeda wajib antar pencarian jurnal
        
    df_sinta_results = pd.DataFrame(results)
    df_sinta_results.to_csv(LOG_DIR / "hasil_scraping_sinta.csv", index=False)