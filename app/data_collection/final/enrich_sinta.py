import pandas as pd
import requests
from bs4 import BeautifulSoup
import time
import re
from urllib.parse import quote
from datetime import datetime
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from pathlib import Path

# ── 1. Setup Direktori File & API Scopus ──────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parents[3]
INPUT_FILE = BASE_DIR / "data" / "publikasi" / "data_publikasi_petra_enriched_scopus.csv"
OUTPUT_FILE = BASE_DIR / "data" / "publikasi" / "data_publikasi_petra_enriched_scopus_sinta.csv"

# Sistem Anti-Putus Koneksi untuk Sinta Web Scraping
session = requests.Session()
retries = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retries))
session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

# Cache agar jurnal yang sama tidak di-scrape berulang kali dari web Sinta
sinta_history_cache = {}

# ── 2. Fungsi Scraping Sinta (Historis Berdasarkan Tahun) ─────────────────────
def fetch_historical_sinta_tier(journal_name: str, target_year: str) -> str:
    """
    Fungsi ini mengambil nama jurnal dan tahun publikasi.
    Melakukan pencarian di web Sinta, masuk ke profil jurnal, 
    dan mengambil nilai S1/S2/S3/S4/S5/S6 khusus pada tahun tersebut.
    """
    if pd.isna(journal_name) or not str(journal_name).strip():
        return "Unranked"
        
    full_clean_name = str(journal_name).lower().strip()
    
    # 1. Cek Cache (Memory)
    if full_clean_name in sinta_history_cache:
        cached_data = sinta_history_cache[full_clean_name]
        return cached_data.get("tiers", {}).get(str(target_year), "Unranked")
        
    # Membuang teks di dalam kurung atau setelah titik dua agar pencarian lebih akurat
    primary_name = re.split(r'[:(]', journal_name)[0].strip().lower()
    search_url = f"https://sinta.kemdiktisaintek.go.id/journals?q={quote(primary_name)}"
    
    try:
        # 2. Akses Halaman Pencarian Sinta
        res = session.get(search_url, timeout=15)
        soup = BeautifulSoup(res.text, 'html.parser')
        affil_divs = soup.find_all('div', class_='affil-name')
        profile_url = ""
        
        if not affil_divs:
            sinta_history_cache[full_clean_name] = {"tiers": {}}
            return "Unranked"
            
        # Mencocokkan nama jurnal dari hasil pencarian dengan nama jurnal kita
        for div in affil_divs:
            a_tag = div.find('a')
            if a_tag:
                found_name = a_tag.text.strip().lower()
                if (full_clean_name == found_name) or (primary_name == found_name) or (re.search(rf'\b{re.escape(primary_name)}\b', found_name)):
                    profile_url = a_tag['href']
                    break
                    
        if not profile_url:
            sinta_history_cache[full_clean_name] = {"tiers": {}}
            return "Unranked"
            
        time.sleep(1) # Delay krusial agar IP tidak diblokir Kemdikbud
        
        # 3. Akses Halaman Profil Jurnal
        prof_res = session.get(profile_url, timeout=15)
        prof_soup = BeautifulSoup(prof_res.text, 'html.parser')
        
        history_dict = {}
        # 4. Ekstraksi Tabel Historis Sinta
        table = prof_soup.find('table', class_='table-borderless')
        if table:
            rows = table.find_all('tr')
            if len(rows) >= 2:
                # Baris pertama berisi Tahun
                years = [td.text.strip() for td in rows[0].find_all('td')]
                tiers = []
                # Baris kedua berisi Peringkat/Tier
                for td in rows[1].find_all('td'):
                    tooltip = td.get('data-original-title') or td.get('title') or ""
                    tier_val = tooltip.replace("Sinta ", "S").upper() if "Sinta" in tooltip else "Unranked"
                    tiers.append(tier_val)
                # Menggabungkan Tahun dan Tier menjadi Dictionary (Contoh: {'2022': 'S2', '2023': 'S2'})
                history_dict = dict(zip(years, tiers))
        
        # Simpan ke cache
        sinta_history_cache[full_clean_name] = {"tiers": history_dict}
        
        # Kembalikan metrik sesuai tahun publikasi
        return history_dict.get(str(target_year), "Unranked")
        
    except Exception as e:
        return "Unranked"

# ── 3. Eksekutor Utama & Penghitung Irisan (Venn) ─────────────────────────────
if __name__ == "__main__":
    print(f"[*] Membaca file gabungan Scopus: {INPUT_FILE}")
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print("[!] File tidak ditemukan. Pastikan file output dari Scopus sudah ada.")
        exit()

    print(f"[*] Ditemukan {len(df)} baris publikasi. Memulai Web Scraping Sinta...")
    
    # List penampung data Sinta
    sinta_tier_list = []
    
    # Variabel Penghitung (Counter) untuk Irisan
    count_scopus_saja = 0
    count_sinta_saja = 0
    count_irisan_keduanya = 0
    count_tidak_keduanya = 0

    # Iterasi setiap baris di CSV
    for index, row in df.iterrows():
        tahun = row.get("tahun")
        jurnal = row.get("jurnal")
        
        # 1. Mendapatkan status SCOPUS (dari kolom yang sudah ada di file)
        # Anggap valid jika bukan 'Unranked', bukan kosong, dan bukan pesan error
        scopus_val = str(row.get("scopus_tier_akhir", "Unranked"))
        is_scopus_valid = scopus_val not in ["Unranked", "nan", ""] and "Error" not in scopus_val and "Tahun" not in scopus_val
        
        # 2. Mendapatkan status SINTA (Scraping live berdasarkan tahun)
        sinta_val = "Unranked"
        if pd.notna(tahun) and pd.notna(jurnal):
            tahun_str = str(int(tahun))
            sinta_val = fetch_historical_sinta_tier(jurnal, tahun_str)
            
        sinta_tier_list.append(sinta_val)
        is_sinta_valid = sinta_val != "Unranked"
        
        # 3. Logika Irisan (Intersection)
        if is_scopus_valid and is_sinta_valid:
            count_irisan_keduanya += 1
        elif is_scopus_valid and not is_sinta_valid:
            count_scopus_saja += 1
        elif not is_scopus_valid and is_sinta_valid:
            count_sinta_saja += 1
        else:
            count_tidak_keduanya += 1
            
        # Cetak progress setiap 20 baris (Sinta butuh delay, prosesnya agak lambat)
        if (index + 1) % 20 == 0:
            print(f"    -> Memproses baris {index + 1} / {len(df)}")

    # Menempelkan kolom Sinta ke DataFrame
    df["sinta_tier_historis"] = sinta_tier_list

    # Menyimpan file baru
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    
    # Cetak Laporan Irisan (Dashboard)
    print("\n" + "=" * 65)
    print("RINGKASAN IRISAN INDEKS PUBLIKASI (SCOPUS vs SINTA)")
    print("=" * 65)
    print(f" Total Publikasi Diproses : {len(df)}")
    print("-" * 65)
    print(f" [A] Hanya Terindeks SCOPUS        : {count_scopus_saja} publikasi")
    print(f" [B] Hanya Terindeks SINTA         : {count_sinta_saja} publikasi")
    print(f" [C] Terindeks KEDUANYA (Irisan)   : {count_irisan_keduanya} publikasi")
    print(f" [D] TIDAK Terindeks Keduanya      : {count_tidak_keduanya} publikasi")
    print("-" * 65)
    
    # Ringkasan Total Absolut
    total_scopus_absolut = count_scopus_saja + count_irisan_keduanya
    total_sinta_absolut = count_sinta_saja + count_irisan_keduanya
    
    print(f" Total Jurnal Punya Q (Scopus)     : {total_scopus_absolut} publikasi")
    print(f" Total Jurnal Punya S (Sinta)      : {total_sinta_absolut} publikasi")
    print("=" * 65)
    print(f"[*] File hasil disimpan di:\n{OUTPUT_FILE}")