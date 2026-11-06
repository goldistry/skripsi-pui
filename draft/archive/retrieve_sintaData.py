# import requests
# import pandas as pd
# import time
# import re
# from datetime import datetime
# from bs4 import BeautifulSoup
# from urllib.parse import quote
# from pathlib import Path
# from requests.adapters import HTTPAdapter
# from urllib3.util.retry import Retry

# # ── 1. Setup Direktori & Sesi ─────────────────────────────────────────────────
# BASE_DIR = Path(__file__).resolve().parents[2]
# OUTPUT_DIR = BASE_DIR / "data" / "publikasi"
# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# session = requests.Session()
# retries = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
# session.mount("https://", HTTPAdapter(max_retries=retries))
# session.headers.update({
#     "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
#     "Accept": "text/html,application/xhtml+xml,application/xml"
# })

# sinta_history_cache = {}

# # ── 2. Fungsi Ekstraksi Abstrak (Garuda) ──────────────────────────────────────
# def fetch_garuda_abstract(garuda_url: str) -> str:
#     if not garuda_url or "garuda.kemdiktisaintek.go.id" not in garuda_url:
#         return ""
#     try:
#         res = session.get(garuda_url, timeout=10)
#         if res.status_code != 200: return ""
#         soup = BeautifulSoup(res.text, 'html.parser')
        
#         xmp_tag = soup.find('xmp', class_='abstract-article')
#         if xmp_tag: return xmp_tag.text.strip()
            
#         div_tag = soup.find('div', class_='abstract-article')
#         return div_tag.text.strip() if div_tag else ""
#     except:
#         return ""

# # ── 3. Fungsi Ekstraksi Metrik Historis SINTA ─────────────────────────────────
# def fetch_historical_sinta_tier(journal_name: str, target_year: str) -> str:
#     if not journal_name: return "Unranked"
#     clean_name = journal_name.lower().strip()
    
#     if clean_name in sinta_history_cache:
#         return sinta_history_cache[clean_name].get(str(target_year), "Unranked")
        
#     search_url = f"https://sinta.kemdiktisaintek.go.id/journals?q={quote(journal_name)}"
#     try:
#         res = session.get(search_url, timeout=15)
#         soup = BeautifulSoup(res.text, 'html.parser')
        
#         affil_divs = soup.find_all('div', class_='affil-name')
#         profile_url = ""
        
#         if not affil_divs:
#             sinta_history_cache[clean_name] = {}
#             return "Unranked"
            
#         for div in affil_divs:
#             a_tag = div.find('a')
#             if a_tag:
#                 found_name = a_tag.text.strip().lower()
#                 if clean_name in found_name or found_name in clean_name:
#                     profile_url = a_tag['href']
#                     break 
                    
#         if not profile_url:
#             sinta_history_cache[clean_name] = {}
#             return "Unranked"
            
#         time.sleep(1) 
#         prof_res = session.get(profile_url, timeout=15)
#         prof_soup = BeautifulSoup(prof_res.text, 'html.parser')
        
#         history_dict = {}
#         table = prof_soup.find('table', class_='table-borderless')
#         if table:
#             rows = table.find_all('tr')
#             if len(rows) >= 2:
#                 years = [td.text.strip() for td in rows[0].find_all('td')]
#                 tiers = []
#                 for td in rows[1].find_all('td'):
#                     tooltip = td.get('data-original-title', '')
#                     tier_val = tooltip.replace("Sinta ", "S").upper() if "Sinta" in tooltip else "Unranked"
#                     tiers.append(tier_val)
#                 history_dict = dict(zip(years, tiers))
        
#         sinta_history_cache[clean_name] = history_dict
#         return history_dict.get(str(target_year), "Unranked")
        
#     except Exception as e:
#         return "Unranked"

# # ── 4. Fungsi Utama Scraping SINTA PCU ────────────────────────────────────────
# def scrape_sinta_master_pcu(affiliation_id="408", max_pages=50):
#     all_entries = []
    
#     for page in range(1, max_pages + 1):
#         print(f"\n[*] Memproses SINTA (Garuda) Halaman {page}...")
#         url = f"https://sinta.kemdiktisaintek.go.id/affiliations/profile/{affiliation_id}?view=garuda&page={page}"
        
#         try:
#             res = session.get(url, timeout=15)
#             if res.status_code != 200: break
#             soup = BeautifulSoup(res.text, 'html.parser')
            
#             items = soup.find_all('div', class_='ar-list-item')
#             if not items: 
#                 print("    [-] Mencapai akhir halaman SINTA.")
#                 break
                
#             for item in items:
#                 # Ekstraksi Elemen HTML
#                 title_tag = item.find('div', class_='ar-title').find('a') if item.find('div', class_='ar-title') else None
#                 judul = title_tag.text.strip() if title_tag else ""
#                 garuda_link = title_tag['href'] if title_tag else ""
                
#                 pub_tag = item.find('a', class_='ar-pub')
#                 jurnal_mentah = pub_tag.text.strip() if pub_tag else ""
#                 jurnal = jurnal_mentah.split(" Vol.")[0].strip() if " Vol." in jurnal_mentah else jurnal_mentah
                
#                 year_tag = item.find('a', class_='ar-year')
#                 tahun = year_tag.text.strip() if year_tag else ""
                
#                 cited_tag = item.find('a', class_='ar-cited')
#                 doi_text = cited_tag.text.strip() if cited_tag else ""
#                 doi = doi_text.replace("DOI:", "").strip() if "DOI:" in doi_text else ""
                
#                 issn_match = re.findall(r'\d{4}-\d{3}[\dxX]', item.text)
#                 issn_all = ";".join(set(issn_match)) if issn_match else ""
                
#                 print(f"    -> [Ekstraksi Data] {judul[:40]}...")
#                 abstrak = fetch_garuda_abstract(garuda_link)
#                 sinta_tier = fetch_historical_sinta_tier(jurnal, tahun)
                
#                 # Pemetaan 24 Kolom (Simetris dengan Scopus)
#                 row = {
#                     "paper_id": "", # Dikosongkan untuk diisi deduplikasi nanti
#                     "judul": judul,
#                     "penulis": "",  # Ditimpa oleh OpenAlex nanti
#                     "penulis_id": "",
#                     "tahun": tahun,
#                     "tgl_publikasi": "",
#                     "total_kutipan": "0", # Metrik sitasi diatur dari Scopus/OpenAlex
#                     "abstract": abstrak,
#                     "doi": doi,
#                     "link_external": garuda_link,
#                     "jurnal": jurnal,
#                     "scopus_tier_akhir": "",
#                     "scopus_rata_rata_q": "",
#                     "scopus_detail_bidang": "",
#                     "sinta_tier_historis": sinta_tier, # Kolom Khusus Nasional
#                     "tipe_publikasi": "Journal",
#                     "tipe_sumber": "Journal",
#                     "issn_l": "",
#                     "issn_all": issn_all,
#                     "penerbit": "",
#                     "volume": "",
#                     "issue": "",
#                     "category_bahasa": "",
#                     "scraped_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#                 }
#                 all_entries.append(row)
#                 time.sleep(0.5)
                
#         except Exception as e:
#             print(f"[!] Error Halaman {page}: {e}")
#             break
            
#     return all_entries

# # ── 5. Eksekutor & Formatting CSV ─────────────────────────────────────────────
# if __name__ == "__main__":
#     print("MEMULAI DATA COLLECTION (SINTA MASTER)")
#     print("=" * 60)
    
#     # Ganti max_pages sesuai kebutuhan (misal 150 untuk seluruh dokumen Petra)
#     master_sinta = scrape_sinta_master_pcu("408", max_pages=3)
    
#     if master_sinta:
#         df = pd.DataFrame(master_sinta)
        
#         # Penegasan urutan kolom agar presisi dengan Scopus
#         urutan_kolom = [
#             "paper_id", "judul", "penulis", "penulis_id", "tahun", "tgl_publikasi",
#             "total_kutipan", "abstract", "doi", "link_external", "jurnal", 
#             "scopus_tier_akhir", "scopus_rata_rata_q", "scopus_detail_bidang",
#             "sinta_tier_historis", 
#             "tipe_publikasi", "tipe_sumber", "issn_l", "issn_all", "penerbit", 
#             "volume", "issue", "category_bahasa", "scraped_at"
#         ]
        
#         df = df.reindex(columns=urutan_kolom)
        
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M")
#         file_path = OUTPUT_DIR / f"sinta_master_pcu_{timestamp}.csv"
#         df.to_csv(file_path, index=False, encoding="utf-8")
        
#         print("\n" + "=" * 60)
#         print(f"SELESAI. Total Dokumen SINTA Terkumpul: {len(master_sinta)}")
#         print(f"File tersimpan di:\n{file_path}")
#     print("=" * 60)

