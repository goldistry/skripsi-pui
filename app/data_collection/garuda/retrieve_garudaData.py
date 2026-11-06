import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import re
import sys
from urllib.parse import quote
from datetime import datetime
from pathlib import Path

# ── 1. Setup Direktori & Konfigurasi Dasar ────────────────────────────────────
def _find_base_dir(start: Path) -> Path:
    """Naik folder demi folder sampai ketemu data/dosen/Dosen.csv (root proyek).
    Tidak bergantung angka parents[N], jadi aman walau file dipindah ke subfolder."""
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")

BASE_DIR = _find_base_dir(Path(__file__).resolve())
OUTPUT_DIR = BASE_DIR / "data" / "publikasi" / "garuda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Definisikan jalur persis ke file Dosen.csv Anda
DOSEN_FILE_PATH = BASE_DIR / "data" / "dosen" / "Dosen.csv"

# Pakai tokenisasi nama yang SAMA dengan filter/fetch lain (buang gelar & inisial)
sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from dosen_matcher import name_tokens  # noqa: E402

# Kata penanda institusi lain. Dicocokkan sebagai KATA UTUH (\b...\b), bukan substring,
# supaya 'pt' tidak ikut mengenai 'Dept.' / 'Adaptive', dan 'stain' tidak mengenai 'Sustainable'.
BLACKLIST_RE = re.compile(r"\b(" + "|".join(re.escape(b) for b in [
    "universitas", "university", "univ",
    "institut", "institute",
    "politeknik", "polytechnic",
    "sekolah tinggi", "stmik", "stie", "stkip", "stikes", "stain",
    "akademi", "academy",
    "rsud", "rumah sakit", "dinas", "kementerian", "pt", "mahasiswa pascasarjana", "mahasiswa", "smk", "muhammadiyah",
]) + r")\b")

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
sinta_history_cache = {}

# ── FUNGSI PEMOTONG NAMA DOSEN (>2 KATA) ──────────────────────────────────────
def format_nama_pencarian(nama: str) -> str:
    """Jika nama > 2 kata, ambil kata pertama dan terakhir saja."""
    if not isinstance(nama, str): return ""
    kata = nama.strip().split()
    if len(kata) > 2:
        return f"{kata[0]} {kata[-1]}"
    return nama.strip()

# ── 2. SINTA History Extraction ───────────────────────────────────────────────
def fetch_historical_sinta_tier(journal_name: str, target_year: str) -> tuple:
    if not journal_name: return "Unranked", ""
    
    full_clean_name = journal_name.lower().strip()
    
    if full_clean_name in sinta_history_cache:
        cached_data = sinta_history_cache[full_clean_name]
        return cached_data.get("tiers", {}).get(str(target_year), "Unranked"), cached_data.get("issn", "")
        
    primary_name = re.split(r'[:(]', journal_name)[0].strip().lower()
    search_url = f"https://sinta.kemdiktisaintek.go.id/journals?q={quote(primary_name)}"
    
    try:
        res = session.get(search_url, timeout=15)
        soup = BeautifulSoup(res.text, 'html.parser')
        affil_divs = soup.find_all('div', class_='affil-name')
        profile_url = ""
        
        if not affil_divs:
            sinta_history_cache[full_clean_name] = {"tiers": {}, "issn": ""}
            return "Unranked", ""
            
        for div in affil_divs:
            a_tag = div.find('a')
            if a_tag:
                found_name = a_tag.text.strip().lower()
                if (full_clean_name == found_name) or (primary_name == found_name) or (re.search(rf'\b{re.escape(primary_name)}\b', found_name)):
                    profile_url = a_tag['href']
                    break
                    
        if not profile_url:
            sinta_history_cache[full_clean_name] = {"tiers": {}, "issn": ""}
            return "Unranked", ""
            
        time.sleep(1) 
        prof_res = session.get(profile_url, timeout=15)
        prof_soup = BeautifulSoup(prof_res.text, 'html.parser')
        
        issn_p, issn_e = "", ""
        code_tag = prof_soup.find('a', class_='affil-code')
        if code_tag:
            code_text = code_tag.text
            p_match = re.search(r'P-ISSN\s*:\s*([\d\w\-]+)', code_text, re.IGNORECASE)
            if p_match: issn_p = p_match.group(1).strip()
            e_match = re.search(r'E-ISSN\s*:\s*([\d\w\-]+)', code_text, re.IGNORECASE)
            if e_match: issn_e = e_match.group(1).strip()
        combined_issn = f"{issn_p}; {issn_e}".strip("; ")
        
        history_dict = {}
        table = prof_soup.find('table', class_='table-borderless')
        if table:
            rows = table.find_all('tr')
            if len(rows) >= 2:
                years = [td.text.strip() for td in rows[0].find_all('td')]
                tiers = []
                for td in rows[1].find_all('td'):
                    tooltip = td.get('data-original-title') or td.get('title') or ""
                    tier_val = tooltip.replace("Sinta ", "S").upper() if "Sinta" in tooltip else "Unranked"
                    tiers.append(tier_val)
                history_dict = dict(zip(years, tiers))
        
        sinta_history_cache[full_clean_name] = {"tiers": history_dict, "issn": combined_issn}
        return history_dict.get(str(target_year), "Unranked"), combined_issn
        
    except Exception:
        return "Unranked", ""

# ── 3. Garuda Broad Author ID Extraction (DENGAN SMART FILTER) ────────────────
def fetch_all_garuda_ids_broad(search_name: str, target_author: str) -> list:
    query_name = quote(search_name)
    author_profiles = []
    page = 1
    
    # Deteksi apakah nama asli dosen hanya 1 kata (setelah buang gelar/inisial)
    target_tokens = name_tokens(target_author)
    is_single_word_name = len(target_tokens) == 1
    
    while True:
        url = f"https://garuda.kemdiktisaintek.go.id/author?q={query_name}&page={page}"
        try:
            res = session.get(url, timeout=15)
            soup = BeautifulSoup(res.text, 'html.parser')
            
            author_rows = soup.find_all('div', style=lambda value: value and 'border-bottom: 1px solid' in value)
            if not author_rows:
                author_rows = soup.find_all('tr')
                
            links_found = False
            for row in author_rows:
                link_tag = row.find('a', href=re.compile(r'/author/view/'))
                if link_tag:
                    links_found = True
                    author_id = link_tag['href'].split('/')[-1]
                    nama_dosen = link_tag.text.strip()
                    nama_dosen_lower = nama_dosen.lower()
                    
                    # --- FILTER 1: PROTEKSI NAMA TUNGGAL ---
                    # Dosen "Yulia": terima profil "Yulia", "Yulia Yulia", "Yulia ." (kata yg sama),
                    # tolak "Yulia Setia" / "Yulia Kendengis" (ada kata lain).
                    if is_single_word_name and name_tokens(nama_dosen) != target_tokens:
                        continue
                    
                    # --- EKSTRAKSI TEKS AFILIASI ---
                    semua_teks = list(row.stripped_strings)
                    afiliasi_bersih = "Unknown Affiliation"
                    if len(semua_teks) > 1:
                        for teks in semua_teks[1:]:
                            if teks.lower() != nama_dosen_lower and not teks.isdigit() and teks.lower() != 'docs':
                                afiliasi_bersih = teks
                                break
                                
                    # --- FILTER 2: BLACKLIST INSTITUSI LAIN ---
                    af_low = afiliasi_bersih.lower()
                    is_petra = "petra" in af_low or "pcu" in af_low
                    is_unknown = "unknown" in af_low or af_low == "-" or af_low == ""
                    
                    # Jika bukan Petra dan Bukan Unknown, cek apakah ini kampus lain
                    if not (is_petra or is_unknown):
                        # Jika ada penanda kampus/instansi lain (kata utuh), JANGAN ambil profil ini
                        if BLACKLIST_RE.search(af_low):
                            continue
                    
                    # Jika lolos kedua filter, simpan ID-nya
                    author_profiles.append({
                        "id": author_id,
                        "afiliasi_tercatat": afiliasi_bersih
                    })
            
            if not links_found: break
            page += 1
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error extracting author IDs on page {page}: {e}")
            break
            
    return author_profiles

# ── 4. Garuda Document Scraping ───────────────────────────────────────────────
def fetch_garuda_documents(author_dict: dict) -> list:
    documents_per_id = []
    author_id = author_dict["id"]
    afiliasi_garuda = author_dict["afiliasi_tercatat"]
    page = 1
    
    while True:
        url = f"https://garuda.kemdiktisaintek.go.id/author/view/{author_id}?page={page}"
        try:
            res = session.get(url, timeout=15)
            soup = BeautifulSoup(res.text, 'html.parser')
            articles = soup.find_all('div', class_='article-item') 
            
            if not articles: break
                
            for art in articles:
                subtitle_tag = art.find('xmp', class_='subtitle-article')
                subtitle_text = subtitle_tag.text.strip() if subtitle_tag else ""
                
                year_match = re.search(r'\((\d{4})\)', subtitle_text)
                year = year_match.group(1) if year_match else ""
                
                if not year or not (2021 <= int(year) <= 2026):
                    continue 

                title_tag = art.find('a', class_='title-article')
                title = title_tag.text.strip() if title_tag else "Tanpa Judul"
                link_doc = "https://garuda.kemdiktisaintek.go.id" + title_tag['href'] if title_tag and 'href' in title_tag.attrs else ""
                
                author_tags = art.find_all('a', class_='author-article')
                authors = "; ".join([a.text.strip() for a in author_tags]) if author_tags else ""
                
                journal = subtitle_text.split(" Vol")[0].strip() if " Vol" in subtitle_text else subtitle_text
                
                publisher_tag = art.find('i', string=re.compile(r'Publisher', re.IGNORECASE))
                publisher = publisher_tag.find_next_sibling('xmp').text.strip() if publisher_tag and publisher_tag.find_next_sibling('xmp') else ""
                
                abs_tag = art.find('xmp', class_='abstract-article')
                abstract = abs_tag.text.strip() if abs_tag else ""
                
                doi_value = ""
                action_links = art.find_all('a', class_='title-citation')
                for act_link in action_links:
                    href_val = act_link.get('href', '')
                    if 'doi.org/' in href_val or 'doi=' in href_val or 'article/view/' in href_val:
                        doi_match = re.search(r'(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)', href_val)
                        if doi_match:
                            doi_value = doi_match.group(1)
                            break
                
                sinta_tier, journal_issn = fetch_historical_sinta_tier(journal, year)
                
                row = {
                    "paper_id": "", 
                    "judul": title,
                    "penulis": authors,
                    "penulis_id": author_id,
                    "afiliasi_garuda": afiliasi_garuda, 
                    "tahun": year,
                    "tgl_publikasi": "",
                    "total_kutipan": "0", 
                    "abstract": abstract,
                    "doi": doi_value, 
                    "link_external": link_doc,
                    "jurnal": journal,
                    "penerbit": publisher, 
                    "scopus_tier_akhir": "",
                    "scopus_rata_rata_q": "",
                    "scopus_detail_bidang": "",
                    "sinta_tier_historis": sinta_tier,
                    "tipe_publikasi": "Journal",
                    "tipe_sumber": "Journal",
                    "issn_l": "",
                    "issn_all": journal_issn, 
                    "volume": "",
                    "issue": "",
                    "category_bahasa": "",
                    "scraped_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                documents_per_id.append(row)
            
            page += 1
            time.sleep(0.5) 
            
        except Exception as e:
            print(f"Error page {page} ID {author_id}: {e}")
            break
            
    return documents_per_id

# ── 5. Main Execution (Auto-Save & Auto-Resume) ────────────────────────
if __name__ == "__main__":
    print(f"[*] Memeriksa file dosen di: {DOSEN_FILE_PATH}")
        
    try:
        df_dosen = pd.read_csv(DOSEN_FILE_PATH)
        author_list = df_dosen['Nama'].dropna().tolist()
        print(f"[*] Berhasil memuat {len(author_list)} nama dosen dari file.")
    except Exception as e:
        print(f"[!] ERROR saat membaca CSV: {e}")
        exit()
        
    # --- SETUP AUTO-SAVE & RESUME ---
    LOG_FILE = OUTPUT_DIR / "log_dosen_garuda_terproses.txt"
    TEMP_CSV = OUTPUT_DIR / "master_garuda_temp.csv"
    
    dosen_terproses = set()
    if LOG_FILE.exists():
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            dosen_terproses = set([line.strip() for line in f.readlines()])
            
    column_order = [
        "paper_id", "judul", "penulis", "penulis_id", "afiliasi_garuda", 
        "tahun", "tgl_publikasi", "total_kutipan", "abstract", "doi", 
        "link_external", "jurnal", "penerbit", "scopus_tier_akhir", 
        "scopus_rata_rata_q", "scopus_detail_bidang", "sinta_tier_historis", 
        "tipe_publikasi", "tipe_sumber", "issn_l", "issn_all", 
        "volume", "issue", "category_bahasa", "scraped_at"
    ]
    # --------------------------------
    
    for urutan, target_author in enumerate(author_list, start=1):
        # Fitur Auto-Resume: Melewati dosen yang sudah ada di catatan log
        if target_author in dosen_terproses:
            print(f"[{urutan}/{len(author_list)}] SKIP: {target_author.upper()} (Sudah terproses sebelumnya)")
            continue
            
        search_name = format_nama_pencarian(target_author)
        print(f"\n[{urutan}/{len(author_list)}] Processing BROAD SEARCH: {search_name.upper()} (Asli: {target_author})")
        
        # Sekarang fungsi ini menerima 2 parameter (nama pencarian dan nama asli)
        author_profiles = fetch_all_garuda_ids_broad(search_name, target_author)
        print(f"  -> Found {len(author_profiles)} fragmented IDs.")
        
        batch_dosen_ini = []
        for profile in author_profiles:
            document_batch = fetch_garuda_documents(profile)
            batch_dosen_ini.extend(document_batch)
            print(f"  -> Extracted {len(document_batch)} documents from ID {profile['id']} ({profile['afiliasi_tercatat'][:30]}...).")
            time.sleep(1) 
            
        # Fitur Auto-Save: Langsung simpan data dosen ini ke CSV sementara
        if batch_dosen_ini:
            df_batch = pd.DataFrame(batch_dosen_ini).reindex(columns=column_order)
            
            # Jika file belum ada, buat baru beserta header. Jika sudah ada, append (tempel di bawahnya).
            if not TEMP_CSV.exists():
                df_batch.to_csv(TEMP_CSV, index=False, encoding="utf-8")
            else:
                df_batch.to_csv(TEMP_CSV, mode='a', header=False, index=False, encoding="utf-8")
                
        # Catat keberhasilan dosen ini ke dalam log agar tidak diulang saat script mati
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(target_author + "\n")
            
    # --- TAHAP FINALISASI & PEMBERSIHAN ---
    print("\n[*] Ekstraksi semua dosen selesai. Memulai pembersihan data final...")
    if TEMP_CSV.exists():
        df_raw = pd.read_csv(TEMP_CSV)
        
        # Membersihkan duplikasi (paper sama dari profil berbeda).
        # Kunci = judul dinormalisasi + tahun. Kalau dobel, UTAMAKAN baris yang afiliasinya Petra.
        df_raw["_key"] = (df_raw["judul"].astype(str).str.lower()
                          .str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
                          + "|" + df_raw["tahun"].astype(str))
        df_raw["_petra"] = df_raw["afiliasi_garuda"].astype(str).str.lower().str.contains("petra|pcu")
        df_clean = (df_raw.sort_values("_petra", ascending=False, kind="stable")
                          .drop_duplicates(subset=["_key"], keep="first")
                          .sort_index()
                          .drop(columns=["_key", "_petra"]))
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        FINAL_CSV = OUTPUT_DIR / f"MASTER_GARUDA_SINTA_FINAL_{timestamp}.csv"
        
        df_clean.to_csv(FINAL_CSV, index=False, encoding="utf-8")
        print(f"Completed! Total dokumen unik (2021-2026): {len(df_clean)}")
        print(f"File master siap digabungkan: {FINAL_CSV}")
    else:
        print("\nTidak ada dokumen publikasi yang ditemukan untuk seluruh dosen pada rentang tahun 2021-2026.")