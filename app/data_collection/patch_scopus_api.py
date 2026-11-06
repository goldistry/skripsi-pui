import pandas as pd
import requests
import time
import re
from datetime import datetime
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ── 1. Setup Kredensial & Direktori ───────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "data" / "publikasi"

# Input ini membaca hasil akhir dari skrip Gemini Anda
FILE_INPUT = OUTPUT_DIR / "data_publikasi_dengan_deteksi_bahasa.csv"
API_KEY = "712ebe2e11321a3ffdbc162f8e71caad"
SCOPUS_SEARCH_URL = "https://api.elsevier.com/content/search/scopus"

session = requests.Session()
retries = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retries))
session.headers.update({"X-ELS-APIKey": API_KEY, "Accept": "application/json"})

# ── 2. Logika Patcher Terintegrasi Gemini ─────────────────────────────────────
def patch_scopus(doi: str, issn_gabungan: str, judul: str, bahasa_judul: str) -> dict:
    query = ""
    tipe = ""
    
    # 1. Prioritas Pertama: Eksekusi jika ada DOI
    if doi:
        query = f"DOI({doi})"
        tipe = "DOI"
        
    # 2. Prioritas Kedua: Eksekusi jika ada ISSN dan Gemini bilang ini Bahasa Inggris
    elif issn_gabungan and str(bahasa_judul).strip().lower() == "en":
        issn_utama = str(issn_gabungan).split(";")[0].replace("-", "").strip()
        judul_bersih = re.sub(r'[^a-zA-Z0-9\s]', '', str(judul)).strip()
        
        if issn_utama and judul_bersih:
            query = f"ISSN({issn_utama}) AND TITLE({{{judul_bersih}}})"
            tipe = "ISSN+TITLE (EN)"
            
    if not query: return {}
        
    print(f"    [API] Menambal via {tipe} | Kueri: {query[:30]}...")
    try:
        res = session.get(SCOPUS_SEARCH_URL, params={"query": query, "view": "STANDARD"}, timeout=10)
        if res.status_code == 200:
            data = res.json().get("search-results", {}).get("entry", [])
            if data and "error" not in data[0]:
                return {
                    "scopus_id": data[0].get("dc:identifier", "").replace("SCOPUS_ID:", ""),
                    "jurnal": data[0].get("prism:publicationName", ""),
                    "link": data[0].get("link", [{}])[2].get("@href", "") if len(data[0].get("link", [])) > 2 else ""
                }
        time.sleep(0.5)
    except Exception: pass
    return {}

# ── 3. Eksekutor Patching ─────────────────────────────────────────────────────
if __name__ == "__main__":
    df = pd.read_csv(FILE_INPUT)
    
    print("\n[*] Memulai Penambalan Scopus Berbasis Deteksi AI...")
    for idx, row in df.iterrows():
        # Hanya tembak paper yang ditandai sebagai yatim dari skrip merge pertama
        if row['scopus_tier_akhir'] == "Yatim Garuda":
            
            doi = str(row['doi']).strip() if pd.notna(row['doi']) else ""
            issn = str(row['issn_all']).strip() if pd.notna(row['issn_all']) else ""
            judul = str(row['judul'])
            bahasa = str(row.get('bahasa_judul_asli', '')) # Data hasil Gemini
            
            hasil = patch_scopus(doi, issn, judul, bahasa)
            
            if hasil:
                print(f"      => BERHASIL! Ditemukan di Scopus: {hasil['scopus_id']}")
                df.at[idx, 'penulis_id'] = f"Scopus:TBA | {row['penulis_id']}"
                df.at[idx, 'jurnal'] = hasil['jurnal']
                df.at[idx, 'link_external'] = hasil['link']
                df.at[idx, 'scopus_tier_akhir'] = "Needs API Serial Check"
            else:
                # Jika tidak tembus juga, kembalikan menjadi kosong agar diselesaikan OpenAlex
                df.at[idx, 'scopus_tier_akhir'] = "Unranked"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    file_output = OUTPUT_DIR / f"MASTER_KONSOLIDASI_FINAL_{timestamp}.csv"
    df.to_csv(file_output, index=False, encoding="utf-8")
    print(f"\nSelesai! File Final (Siap OpenAlex/Translate) di: {file_output}")