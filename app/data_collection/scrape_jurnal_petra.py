import time
import re
import requests
import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path

# ── 1. Setup Direktori Output ─────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_CSV = BASE_DIR / "data" / "publikasi" / "jurnal_internal_petra.csv"

# Konfigurasi Anti-Blokir
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# ── 2. Fungsi Ekstraksi ISSN ──────────────────────────────────────────────────
def bersihkan_issn(teks):
    """Menghapus tanda hubung dan spasi agar format seragam 8 digit."""
    if not teks: return ""
    bersih = str(teks).replace("-", "").replace(" ", "").strip()
    if bersih == "0" or bersih == "": return ""
    return bersih

# ── 3. Modul Scraper 1: SINTA ─────────────────────────────────────────────────
def scrape_sinta(affiliation_id=408, max_pages=3):
    print("\n[*] Memulai scraping dari SINTA...")
    hasil = []

    for page in range(1, max_pages + 1):
        url = f"https://sinta.kemdiktisaintek.go.id/journals/index/{affiliation_id}?page={page}"
        print(f"    -> Mengakses SINTA Halaman {page}...")
        try:
            response = requests.get(url, headers=HEADERS, timeout=15)
            if response.status_code != 200: continue

            soup = BeautifulSoup(response.text, "html.parser")
            items = soup.find_all("div", class_="col-lg meta-side")

            for item in items:
                nama_tag = item.find("div", class_="affil-name")
                nama_jurnal = nama_tag.text.strip().replace("\n", "").replace("  ", " ").replace(" \uf058", "") if nama_tag else ""
                
                # Ekstrak Link SINTA
                a_tag = nama_tag.find('a') if nama_tag else None
                link = a_tag['href'] if a_tag and a_tag.has_attr('href') else ""
                if link and not link.startswith('http'):
                    link = "https://sinta.kemdiktisaintek.go.id" + link

                p_issn, e_issn = "", ""
                id_div = item.find("div", class_="profile-id")
                if id_div:
                    teks_id = id_div.text
                    p_match = re.search(r"P-ISSN\s*:\s*([0-9X-]+)", teks_id, re.IGNORECASE)
                    if p_match: p_issn = bersihkan_issn(p_match.group(1))

                    e_match = re.search(r"E-ISSN\s*:\s*([0-9X-]+)", teks_id, re.IGNORECASE)
                    if e_match: e_issn = bersihkan_issn(e_match.group(1))

                hasil.append({
                    "nama_jurnal": nama_jurnal,
                    "p_issn": p_issn,
                    "e_issn": e_issn,
                    "sumber_data": "SINTA",
                    "link": link
                })
        except Exception as e:
            print(f"    [!] Gagal SINTA hal {page}: {e}")
            
    print(f"    -> Selesai SINTA. Didapat {len(hasil)} entri.")
    return hasil

# ── 4. Modul Scraper 2: Garuda Publisher (Versi Anti-Timeout) ───────────────
def scrape_garuda(publisher_id=15, max_pages=10):
    print("\n[*] Memulai scraping dari Garuda...")
    hasil = []
    
    for page in range(1, max_pages + 1):
        url = f"https://garuda.kemdiktisaintek.go.id/publisher/view/{publisher_id}?page={page}"
        print(f"    -> Mengakses Garuda Halaman {page}...")
        
        sukses_halaman_ini = False
        
        # Sistem Retry: Coba maksimal 3 kali jika terjadi Timeout
        for attempt in range(3):
            try:
                # Waktu tunggu dinaikkan jadi 30 detik
                response = requests.get(url, headers=HEADERS, timeout=30)
                
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, "html.parser")
                    titles = soup.find_all('a', class_='title-journal')
                    
                    if not titles: 
                        sukses_halaman_ini = True
                        break # Halaman kosong (sudah habis)
                        
                    for t in titles:
                        row = t.find_parent('tr')
                        nama_jurnal = t.text.replace('<xmp>', '').replace('</xmp>', '').strip()
                        link = "https://garuda.kemdiktisaintek.go.id" + t['href'] if t.has_attr('href') else ""
                        
                        p_issn, e_issn = "", ""
                        if row:
                            row_text = row.text
                            p_match = re.search(r'(?<!E)ISSN\s*:\s*([0-9X-]+)', row_text, re.IGNORECASE)
                            if p_match: p_issn = bersihkan_issn(p_match.group(1))
                                
                            e_match = re.search(r'EISSN\s*:\s*([0-9X-]+)', row_text, re.IGNORECASE)
                            if e_match: e_issn = bersihkan_issn(e_match.group(1))
                                
                        hasil.append({
                            "nama_jurnal": nama_jurnal,
                            "p_issn": p_issn,
                            "e_issn": e_issn,
                            "sumber_data": "Garuda",
                            "link": link
                        })
                    
                    sukses_halaman_ini = True
                    break # Berhasil! Keluar dari loop attempt
                    
                else:
                    print(f"       [!] HTTP {response.status_code}. Mencoba ulang...")
                    time.sleep(2)
                    
            except Exception as e:
                print(f"       [!] Timeout di percobaan {attempt+1}. Menghela napas sejenak...")
                time.sleep(3) # Istirahat 3 detik sebelum mencoba lagi
                
        if not sukses_halaman_ini:
            print(f"    [X] Gagal total di halaman {page} setelah 3 kali percobaan. Lewati.")
            break # Jika sudah gagal 3 kali beruntun, hentikan scraping Garuda agar tidak stuck
            
        # Sopan santun kepada server Garuda (Istirahat 2 detik antar halaman)
        time.sleep(2)
            
    print(f"    -> Selesai Garuda. Didapat {len(hasil)} entri.")
    return hasil

# ── 5. Modul Scraper 3: Portal Publikasi Petra ───────────────────────────────
def scrape_publication_petra():
    print("\n[*] Memulai scraping dari publication.petra.ac.id...")
    url = "https://publication.petra.ac.id/"
    hasil = []

    try:
        response = requests.get(url, timeout=15)
        soup = BeautifulSoup(response.text, "html.parser")
        journal_div = soup.find("div", class_="journals")
        if journal_div:
            items = journal_div.find_all("li")
            for item in items:
                nama_tag = item.find("h3")
                if not nama_tag: continue
                nama_jurnal = nama_tag.text.strip().replace("\n", "")
                
                a_tag = nama_tag.find('a')
                link = a_tag['href'] if a_tag and a_tag.has_attr('href') else ""

                p_issn, e_issn = "", ""
                desc_div = item.find("div", class_="description")
                teks_desc = desc_div.text if desc_div else ""

                e_match = re.search(r"e-ISSN\s*[^0-9a-zA-Z]*([0-9]{4}-?[0-9]{3}[0-9xX])", teks_desc, re.IGNORECASE)
                if e_match: e_issn = bersihkan_issn(e_match.group(1))

                p_match = re.search(r"(?<!e-)ISSN\s*[^0-9a-zA-Z]*([0-9]{4}-?[0-9]{3}[0-9xX])", teks_desc, re.IGNORECASE)
                if p_match: p_issn = bersihkan_issn(p_match.group(1))

                hasil.append({
                    "nama_jurnal": nama_jurnal,
                    "p_issn": p_issn,
                    "e_issn": e_issn,
                    "sumber_data": "Web Petra",
                    "link": link
                })
    except Exception as e:
        print(f"    [!] Gagal portal Petra: {e}")

    print(f"    -> Selesai Web Petra. Didapat {len(hasil)} entri.")
    return hasil

# ── 6. Eksekusi & Smart Merge ────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("SCRAPER KAMUS MASTER JURNAL PETRA (SINTA + GARUDA + WEB)")
    print("=" * 60)

    # 1. Kumpulkan semua data mentah
    raw_sinta = scrape_sinta()
    raw_garuda = scrape_garuda()
    raw_petra = scrape_publication_petra()
    
    semua_raw = raw_sinta + raw_garuda + raw_petra
    
    # 2. Algoritma Penggabungan Cerdas (Dictionary-based Merge)
    kamus_jurnal = {}
    
    for row in semua_raw:
        # Gunakan nama jurnal huruf kecil sebagai kunci untuk mencocokkan
        kunci = row['nama_jurnal'].lower().strip()
        
        if kunci not in kamus_jurnal:
            # Jika belum ada, buat entri baru
            kamus_jurnal[kunci] = {
                "nama_jurnal": row['nama_jurnal'],
                "p_issn": row['p_issn'],
                "e_issn": row['e_issn'],
                "sumber_data": [row['sumber_data']],
                "link": [row['link']] if row['link'] else []
            }
        else:
            # Jika sudah ada, LENGKAPI data yang kosong
            existing = kamus_jurnal[kunci]
            
            if not existing['p_issn'] and row['p_issn']: 
                existing['p_issn'] = row['p_issn']
            if not existing['e_issn'] and row['e_issn']: 
                existing['e_issn'] = row['e_issn']
                
            if row['sumber_data'] not in existing['sumber_data']:
                existing['sumber_data'].append(row['sumber_data'])
                
            if row['link'] and row['link'] not in existing['link']:
                existing['link'].append(row['link'])

    # 3. Format ulang List menjadi String agar rapi di CSV
    data_final = []
    for val in kamus_jurnal.values():
        val['sumber_data'] = " + ".join(val['sumber_data'])
        val['link'] = " | ".join(val['link'])
        data_final.append(val)

    if data_final:
        df = pd.DataFrame(data_final)
        
        # Sortir secara alfabetik agar enak dibaca
        df = df.sort_values(by="nama_jurnal").reset_index(drop=True)

        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

        print("\n" + "=" * 60)
        print(f"Smart Merge berhasil! Memadatkan data menjadi {len(df)} Jurnal Unik.")
        print(f"File master tersimpan di: {OUTPUT_CSV.name}")
    else:
        print("\n Gagal. Tidak ada data yang berhasil ditarik.")