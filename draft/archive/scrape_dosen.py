import csv
import time
import undetected_chromedriver as uc
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By
from bs4 import BeautifulSoup

options = uc.ChromeOptions()
driver = uc.Chrome(options=options)

# URL yang di-skip
SKIP_URLS = {
    "https://pbs.petra.ac.id/",
    "https://nsp.petra.ac.id/",
}

# Posisi yang valid untuk filter (hindari staff admin, mahasiswa, dll)
POSISI_VALID = {
    "dosen", "ketua program studi", "wakil dekan", "dekan",
    "kepala", "adjunct", "professor", "lektor", "asisten",
    "koordinator", "sekretaris program"
}

def posisi_valid(posisi):
    """Cek apakah posisi ini dosen/akademik, bukan admin/mahasiswa"""
    if not posisi:
        return False
    posisi_lower = posisi.lower()
    return any(p in posisi_lower for p in POSISI_VALID)

def tunggu_cloudflare(driver, timeout=30):
    print("  Menunggu Cloudflare...")
    start = time.time()
    while time.time() - start < timeout:
        if "just a moment" not in driver.title.lower() and "performing security" not in driver.page_source.lower():
            print("  Lolos Cloudflare!")
            return True
        time.sleep(1)
    print("  Timeout Cloudflare!")
    return False

def ambil_dosen(driver, filter_posisi=False):
    time.sleep(10)
    soup = BeautifulSoup(driver.page_source, "html.parser")
    cards = soup.find_all("div", class_="wrapperauthor")
    hasil = []
    for card in cards:
        h5 = card.find("h5")
        h6 = card.find("h6")
        nama = h5.text.strip() if h5 else ""
        posisi = h6.text.strip() if h6 else ""
        if not nama:
            continue
        # Filter posisi kalau diminta
        if filter_posisi and not posisi_valid(posisi):
            print(f"  [SKIP] {nama} | {posisi} (bukan dosen/akademik)")
            continue
        hasil.append({"nama_dosen": nama, "posisi": posisi})
    return hasil

# URL yang perlu filter posisi (ada staff admin / mahasiswa ikut)
FILTER_POSISI_URLS = {
    "https://dm.petra.ac.id/",
    "https://smed.petra.ac.id/",
}

# Baca CSV jurusan
jurusan_data = []
with open("data/jurusan_petra.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        jurusan_data.append(row)

# Deduplikasi URL
seen_urls = set()
jurusan_data_clean = []
for item in jurusan_data:
    url = item["url"]
    if url and url.strip() and url not in seen_urls:
        seen_urls.add(url)
        jurusan_data_clean.append(item)
    else:
        print(f"[SKIP] {item['jurusan']} (duplikat/kosong)")

all_dosen = []

for item in jurusan_data_clean:
    jurusan = item["jurusan"]
    url = item["url"]

    if url in SKIP_URLS:
        print(f"[SKIP] {jurusan} (dikecualikan)")
        continue

    print(f"\n[SCRAPING] {jurusan} -> {url}")

    # Retry logic untuk yang timeout
    max_retry = 3
    for attempt in range(max_retry):
        try:
            driver.set_page_load_timeout(60)  # timeout 60 detik
            driver.get(url)
            lolos = tunggu_cloudflare(driver)
            if not lolos:
                print(f"  Gagal lolos Cloudflare, skip...")
                break

            filter_posisi = url in FILTER_POSISI_URLS
            dosen_list = ambil_dosen(driver, filter_posisi=filter_posisi)

            if not dosen_list:
                print(f"  -> Tidak ada dosen ditemukan")
                break

            for d in dosen_list:
                all_dosen.append({
                    "jurusan": jurusan,
                    "url_jurusan": url,
                    "nama_dosen": d["nama_dosen"],
                    "posisi": d["posisi"]
                })
                print(f"  -> {d['nama_dosen']} | {d['posisi']}")
            break  # sukses, keluar retry

        except Exception as e:
            print(f"  [ERROR attempt {attempt+1}] {e}")
            if attempt < max_retry - 1:
                print(f"  Retry dalam 5 detik...")
                time.sleep(5)

driver.quit()

# Simpan hasil
output_file = "data/dosen_petra_2.csv"
with open(output_file, "w", newline="", encoding="utf-8") as f:
    fieldnames = ["jurusan", "url_jurusan", "nama_dosen", "posisi"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_dosen)

print(f"\nSelesai! Total {len(all_dosen)} dosen tersimpan di {output_file}")