import csv
import time
import undetected_chromedriver as uc
from bs4 import BeautifulSoup

SECTION_VALID = {"pbs leaders", "academicians"}

driver = uc.Chrome()
driver.get("https://pbs.petra.ac.id/")

print("Tunggu 10 detik...")
time.sleep(10)

soup = BeautifulSoup(driver.page_source, "html.parser")

carousels = soup.find_all("div", attrs={"role": "region", "aria-roledescription": "carousel"})

dosen_pbs = []

for i, carousel in enumerate(carousels):
    heading = carousel.find_previous("div", class_=lambda c: c and "font-semibold" in c)
    section_name = heading.text.strip() if heading else f"Section {i+1}"

    # Skip kalau bukan section yang kita mau
    if section_name.lower() not in SECTION_VALID:
        print(f"[SKIP] Section: {section_name}")
        continue

    print(f"\n--- {section_name} ---")
    slides = carousel.find_all("div", attrs={"role": "group"})
    for slide in slides:
        nama_el = slide.find("div", class_=lambda c: c and "text-xl" in c and "font-semibold" in c)
        posisi_el = slide.find("div", class_=lambda c: c and "text-secondary" in c)

        nama = nama_el.text.strip() if nama_el else ""
        posisi = posisi_el.text.strip() if posisi_el else ""

        if nama:
            dosen_pbs.append({
                "jurusan": "Global Entrepreneurship and Innovation",
                "url_jurusan": "https://pbs.petra.ac.id/",
                "nama_dosen": nama,
                "posisi": posisi
            })
            print(f"  -> {nama} | {posisi}")

driver.quit()

# Baca CSV yang sudah ada dulu
output_file = "data/dosen_petra_2.csv"
existing = []
existing_keys = set()  # untuk cek duplikat

with open(output_file, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        existing.append(row)
        # Key unik = jurusan + nama dosen
        existing_keys.add((row["jurusan"], row["nama_dosen"]))

# Filter PBS yang belum ada
new_entries = []
for d in dosen_pbs:
    key = (d["jurusan"], d["nama_dosen"])
    if key not in existing_keys:
        new_entries.append(d)
    else:
        print(f"[SKIP DUPLIKAT] {d['nama_dosen']}")

print(f"\nData lama: {len(existing)} dosen")
print(f"Data baru PBS: {len(new_entries)} dosen")

# Gabung dan simpan
all_data = existing + new_entries
with open(output_file, "w", newline="", encoding="utf-8") as f:
    fieldnames = ["jurusan", "url_jurusan", "nama_dosen", "posisi"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_data)

print(f"Total akhir: {len(all_data)} dosen tersimpan di {output_file}")