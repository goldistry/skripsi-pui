from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import time
import csv


# Setup Chrome (headless = tidak buka jendela browser)
options = webdriver.ChromeOptions()
options.add_argument("--headless")
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")

driver = webdriver.Chrome(
    service=Service(ChromeDriverManager().install()),
    options=options
)

driver.get("https://petra.ac.id/program")

# Tunggu elemen program-link muncul
wait = WebDriverWait(driver, 15)
wait.until(EC.presence_of_all_elements_located((By.CSS_SELECTOR, "a.program-link")))

# Ambil semua link jurusan
links = driver.find_elements(By.CSS_SELECTOR, "a.program-link")

results = []
for link in links:
    href = link.get_attribute("href")
    text = link.text.strip()
    results.append({"jurusan": text, "url": href})
    print(f"{text} -> {href}")

driver.quit()

with open("data/jurusan_petra.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["jurusan", "url"])
    writer.writeheader()
    writer.writerows(results)

print("Tersimpan di jurusan_petra.csv")