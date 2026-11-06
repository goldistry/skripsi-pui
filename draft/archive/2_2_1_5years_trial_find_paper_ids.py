"""
Scholar Paper ID Finder - Dosen Universitas Kristen Petra
==========================================================
Membaca scholar_ids.csv, lalu untuk setiap scholar_id mengumpulkan
semua paper_id dari halaman profil Scholar via Selenium (undetected_chromedriver).

Fitur Baru:
- Filter Tahun (Early Stopping): Berhenti mengambil data jika menemukan paper lama.
- sortby=pubdate: Memastikan paper diurutkan dari yang terbaru.

INPUT : output/scholar_ids.csv
OUTPUT: output/trial_1/paper_ids.csv (dengan tambahan kolom 'year')
        output/trial_1/paper_ids.json
        output/trial_1/checkpoint_paper_ids.json
        output/trial_1/no_paper_ids.txt

CARA PAKAI:
    python find_paper_ids_trial1.py
    python find_paper_ids_trial1.py --limit 10           # test N dosen pertama
    python find_paper_ids_trial1.py --min-year 2021      # ambil data 2021-sekarang
    python find_paper_ids_trial1.py --reset              # mulai dari awal
"""

import argparse
import csv
import json
import logging
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path

import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────────────────────────────────────
INPUT_CSV       = "output/scholar_ids.csv"
OUTPUT_DIR      = "output/trial_1"                          
OUTPUT_CSV      = f"{OUTPUT_DIR}/paper_ids.csv"
OUTPUT_JSON     = f"{OUTPUT_DIR}/paper_ids.json"
CHECKPOINT_FILE = f"{OUTPUT_DIR}/checkpoint_paper_ids.json"
NO_PAPER_FILE   = f"{OUTPUT_DIR}/no_paper_ids.txt"

SCHOLAR_BASE    = "https://scholar.google.com"

DELAY_MIN       = 8
DELAY_MAX       = 15
DELAY_PAGE_MIN  = 2   # antar klik "show more"
DELAY_PAGE_MAX  = 4

# Filter jurusan default
DEFAULT_JURUSAN_KEYWORDS = [
    "Artificial Intelligence",
    "Business Information System",
    "Data Science and Analytics",
    "Informatics",
]

# Tambahan kolom 'year' untuk perhitungan time decay nantinya
CSV_COLUMNS = ["nama_dosen", "jurusan", "scholar_id", "paper_id", "year", "paper_url"]
# ─────────────────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{OUTPUT_DIR}/find_paper_ids.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


def jurusan_match(jurusan: str, keywords: list[str]) -> bool:
    jurusan_lower = jurusan.lower()
    return any(kw.lower() in jurusan_lower for kw in keywords)


def create_driver() -> uc.Chrome:
    options = uc.ChromeOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1280,900")
    options.add_argument("--lang=en-US")
    options.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
    driver = uc.Chrome(options=options, use_subprocess=True, version_main=147)
    driver.set_page_load_timeout(30)
    return driver


def get_paper_ids(driver: uc.Chrome, scholar_id: str, min_year: int) -> list[dict]:
    # URL di-sort berdasarkan tanggal publikasi (terbaru di atas)
    url = (
        f"{SCHOLAR_BASE}/citations"
        f"?hl=en&user={scholar_id}"
        f"&view_op=list_works&sortby=pubdate"
    )
    log.info(f"  Buka: {url}")

    try:
        driver.get(url)
    except WebDriverException as e:
        log.warning(f"  Load gagal: {e}")
        return []

    time.sleep(random.uniform(2, 4))

    # Deteksi CAPTCHA
    cur = driver.current_url.lower()
    if "sorry" in cur or "captcha" in cur:
        log.warning("  CAPTCHA! Tunggu 60s...")
        time.sleep(60)
        return []

    clicks = 0
    while True:
        # EARLY STOPPING: Cek apakah tahun publikasi yang sedang tampil sudah kedaluwarsa
        try:
            year_elements = driver.find_elements(By.CSS_SELECTOR, "td.gsc_a_y span.gsc_a_h")
            years = [int(y.text.strip()) for y in year_elements if y.text.strip().isdigit()]
            
            # Jika tahun terkecil di halaman saat ini lebih kecil dari min_year, stop klik!
            if years and min(years) < min_year:
                log.info(f"  Mencapai publikasi tahun {min(years)} (< {min_year}), berhenti klik 'Show more'.")
                break
        except Exception:
            pass # Lanjut jika ada error saat mengambil tahun

        # Klik "Show more"
        try:
            btn = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable((By.ID, "gsc_bpf_more"))
            )
            if not btn.is_enabled():
                break
            driver.execute_script("arguments[0].click();", btn)
            clicks += 1
            log.info(f"  Klik 'Show more' #{clicks}")
            time.sleep(random.uniform(DELAY_PAGE_MIN, DELAY_PAGE_MAX))
        except TimeoutException:
            break
        except Exception as e:
            log.warning(f"  Error klik show more: {e}")
            break

    log.info(f"  Total klik show more: {clicks}")

    # Ekstraksi Data Row per Row
    rows = driver.find_elements(By.CSS_SELECTOR, "tr.gsc_a_tr")
    log.info(f"  Baris paper ditemukan: {len(rows)}")

    results = []
    for row in rows:
        # Ekstrak Tahun
        try:
            year_text = row.find_element(By.CSS_SELECTOR, "td.gsc_a_y span.gsc_a_h").text.strip()
            year = int(year_text) if year_text.isdigit() else 0
        except:
            year = 0

        # Filter: Abaikan paper yang lebih tua dari min_year (kecuali jika tidak ada tahunnya)
        if year > 0 and year < min_year:
            continue

        # Ekstrak Link dan Paper ID
        try:
            link_el = row.find_element(By.CSS_SELECTOR, "td.gsc_a_t a.gsc_a_at")
            href = link_el.get_attribute("href") or ""
        except:
            continue

        if not href:
            continue

        m = re.search(r"citation_for_view=[^:]+:([^&]+)", href)
        if not m:
            continue
            
        paper_id  = m.group(1)
        paper_url = SCHOLAR_BASE + href if href.startswith("/") else href

        results.append({
            "paper_id":  paper_id,
            "year": year,
            "paper_url": paper_url,
        })

    log.info(f"  Berhasil diekstrak (>= {min_year}): {len(results)} paper")
    return results


def append_csv(rows: list[dict]):
    if not rows:
        return
    file_exists = os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def append_json(scholar_id: str, paper_ids: list[str]):
    existing: dict = {}
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, encoding="utf-8") as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = {}
    existing[scholar_id] = paper_ids
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


def log_no_paper(nama: str, scholar_id: str):
    with open(NO_PAPER_FILE, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} | {nama} | {scholar_id} | 0 paper\n")


def load_checkpoint() -> dict:
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"done": [], "last_updated": None}


def save_checkpoint(cp: dict):
    cp["last_updated"] = datetime.now().isoformat()
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(cp, f, ensure_ascii=False, indent=2)


def load_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sleep_random(mn=DELAY_MIN, mx=DELAY_MAX):
    t = random.uniform(mn, mx)
    log.info(f"  Delay {t:.1f}s...")
    time.sleep(t)


def run(all_dosen: list[dict], jurusan_keywords: list[str], limit: int, min_year: int):
    cp     = load_checkpoint()
    driver = create_driver()

    filtered = [
        d for d in all_dosen
        if jurusan_match(d.get("jurusan", ""), jurusan_keywords)
    ]
    log.info(
        f"Filter jurusan  : {jurusan_keywords}\n"
        f"  Sebelum filter: {len(all_dosen)} dosen\n"
        f"  Setelah filter: {len(filtered)} dosen"
    )

    target = filtered[:limit] if limit > 0 else filtered
    log.info(f"Total yang akan diproses: {len(target)} dosen (Filter Tahun >= {min_year})")

    total_papers = total_dosen = skipped = filtered_out = 0
    filtered_out = len(all_dosen) - len(filtered)

    try:
        for i, dosen in enumerate(target, 1):
            nama       = dosen["nama_dosen"].strip()
            jurusan    = dosen.get("jurusan", "")
            scholar_id = dosen["scholar_id"].strip()
            key        = scholar_id

            if key in cp["done"]:
                log.info(f"[{i}/{len(target)}] SKIP (checkpoint): {nama} ({scholar_id})")
                skipped += 1
                continue

            log.info(f"[{i}/{len(target)}] {nama} | ID: {scholar_id}")

            papers = get_paper_ids(driver, scholar_id, min_year)
            
            if papers:
                csv_rows = [
                    {
                        "nama_dosen": nama,
                        "jurusan":    jurusan,
                        "scholar_id": scholar_id,
                        "paper_id":   p["paper_id"],
                        "year":       p["year"],
                        "paper_url":  p["paper_url"],
                    }
                    for p in papers
                ]
                append_csv(csv_rows)
                append_json(scholar_id, [p["paper_id"] for p in papers])
                total_papers += len(papers)
                total_dosen  += 1
            else:
                log_no_paper(nama, scholar_id)

            cp["done"].append(key)
            save_checkpoint(cp)
            sleep_random()

    except KeyboardInterrupt:
        log.info("\nDihentikan. Jalankan lagi untuk melanjutkan dari checkpoint.")
    finally:
        driver.quit()

    log.info(f"\n=== Selesai ===")
    log.info(f"  Batas Tahun Terendah : {min_year}")
    log.info(f"  Filter jurusan       : {jurusan_keywords}")
    log.info(f"  Di-skip (filter)     : {filtered_out}")
    log.info(f"  Di-skip (chkpt)      : {skipped}")
    log.info(f"  Dosen diproses       : {total_dosen}")
    log.info(f"  Total paper_id       : {total_papers}")
    log.info(f"  CSV                  : {OUTPUT_CSV}")


def main():
    parser = argparse.ArgumentParser(
        description="Kumpulkan paper_id per Scholar ID (dengan filter jurusan dan tahun)"
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Jumlah dosen yang diproses (0 = semua). Contoh: --limit 10"
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Hapus checkpoint dan mulai dari awal"
    )
    parser.add_argument(
        "--min-year", type=int, default=2021,
        help="Batas tahun terendah untuk paper yang diambil (Default: 2021)"
    )
    parser.add_argument(
        "--jurusan",
        type=str,
        default="|".join(DEFAULT_JURUSAN_KEYWORDS),
        help=(
            'Filter jurusan, pisahkan dengan | (pipe). '
            'Default: "Artificial Intelligence|Business Information System|'
            'Data Science and Analytics|Informatics"'
        ),
    )
    args = parser.parse_args()

    jurusan_keywords = [k.strip() for k in args.jurusan.split("|") if k.strip()]
    
    if args.reset and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        log.info("Checkpoint dihapus.")

    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: {INPUT_CSV} tidak ditemukan.")
        return

    all_dosen = load_csv(INPUT_CSV)
    valid = [d for d in all_dosen if d.get("scholar_id", "").strip() not in ("", "NOT_FOUND")]

    run(valid, jurusan_keywords=jurusan_keywords, limit=args.limit, min_year=args.min_year)


if __name__ == "__main__":
    main()