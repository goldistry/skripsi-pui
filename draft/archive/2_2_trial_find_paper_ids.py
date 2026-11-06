"""
Scholar Paper ID Finder - Dosen Universitas Kristen Petra
==========================================================
Membaca scholar_ids.csv, lalu untuk setiap scholar_id mengumpulkan
semua paper_id dari halaman profil Scholar via Selenium (undetected_chromedriver).

Contoh link paper di halaman profil:
  /citations?view_op=view_citation&hl=en&user=_OJyrKoAAAAJ&citation_for_view=_OJyrKoAAAAJ:u-x6o8ySG0sC
                                                                                            ↑
                                                               paper_id = u-x6o8ySG0sC

Teknik: klik tombol "Show more" sampai habis, lalu kumpulkan semua href.

INPUT : output/scholar_ids.csv
OUTPUT: output/trial_1/paper_ids.csv
        output/trial_1/paper_ids.json
        output/trial_1/checkpoint_paper_ids.json
        output/trial_1/no_paper_ids.txt

FILTER JURUSAN (default):
    Hanya proses dosen yang jurusannya mengandung setidaknya satu dari:
      - Artificial Intelligence
      - Business Information System
      - Data Science and Analytics
      - Informatics
    Bisa diubah via --jurusan "Keyword1|Keyword2|..."

CARA PAKAI:
    python find_paper_ids_trial1.py
    python find_paper_ids_trial1.py --limit 10           # test N dosen pertama
    python find_paper_ids_trial1.py --reset              # mulai dari awal
    python find_paper_ids_trial1.py --jurusan "Informatics|Architecture"  # custom filter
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
OUTPUT_DIR      = "output/trial_1"                          # ← output folder
OUTPUT_CSV      = f"{OUTPUT_DIR}/paper_ids.csv"
OUTPUT_JSON     = f"{OUTPUT_DIR}/paper_ids.json"
CHECKPOINT_FILE = f"{OUTPUT_DIR}/checkpoint_paper_ids.json"
NO_PAPER_FILE   = f"{OUTPUT_DIR}/no_paper_ids.txt"

SCHOLAR_BASE    = "https://scholar.google.com"

DELAY_MIN       = 8
DELAY_MAX       = 15
DELAY_PAGE_MIN  = 2   # antar klik "show more"
DELAY_PAGE_MAX  = 4

# Filter jurusan default — at least salah satu keyword harus ada di kolom jurusan
DEFAULT_JURUSAN_KEYWORDS = [
    "Artificial Intelligence",
    "Business Information System",
    "Data Science and Analytics",
    "Informatics",
]

CSV_COLUMNS = ["nama_dosen", "jurusan", "scholar_id", "paper_id", "paper_url"]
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


# =============================================================================
# FILTER JURUSAN
# =============================================================================

def jurusan_match(jurusan: str, keywords: list[str]) -> bool:
    """
    Return True jika kolom jurusan mengandung setidaknya satu keyword
    (case-insensitive).
    """
    jurusan_lower = jurusan.lower()
    return any(kw.lower() in jurusan_lower for kw in keywords)


# =============================================================================
# DRIVER
# =============================================================================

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


# =============================================================================
# AMBIL PAPER IDs
# =============================================================================

def get_paper_ids(driver: uc.Chrome, scholar_id: str) -> list[dict]:
    """
    Buka halaman profil Scholar, klik 'Show more' sampai habis,
    lalu kumpulkan semua paper_id dari link td.gsc_a_t a.gsc_a_at.

    paper_id diekstrak dari:
      citation_for_view=<scholar_id>:<paper_id>
    """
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

    # Klik "Show more" sampai tidak ada lagi
    clicks = 0
    while True:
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

    # Kumpulkan semua link paper
    paper_links = driver.find_elements(By.CSS_SELECTOR, "td.gsc_a_t a.gsc_a_at")
    log.info(f"  Link paper ditemukan: {len(paper_links)}")

    results = []
    for link in paper_links:
        href = link.get_attribute("href") or ""
        if not href:
            continue

        # Ekstrak paper_id dari citation_for_view=<scholar_id>:<paper_id>
        m = re.search(r"citation_for_view=[^:]+:([^&]+)", href)
        if not m:
            continue
        paper_id  = m.group(1)
        paper_url = SCHOLAR_BASE + href if href.startswith("/") else href

        results.append({
            "paper_id":  paper_id,
            "paper_url": paper_url,
        })

    return results


# =============================================================================
# OUTPUT
# =============================================================================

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
    """Update { scholar_id: [paper_id, ...] } per dosen."""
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


# =============================================================================
# CHECKPOINT
# =============================================================================

def load_checkpoint() -> dict:
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"done": [], "last_updated": None}


def save_checkpoint(cp: dict):
    cp["last_updated"] = datetime.now().isoformat()
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(cp, f, ensure_ascii=False, indent=2)


# =============================================================================
# UTILITAS
# =============================================================================

def load_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sleep_random(mn=DELAY_MIN, mx=DELAY_MAX):
    t = random.uniform(mn, mx)
    log.info(f"  Delay {t:.1f}s...")
    time.sleep(t)


# =============================================================================
# MAIN
# =============================================================================

def run(all_dosen: list[dict], jurusan_keywords: list[str], limit: int = 0):
    cp     = load_checkpoint()
    driver = create_driver()

    # ── Filter berdasarkan jurusan ──────────────────────────────────────────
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
    log.info(f"Total yang akan diproses: {len(target)}")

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

            log.info(f"[{i}/{len(target)}] {nama} | Jurusan: {jurusan} | ID: {scholar_id}")

            papers = get_paper_ids(driver, scholar_id)
            log.info(f"  → {len(papers)} paper_id ditemukan")

            if papers:
                csv_rows = [
                    {
                        "nama_dosen": nama,
                        "jurusan":    jurusan,
                        "scholar_id": scholar_id,
                        "paper_id":   p["paper_id"],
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
    log.info(f"  Filter jurusan  : {jurusan_keywords}")
    log.info(f"  Di-skip (filter): {filtered_out}")
    log.info(f"  Di-skip (chkpt) : {skipped}")
    log.info(f"  Dosen diproses  : {total_dosen}")
    log.info(f"  Total paper_id  : {total_papers}")
    log.info(f"  CSV             : {OUTPUT_CSV}")
    log.info(f"  JSON            : {OUTPUT_JSON}")


def main():
    parser = argparse.ArgumentParser(
        description="Kumpulkan paper_id per Scholar ID (dengan filter jurusan)"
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

    # Parse keywords dari argumen
    jurusan_keywords = [k.strip() for k in args.jurusan.split("|") if k.strip()]
    log.info(f"Keywords jurusan yang digunakan: {jurusan_keywords}")

    if args.reset and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        log.info("Checkpoint dihapus.")

    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: {INPUT_CSV} tidak ditemukan.")
        print("Jalankan find_scholar_ids.py terlebih dahulu.")
        return

    all_dosen = load_csv(INPUT_CSV)

    # Filter hanya yang punya Scholar ID valid
    valid = [
        d for d in all_dosen
        if d.get("scholar_id", "").strip() not in ("", "NOT_FOUND")
    ]
    log.info(f"Dosen dengan Scholar ID valid: {len(valid)} dari {len(all_dosen)}")

    run(valid, jurusan_keywords=jurusan_keywords, limit=args.limit)


if __name__ == "__main__":
    main()