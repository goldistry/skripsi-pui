"""
Scholar Paper Detail Scraper — Paralel Selenium + Scrape.do
============================================================
Membaca paper_ids.json, lalu scrape detail tiap paper secara paralel:
  - Worker A (Selenium)   : mulai dari paper pertama → maju ke depan
  - Worker B (Scrape.do)  : mulai dari paper terakhir → maju ke belakang

Keduanya berbagi checkpoint yang sama (file-level locking via portalocker).
Kalau satu worker kena block, worker lain tetap jalan.

PERUBAHAN vs versi sebelumnya:
  - Kolom CSV sekarang DINAMIS: semua label dari div.gsc_oci_field langsung
    jadi kolom, tanpa hardcode _LABEL_MAP.
  - Kolom wajib (prefix) tetap ada di depan:
      scholar_id, paper_id, judul, penulis, total_kutipan,
      abstract, doi, link_external, paper_url, scraped_by, scraped_at
  - Kolom dinamis ditambahkan di belakang sesuai label yang muncul di halaman.
  - CSV direbuild headernya kalau ada kolom baru yang belum tercatat.

INPUT : output/paper_ids.json
        Format: { "scholar_id": ["paper_id", ...], ... }

OUTPUT: output/paper_details.csv
        output/paper_details.json
        output/checkpoint_details.json
        output/failed_details.txt
        output/details_selenium.log
        output/details_scrapedo.log

INSTALL:
    pip install undetected-chromedriver selenium requests beautifulsoup4 portalocker

CARA PAKAI:
    # Jalankan kedua worker sekaligus (Selenium + Scrape.do):
    python scrape_paper_details.py --token YOUR_TOKEN

    # Hanya Selenium (tanpa Scrape.do):
    python scrape_paper_details.py --selenium-only

    # Hanya Scrape.do (tanpa Selenium):
    python scrape_paper_details.py --scrapedo-only --token YOUR_TOKEN

    # Test N paper pertama:
    python scrape_paper_details.py --token YOUR_TOKEN --limit 20

    # Reset checkpoint:
    python scrape_paper_details.py --token YOUR_TOKEN --reset
"""

import argparse
import csv
import json
import logging
import os
import random
import re
import threading
import time
import urllib.parse
from datetime import datetime
from pathlib import Path

import portalocker
import requests
from bs4 import BeautifulSoup
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.common.exceptions import WebDriverException

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────────────────────────────────────
INPUT_JSON      = "output/trial_1/paper_ids.json"
OUTPUT_DIR      = "output/trial_1/details"
OUTPUT_CSV      = f"{OUTPUT_DIR}/paper_details.csv"
OUTPUT_JSON     = f"{OUTPUT_DIR}/paper_details.json"
CHECKPOINT_FILE = f"{OUTPUT_DIR}/checkpoint_details.json"
FAILED_FILE     = f"{OUTPUT_DIR}/failed_details.txt"
COLUMNS_FILE    = f"{OUTPUT_DIR}/known_columns.json"   # ← menyimpan kolom yang sudah dikenal

SCHOLAR_BASE    = "https://scholar.google.com"
SCRAPEDO_API    = "http://api.scrape.do"

# Delay Selenium (lebih panjang, mirip manusia)
SEL_DELAY_MIN   = 8
SEL_DELAY_MAX   = 15

# Delay Scrape.do (lebih pendek, tapi tetap sopan)
API_DELAY_MIN   = 2
API_DELAY_MAX   = 5

# Kolom wajib yang selalu ada di depan CSV
FIXED_COLUMNS = [
    "scholar_id", "paper_id",
    "judul", "penulis",
    "total_kutipan",
    "abstract", "doi", "link_external",
    "paper_url", "scraped_by", "scraped_at",
]
# ─────────────────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(exist_ok=True)

# File lock untuk akses concurrent ke output dan checkpoint
_output_lock = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING — dua logger terpisah per worker
# ─────────────────────────────────────────────────────────────────────────────

def make_logger(name: str, logfile: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(logfile, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger

log_sel = make_logger("SEL", f"{OUTPUT_DIR}/details_selenium.log")
log_api = make_logger("API", f"{OUTPUT_DIR}/details_scrapedo.log")


# =============================================================================
# MANAJEMEN KOLOM DINAMIS (thread-safe)
# =============================================================================

def _load_known_columns() -> list[str]:
    """Baca kolom yang sudah dikenal dari file JSON."""
    if not os.path.exists(COLUMNS_FILE):
        return list(FIXED_COLUMNS)
    with open(COLUMNS_FILE, encoding="utf-8") as f:
        portalocker.lock(f, portalocker.LOCK_SH)
        cols = json.load(f)
        portalocker.unlock(f)
    return cols


def _save_known_columns(cols: list[str]):
    with open(COLUMNS_FILE, "w", encoding="utf-8") as f:
        portalocker.lock(f, portalocker.LOCK_EX)
        json.dump(cols, f, ensure_ascii=False, indent=2)
        portalocker.unlock(f)


def _label_to_col(label: str) -> str:
    """
    Ubah label HTML mentah jadi nama kolom yang bersih:
      'Publication date' → 'publication_date'
      'Journal/Conference' → 'journal_conference'
    """
    col = label.lower().strip()
    col = re.sub(r"[^a-z0-9]+", "_", col)   # karakter non-alfanum → underscore
    col = col.strip("_")
    return col


def register_new_columns(new_cols: list[str]) -> list[str]:
    """
    Tambahkan kolom baru ke daftar known_columns jika belum ada.
    Return daftar known_columns terbaru.
    """
    known = _load_known_columns()
    changed = False
    for c in new_cols:
        if c not in known:
            known.append(c)
            changed = True
    if changed:
        _save_known_columns(known)
    return known


# =============================================================================
# CHECKPOINT (thread-safe via portalocker)
# =============================================================================

def load_checkpoint() -> dict:
    if not os.path.exists(CHECKPOINT_FILE):
        return {"done": [], "failed": [], "last_updated": None}
    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        portalocker.lock(f, portalocker.LOCK_SH)
        data = json.load(f)
        portalocker.unlock(f)
    return data


def save_checkpoint(cp: dict):
    cp["last_updated"] = datetime.now().isoformat()
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        portalocker.lock(f, portalocker.LOCK_EX)
        json.dump(cp, f, ensure_ascii=False, indent=2)
        portalocker.unlock(f)


def is_done(paper_key: str) -> bool:
    cp = load_checkpoint()
    return paper_key in cp["done"] or paper_key in cp["failed"]


def mark_done(paper_key: str, failed: bool = False):
    with _output_lock:
        cp = load_checkpoint()
        if failed:
            if paper_key not in cp["failed"]:
                cp["failed"].append(paper_key)
        else:
            if paper_key not in cp["done"]:
                cp["done"].append(paper_key)
        save_checkpoint(cp)


# =============================================================================
# OUTPUT (thread-safe, CSV dengan kolom dinamis)
# =============================================================================

def _rebuild_csv_with_new_columns(new_columns: list[str]):
    """
    Kalau CSV sudah ada tapi ada kolom baru, baca semua data lama
    lalu tulis ulang dengan header yang sudah ditambah kolom baru.
    Kolom lama yang tidak ada di baris lama diisi string kosong.
    """
    if not os.path.exists(OUTPUT_CSV):
        return

    with open(OUTPUT_CSV, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=new_columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            # Kolom baru yang belum ada di baris lama → isi ""
            for col in new_columns:
                row.setdefault(col, "")
            writer.writerow(row)


def append_result(row: dict):
    """
    Simpan satu baris hasil ke CSV dan JSON.
    Kalau ada kolom baru di row ini, CSV di-rebuild dulu sebelum append.
    """
    with _output_lock:
        # Pastikan semua kolom fixed ada
        for col in FIXED_COLUMNS:
            row.setdefault(col, "")

        # Daftarkan kolom dari row ini (urutan: fixed dulu, lalu dinamis)
        row_cols = list(row.keys())
        dynamic = [c for c in row_cols if c not in FIXED_COLUMNS]
        all_cols = FIXED_COLUMNS + dynamic

        known = register_new_columns(all_cols)   # ← update known_columns.json

        # Cek apakah CSV sudah punya semua kolom ini
        existing_header: list[str] = []
        if os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0:
            with open(OUTPUT_CSV, encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                existing_header = next(reader, [])

        if existing_header and set(known) != set(existing_header):
            # Ada kolom baru → rebuild CSV dengan header baru
            _rebuild_csv_with_new_columns(known)

        # Append baris baru
        file_exists = os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0
        with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=known, extrasaction="ignore")
            if not file_exists:
                writer.writeheader()
            # Pastikan semua kolom known ada di row (isi "" kalau tidak ada)
            for col in known:
                row.setdefault(col, "")
            writer.writerow(row)

        # JSON
        existing = []
        if os.path.exists(OUTPUT_JSON):
            with open(OUTPUT_JSON, encoding="utf-8") as f:
                try:
                    existing = json.load(f)
                except json.JSONDecodeError:
                    existing = []
        existing.append(row)
        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)


def log_failed(paper_key: str, reason: str, worker: str):
    with _output_lock:
        with open(FAILED_FILE, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat()} | {worker} | {paper_key} | {reason}\n")


# =============================================================================
# PARSING DETAIL PAGE — KOLOM DINAMIS
# =============================================================================

_DOI_RE = re.compile(
    r"(?:doi\.org/|DOI:?\s*)(10\.\d{4,9}/[^\s\"'<>]+)",
    re.IGNORECASE,
)


def parse_detail_page(soup: BeautifulSoup, scholar_id: str, paper_id: str,
                      paper_url: str, worker: str) -> dict:
    """
    Parse halaman detail paper.

    Strategi:
      1. Field wajib (judul, abstract, total_kutipan, doi, link_external)
         di-extract secara eksplisit.
      2. Semua baris di div#gsc_oci_table → div.gs_scl diloop:
         - label (div.gsc_oci_field) diubah ke snake_case → nama kolom
         - value (div.gsc_oci_value) diambil teksnya
         Hasilnya disimpan apa adanya ke dict.
      3. Dari kolom dinamis, kita coba deteksi otomatis:
         - penulis    → kolom 'authors' / 'pengarang' / 'penulis'
         - tahun      → kolom 'publication_date' / 'tanggal_terbit' / 'year'
    """
    result: dict[str, str] = {
        "scholar_id":    scholar_id,
        "paper_id":      paper_id,
        "judul":         "",
        "penulis":       "",
        "total_kutipan": "0",
        "abstract":      "",
        "doi":           "",
        "link_external": "",
        "paper_url":     paper_url,
        "scraped_by":    worker,
        "scraped_at":    datetime.now().isoformat(),
    }

    # ── Judul ────────────────────────────────────────────────────────────────
    title_el = soup.find(id="gsc_oci_title")
    if title_el:
        result["judul"] = title_el.get_text(strip=True)

    # ── Abstract ─────────────────────────────────────────────────────────────
    desc_el = soup.find(id="gsc_oci_descr")
    if desc_el:
        result["abstract"] = desc_el.get_text(" ", strip=True)[:3000]

    # ── Total kutipan ─────────────────────────────────────────────────────────
    cite_el = (
        soup.find("a", class_="gsc_oci_g_al") or
        soup.select_one("#gsc_oci_graph_stats a")
    )
    if cite_el:
        result["total_kutipan"] = cite_el.get_text(strip=True) or "0"

    # ── Tabel dinamis: div#gsc_oci_table → div.gs_scl ────────────────────────
    for row_el in soup.select("#gsc_oci_table .gs_scl"):
        label_el = row_el.find(class_="gsc_oci_field")
        value_el = row_el.find(class_="gsc_oci_value")
        if not label_el or not value_el:
            continue

        label_raw = label_el.get_text(strip=True)          # cth: "Publication date"
        col_name  = _label_to_col(label_raw)                # cth: "publication_date"
        col_value = value_el.get_text(" ", strip=True)

        # Simpan sebagai kolom dinamis
        result[col_name] = col_value

        # ── Deteksi otomatis penulis ──────────────────────────────────────────
        if col_name in ("authors", "pengarang", "penulis") and not result["penulis"]:
            result["penulis"] = col_value

        # ── Deteksi otomatis DOI ──────────────────────────────────────────────
        if not result["doi"]:
            m = _DOI_RE.search(col_value)
            if m:
                result["doi"] = "https://doi.org/" + m.group(1).rstrip(".")

        # ── Deteksi otomatis link eksternal ───────────────────────────────────
        if not result["link_external"]:
            for a in value_el.find_all("a", href=True):
                href = a["href"]
                if href.startswith("http") and "scholar.google" not in href:
                    result["link_external"] = href
                    break

    # ── Fallback link eksternal ───────────────────────────────────────────────
    if not result["link_external"]:
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if (href.startswith("http")
                    and "scholar.google" not in href
                    and "google.com" not in href):
                result["link_external"] = href
                break

    return result


def _is_login_page(soup: BeautifulSoup) -> bool:
    text = soup.get_text(" ", strip=True).lower()
    return sum(1 for s in [
        "sign in to continue", "forgot email", "create account", "email or phone"
    ] if s in text) >= 2


def _is_captcha_page(soup: BeautifulSoup) -> bool:
    text = soup.get_text(" ", strip=True).lower()
    return any(s in text for s in ["unusual traffic", "captcha", "i'm not a robot"])


# =============================================================================
# WORKER A — SELENIUM
# =============================================================================

def selenium_worker(papers: list[tuple[str, str, str]], limit: int = 0):
    log_sel.info(f"Worker Selenium START — {len(papers)} paper")

    options = uc.ChromeOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1280,900")
    options.add_argument("--lang=en-US")
    options.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
    driver = uc.Chrome(options=options, use_subprocess=True, version_main=147)
    driver.set_page_load_timeout(30)

    done = 0
    try:
        for i, (scholar_id, paper_id, paper_url) in enumerate(papers):
            if limit > 0 and done >= limit:
                break

            key = f"{scholar_id}:{paper_id}"
            if is_done(key):
                log_sel.info(f"[{i+1}] SKIP {key}")
                continue

            log_sel.info(f"[{i+1}/{len(papers)}] {key}")
            log_sel.info(f"  GET {paper_url}")

            try:
                driver.get(paper_url)
            except WebDriverException as e:
                log_sel.warning(f"  Load gagal: {e}")
                mark_done(key, failed=True)
                log_failed(key, str(e), "selenium")
                continue

            time.sleep(random.uniform(2, 4))

            cur = driver.current_url.lower()
            if "sorry" in cur or "captcha" in cur:
                log_sel.warning("  CAPTCHA! Berhenti Selenium.")
                break

            html = driver.page_source
            soup = BeautifulSoup(html, "html.parser")

            if _is_login_page(soup) or _is_captcha_page(soup):
                log_sel.warning("  Login/CAPTCHA page. Berhenti Selenium.")
                break

            row = parse_detail_page(soup, scholar_id, paper_id, paper_url, "selenium")

            if row["judul"]:
                append_result(row)
                mark_done(key)
                done += 1
                log_sel.info(f"  ✓ {row['judul'][:60]}")
            else:
                log_sel.warning("  Judul kosong — skip")
                mark_done(key, failed=True)
                log_failed(key, "judul kosong", "selenium")

            t = random.uniform(SEL_DELAY_MIN, SEL_DELAY_MAX)
            log_sel.info(f"  Delay {t:.1f}s...")
            time.sleep(t)

    except KeyboardInterrupt:
        log_sel.info("Selenium dihentikan.")
    finally:
        driver.quit()
        log_sel.info(f"Selenium selesai. {done} paper diproses.")


# =============================================================================
# WORKER B — SCRAPE.DO
# =============================================================================

def scrapedo_worker(papers: list[tuple[str, str, str]], token: str, limit: int = 0):
    log_api.info(f"Worker Scrape.do START — {len(papers)} paper (dari belakang)")

    def fetch(url: str, retries: int = 3) -> BeautifulSoup | str | None:
        api_url = (
            f"{SCRAPEDO_API}/"
            f"?token={token}"
            f"&url={urllib.parse.quote(url)}"
            f"&super=true"
        )
        for attempt in range(1, retries + 1):
            try:
                resp = requests.get(api_url, timeout=60)
            except Exception as e:
                log_api.warning(f"  Request error (attempt {attempt}): {e}")
                if attempt < retries:
                    time.sleep(random.uniform(5, 10))
                continue

            if resp.status_code == 401:
                return "TOKEN_HABIS"
            if resp.status_code in (429, 503):
                log_api.warning(f"  HTTP {resp.status_code} — tunggu...")
                time.sleep(random.uniform(10, 20))
                continue
            if resp.status_code != 200:
                log_api.warning(f"  HTTP {resp.status_code}")
                return None

            body = resp.text.strip()
            if len(body) < 300:
                try:
                    err = json.loads(body)
                    log_api.warning(f"  Scrape.do error: {err.get('Message', '')[:100]}")
                    if attempt < retries:
                        time.sleep(random.uniform(5, 10))
                    continue
                except json.JSONDecodeError:
                    pass

            soup = BeautifulSoup(body, "html.parser")
            if _is_login_page(soup):
                log_api.warning(f"  Login page (attempt {attempt})")
                if attempt < retries:
                    time.sleep(random.uniform(15, 25))
                continue
            if _is_captcha_page(soup):
                log_api.warning(f"  CAPTCHA (attempt {attempt})")
                if attempt < retries:
                    time.sleep(random.uniform(20, 35))
                continue
            return soup
        return None

    done = 0
    reversed_papers = list(reversed(papers))

    try:
        for i, (scholar_id, paper_id, paper_url) in enumerate(reversed_papers):
            if limit > 0 and done >= limit:
                break

            key = f"{scholar_id}:{paper_id}"
            if is_done(key):
                log_api.info(f"[{i+1}] SKIP {key}")
                continue

            log_api.info(f"[{i+1}/{len(reversed_papers)}] {key}")

            soup = fetch(paper_url)
            if soup == "TOKEN_HABIS":
                msg = "⚠ Token Scrape.do habis! Worker Scrape.do berhenti. Selenium tetap jalan."
                log_api.warning(msg)
                print(f"\n{msg}\n")
                break
            if not soup:
                log_api.warning(f"  Fetch gagal")
                mark_done(key, failed=True)
                log_failed(key, "fetch gagal", "scrapedo")
                continue

            row = parse_detail_page(soup, scholar_id, paper_id, paper_url, "scrapedo")

            if row["judul"]:
                append_result(row)
                mark_done(key)
                done += 1
                log_api.info(f"  ✓ {row['judul'][:60]}")
            else:
                log_api.warning("  Judul kosong — skip")
                mark_done(key, failed=True)
                log_failed(key, "judul kosong", "scrapedo")

            t = random.uniform(API_DELAY_MIN, API_DELAY_MAX)
            log_api.info(f"  Delay {t:.1f}s...")
            time.sleep(t)

    except KeyboardInterrupt:
        log_api.info("Scrape.do dihentikan.")

    log_api.info(f"Scrape.do selesai. {done} paper diproses.")


# =============================================================================
# SUSUN DAFTAR PAPER DARI paper_ids.json
# =============================================================================

def build_paper_list(input_json: str) -> list[tuple[str, str, str]]:
    with open(input_json, encoding="utf-8") as f:
        data = json.load(f)

    papers = []
    for scholar_id, paper_ids in data.items():
        for paper_id in paper_ids:
            paper_url = (
                f"{SCHOLAR_BASE}/citations"
                f"?view_op=view_citation&hl=en"
                f"&user={scholar_id}"
                f"&citation_for_view={scholar_id}:{paper_id}"
            )
            papers.append((scholar_id, paper_id, paper_url))

    return papers


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Scrape detail paper paralel: Selenium (depan) + Scrape.do (belakang)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  python scrape_paper_details.py --token YOUR_TOKEN
  python scrape_paper_details.py --token YOUR_TOKEN --limit 20
  python scrape_paper_details.py --selenium-only
  python scrape_paper_details.py --scrapedo-only --token YOUR_TOKEN
  python scrape_paper_details.py --token YOUR_TOKEN --reset
        """
    )
    parser.add_argument("--token",         type=str, default=None)
    parser.add_argument("--limit",         type=int, default=0,
                        help="Batas paper per worker (0 = semua)")
    parser.add_argument("--reset",         action="store_true")
    parser.add_argument("--selenium-only", action="store_true")
    parser.add_argument("--scrapedo-only", action="store_true")
    args = parser.parse_args()

    # Resolusi token
    token = args.token or os.environ.get("SCRAPEDO_TOKEN", "")
    if not token:
        for env_file in [Path(".env"), Path(__file__).parent / ".env"]:
            try:
                if env_file.exists():
                    for line in env_file.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line.startswith("SCRAPEDO_TOKEN="):
                            token = line.split("=", 1)[1].strip().strip('"').strip("'")
                            break
                if token:
                    break
            except Exception:
                continue

    use_selenium  = not args.scrapedo_only
    use_scrapedo  = not args.selenium_only

    if use_scrapedo and not token:
        print("ERROR: Token Scrape.do diperlukan untuk worker Scrape.do.")
        print("  --token YOUR_TOKEN  atau  .env → SCRAPEDO_TOKEN=...")
        print("  Kalau hanya mau pakai Selenium: --selenium-only")
        return

    if args.reset:
        for f in [CHECKPOINT_FILE, COLUMNS_FILE]:
            if os.path.exists(f):
                os.remove(f)
        print("Checkpoint dan known_columns dihapus.")

    if not os.path.exists(INPUT_JSON):
        print(f"ERROR: {INPUT_JSON} tidak ditemukan.")
        print("Jalankan find_paper_ids.py terlebih dahulu.")
        return

    papers = build_paper_list(INPUT_JSON)
    print(f"Total paper: {len(papers)}")

    cp   = load_checkpoint()
    done = len(cp["done"])
    fail = len(cp["failed"])
    print(f"Checkpoint: {done} selesai, {fail} gagal, {len(papers) - done - fail} sisa")

    threads = []

    if use_selenium:
        t = threading.Thread(
            target=selenium_worker,
            args=(papers, args.limit),
            daemon=True,
            name="Selenium",
        )
        threads.append(t)

    if use_scrapedo:
        t = threading.Thread(
            target=scrapedo_worker,
            args=(papers, token, args.limit),
            daemon=True,
            name="Scrapedo",
        )
        threads.append(t)

    print(f"Worker aktif: {[t.name for t in threads]}")
    print("Ctrl+C untuk stop (progress tersimpan di checkpoint)\n")

    for t in threads:
        t.start()

    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        print("\nDihentikan. Progress tersimpan di checkpoint.")

    cp   = load_checkpoint()
    print(f"\n=== Selesai ===")
    print(f"  Total selesai : {len(cp['done'])}")
    print(f"  Total gagal   : {len(cp['failed'])}")
    print(f"  Output CSV    : {OUTPUT_CSV}")
    print(f"  Output JSON   : {OUTPUT_JSON}")


if __name__ == "__main__":
    main()