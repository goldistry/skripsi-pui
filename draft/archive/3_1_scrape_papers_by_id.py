"""
Google Scholar Paper Scraper — berdasarkan scrape.do/blog/google-scholar-scraping
==================================================================================
Input  : output/scholar_ids.csv
         kolom wajib: nama_dosen, jurusan, posisi, scholar_id

Output : output/papers_simple.csv
         output/papers_simple.json
         output/checkpoint_simple.json
         output/no_papers_simple.txt
         output/scraper_simple.log

Filter : Hanya paper tahun 2021–2026

CARA PAKAI:
  pip install requests beautifulsoup4

  python scrape_papers_simple.py --token YOUR_TOKEN --limit 5   # test dulu
  python scrape_papers_simple.py --token YOUR_TOKEN             # semua dosen
  python scrape_papers_simple.py --token YOUR_TOKEN --reset     # mulai ulang
"""

import argparse
import csv
import json
import logging
import os
import random
import time
import urllib.parse
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────────────────────────────────────
INPUT_CSV       = "output/scholar_ids.csv"
OUTPUT_DIR      = "output/scholar"
OUTPUT_CSV      = f"{OUTPUT_DIR}/papers_simple.csv"
OUTPUT_JSON     = f"{OUTPUT_DIR}/papers_simple.json"
CHECKPOINT_FILE = f"{OUTPUT_DIR}/checkpoint_simple.json"
NO_PAPERS_FILE  = f"{OUTPUT_DIR}/no_papers_simple.txt"

SCHOLAR_BASE = "https://scholar.google.com"
SCRAPEDO_API = "http://api.scrape.do"

YEAR_MIN = 2021
YEAR_MAX = 2026

OUTPUT_COLUMNS = ["nama_dosen", "jurusan", "posisi", "scholar_id", "judul", "tahun", "scraped_at"]
# ─────────────────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{OUTPUT_DIR}/scraper_simple.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

_token: str = ""


# =============================================================================
# HTTP — persis pola dari blog scrape.do
# super=true wajib untuk Scholar (tidak pakai render=true karena Scholar SSR)
# =============================================================================

def fetch(url: str, max_retries: int = 3):
    """
    Fetch URL Scholar lewat Scrape.do.
    Persis pola dari blog:
      http://api.scrape.do/?token={TOKEN}&url={URL_ENCODED}&super=true
    """
    api_url = (
        f"{SCRAPEDO_API}/"
        f"?token={_token}"
        f"&url={urllib.parse.quote(url)}"
        f"&super=true"
    )

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(api_url, timeout=60)
        except Exception as e:
            log.warning(f"  [attempt {attempt}] Request error: {e}")
            if attempt < max_retries:
                time.sleep(random.uniform(5, 10))
            continue

        if resp.status_code == 401:
            raise RuntimeError("Token ditolak (HTTP 401). Cek di dashboard.scrape.do")

        if resp.status_code in (429, 503):
            log.warning(f"  [attempt {attempt}] HTTP {resp.status_code} — tunggu...")
            time.sleep(random.uniform(10, 20))
            continue

        if resp.status_code != 200:
            log.warning(f"  [attempt {attempt}] HTTP {resp.status_code}")
            return None

        # Scrape.do kadang return body pendek berisi JSON error meski status 200
        body = resp.text.strip()
        if len(body) < 200:
            try:
                err = json.loads(body)
                log.warning(f"  [attempt {attempt}] Scrape.do error: {err.get('Message', body)[:100]}")
                if attempt < max_retries:
                    time.sleep(random.uniform(5, 10))
                continue
            except json.JSONDecodeError:
                pass

        soup = BeautifulSoup(body, "html.parser")

        # Deteksi halaman login Google
        text_lower = soup.get_text(" ", strip=True).lower()
        if "sign in to continue to google scholar" in text_lower:
            log.warning(f"  [attempt {attempt}] Halaman login — token mungkin perlu upgrade plan")
            if attempt < max_retries:
                time.sleep(random.uniform(15, 25))
            continue

        # Deteksi CAPTCHA
        if any(s in text_lower for s in ["unusual traffic", "captcha", "verify you're not a robot"]):
            log.warning(f"  [attempt {attempt}] CAPTCHA — tunggu lebih lama")
            if attempt < max_retries:
                time.sleep(random.uniform(20, 35))
            continue

        return soup

    return None


# =============================================================================
# AMBIL PUBLIKASI — selector persis dari blog scrape.do
# =============================================================================

def get_papers_filtered(scholar_id: str) -> list[dict]:
    """
    Ambil publikasi dari author profile Scholar.

    Selector dari blog resmi scrape.do:
      URL  : /citations?user={id}&cstart={N}&pagesize=100
      Row  : tr.gsc_a_tr
      Judul: a.gsc_a_at
      Tahun: span.gsc_a_h

    Scholar sort by pubdate DESC → begitu ketemu paper < 2021, stop pagination.
    """
    results  = []
    start    = 0
    pagesize = 100  # max yang didukung Scholar

    while True:
        url = (
            f"{SCHOLAR_BASE}/citations"
            f"?hl=en&user={scholar_id}"
            f"&view_op=list_works&sortby=pubdate"
            f"&cstart={start}&pagesize={pagesize}"
        )
        log.info(f"    Fetch cstart={start} ...")
        soup = fetch(url)

        if not soup:
            log.warning(f"    Fetch gagal di cstart={start}")
            break

        # Selector dari blog scrape.do: tr.gsc_a_tr
        rows = soup.find_all("tr", class_="gsc_a_tr")
        if not rows:
            log.info(f"    Tidak ada baris — selesai")
            break

        stop_early = False
        for row in rows:
            # Judul — a.gsc_a_at
            title_el = row.find("a", class_="gsc_a_at")
            if not title_el:
                continue
            judul = title_el.get_text(strip=True)

            # Tahun — span.gsc_a_h
            year_el  = row.find("span", class_="gsc_a_h")
            raw_year = year_el.get_text(strip=True) if year_el else ""

            try:
                tahun = int(raw_year)
            except (ValueError, TypeError):
                tahun = None

            # Sudah lewat batas bawah → stop setelah halaman ini selesai
            if tahun is not None and tahun < YEAR_MIN:
                stop_early = True
                continue

            # Masuk range 2021–2026
            if tahun is not None and YEAR_MIN <= tahun <= YEAR_MAX:
                results.append({
                    "judul": judul,
                    "tahun": str(tahun),
                })

        log.info(f"    {len(rows)} baris diproses | lolos filter: {len(results)}")

        if stop_early:
            log.info(f"    Ketemu paper < {YEAR_MIN}, stop pagination")
            break
        if len(rows) < pagesize:
            break

        start += pagesize
        time.sleep(random.uniform(1, 3))

    return results


# =============================================================================
# PROSES SATU DOSEN
# =============================================================================

def process_dosen(dosen: dict) -> list[dict]:
    nama       = dosen["nama_dosen"].strip()
    scholar_id = dosen["scholar_id"].strip()
    jurusan    = dosen.get("jurusan", "")
    posisi     = dosen.get("posisi", "")

    log.info(f">> {nama} (ID: {scholar_id})")

    pubs = get_papers_filtered(scholar_id)
    log.info(f"   Paper {YEAR_MIN}-{YEAR_MAX}: {len(pubs)}")

    scraped_at = datetime.now().isoformat()
    return [
        {
            "nama_dosen": nama,
            "jurusan":    jurusan,
            "posisi":     posisi,
            "scholar_id": scholar_id,
            "judul":      p["judul"],
            "tahun":      p["tahun"],
            "scraped_at": scraped_at,
        }
        for p in pubs
    ]


# =============================================================================
# OUTPUT
# =============================================================================

def append_papers(papers: list[dict]):
    if not papers:
        return

    # CSV
    file_exists = os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerows(papers)

    # JSON
    existing = []
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, encoding="utf-8") as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = []
    existing.extend(papers)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


def log_no_papers(nama: str, scholar_id: str):
    with open(NO_PAPERS_FILE, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} | {nama} | {scholar_id} | 0 paper di {YEAR_MIN}-{YEAR_MAX}\n")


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
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=f"Scrape judul paper Scholar ({YEAR_MIN}-{YEAR_MAX}) dari scholar_ids.csv",
    )
    parser.add_argument("--token", type=str, default=None, help="Token Scrape.do")
    parser.add_argument("--limit", type=int, default=0, help="Jumlah dosen (0=semua)")
    parser.add_argument("--reset", action="store_true", help="Hapus checkpoint, mulai ulang")
    args = parser.parse_args()

    # Resolusi token: argumen → env var → .env file
    global _token
    _token = args.token or os.environ.get("SCRAPEDO_TOKEN", "")
    if not _token:
        env_file = Path(".env")
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("SCRAPEDO_TOKEN="):
                    _token = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break

    if not _token:
        print("ERROR: Token Scrape.do tidak ditemukan!")
        print("  python scrape_papers_simple.py --token YOUR_TOKEN")
        print("  atau isi .env dengan: SCRAPEDO_TOKEN=your_token")
        return

    log.info(f"Token  : {_token[:8]}{'*' * max(0, len(_token)-8)}")
    log.info(f"Filter : tahun {YEAR_MIN}-{YEAR_MAX}")

    if args.reset and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        log.info("Checkpoint dihapus.")

    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: {INPUT_CSV} tidak ditemukan.")
        return

    # Load dan filter dosen yang punya Scholar ID valid
    with open(INPUT_CSV, encoding="utf-8") as f:
        all_dosen = list(csv.DictReader(f))

    valid = [
        d for d in all_dosen
        if d.get("scholar_id", "").strip()
        and d["scholar_id"].strip().upper() != "NOT_FOUND"
    ]
    log.info(f"Dosen valid: {len(valid)} dari {len(all_dosen)}")

    if args.limit > 0:
        valid = valid[:args.limit]
        log.info(f"Mode test: {len(valid)} dosen")

    cp = load_checkpoint()
    done = skipped = no_pub = 0

    try:
        for i, dosen in enumerate(valid, 1):
            key = dosen["nama_dosen"].strip()

            if key in cp["done"]:
                log.info(f"[{i}/{len(valid)}] SKIP: {key}")
                skipped += 1
                continue

            log.info(f"[{i}/{len(valid)}]")
            papers = process_dosen(dosen)
            append_papers(papers)

            if papers:
                done += 1
            else:
                log_no_papers(key, dosen["scholar_id"])
                no_pub += 1

            cp["done"].append(key)
            save_checkpoint(cp)

            t = random.uniform(2, 5)
            log.info(f"  Delay {t:.1f}s...")
            time.sleep(t)

    except KeyboardInterrupt:
        log.info("Dihentikan. Jalankan lagi untuk lanjut dari checkpoint.")

    log.info("=== Selesai ===")
    log.info(f"  Ada paper  : {done} dosen")
    log.info(f"  Kosong     : {no_pub} dosen")
    log.info(f"  Di-skip    : {skipped} dosen")
    log.info(f"  Output CSV : {OUTPUT_CSV}")
    log.info(f"  Output JSON: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()