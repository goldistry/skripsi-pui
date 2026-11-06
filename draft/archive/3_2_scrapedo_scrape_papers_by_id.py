"""
Google Scholar Paper Scraper (by Scholar ID) via Scrape.do
===========================================================
Input  : output/scholar_ids.csv  (hasil find_scholar_ids.py)
           kolom: nama_dosen, jurusan, posisi, scholar_id, scholar_profile_url

Output : output/papers_by_id.csv
         output/papers_by_id.json
         output/checkpoint_papers.json
         output/no_papers.txt
         output/scraper_papers.log

Strategi dua lapis:
  Lapis 1 — List page  : judul, penulis, venue, tahun, total_kutipan
  Lapis 2 — Detail page: publisher, journal_conference, abstract, doi, link_external
            (hanya di-fetch kalau field masih kosong dari list page)

CARA PAKAI:
  python scrape_papers_by_id.py --token YOUR_TOKEN
  python scrape_papers_by_id.py --token YOUR_TOKEN --limit 10
  python scrape_papers_by_id.py --token YOUR_TOKEN --reset
  python scrape_papers_by_id.py --token YOUR_TOKEN --no-detail   # skip detail page
"""

import argparse
import csv
import json
import logging
import os
import random
import re
import time
import urllib.parse
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────────────────────────────────────
INPUT_CSV        = "output/scholar_ids.csv"
OUTPUT_DIR       = "output"
OUTPUT_CSV       = f"{OUTPUT_DIR}/papers_by_id_2.csv"
OUTPUT_JSON      = f"{OUTPUT_DIR}/papers_by_id_2.json"
CHECKPOINT_FILE  = f"{OUTPUT_DIR}/checkpoint_papers_2.json"
NO_PAPERS_FILE   = f"{OUTPUT_DIR}/no_papers_2.txt"

SCHOLAR_BASE     = "https://scholar.google.com"
SCRAPEDO_API     = "http://api.scrape.do"

DELAY_MIN        = 2
DELAY_MAX        = 5
DELAY_PAGE_MIN   = 1
DELAY_PAGE_MAX   = 3
DELAY_DETAIL_MIN = 1   # delay antar fetch detail page (lebih pendek, hemat waktu)
DELAY_DETAIL_MAX = 2

# Kolom output — urutan ini yang akan muncul di CSV
FIXED_COLUMNS = [
    "nama_dosen", "jurusan", "posisi",
    "judul", "penulis", "venue",
    "journal_conference", "publisher",
    "tahun", "total_kutipan",
    "abstract", "doi", "link_external",
    "scholar_id", "scholar_profile_url", "paper_url",
    "scraped_at",
]
# ─────────────────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{OUTPUT_DIR}/scraper_papers.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

_token: str = ""
_fetch_detail: bool = True   # diset dari argparse


# =============================================================================
# SCRAPE.DO
# =============================================================================

def _api_url(target_url: str) -> str:
    return (
        f"{SCRAPEDO_API}/"
        f"?token={_token}"
        f"&url={urllib.parse.quote(target_url)}"
        f"&super=true"
    )


def fetch_soup(target_url: str, max_retries: int = 3) -> BeautifulSoup | None:
    api_url = _api_url(target_url)

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(api_url, timeout=60)
        except Exception as e:
            log.warning(f"  Request error (attempt {attempt}): {e}")
            if attempt < max_retries:
                time.sleep(random.uniform(5, 10))
            continue

        if resp.status_code == 401:
            raise RuntimeError("Token Scrape.do ditolak (HTTP 401). Cek token di dashboard.scrape.do")

        if resp.status_code in (429, 503):
            log.warning(f"  HTTP {resp.status_code} (attempt {attempt}) -- tunggu...")
            time.sleep(random.uniform(10, 20))
            continue

        if resp.status_code != 200:
            log.warning(f"  HTTP {resp.status_code} (attempt {attempt})")
            return None

        body = resp.text.strip()

        if len(body) < 300:
            try:
                err = json.loads(body)
                log.warning(f"  Scrape.do error: {err.get('Message', body)[:120]}")
                if attempt < max_retries:
                    time.sleep(random.uniform(5, 10))
                continue
            except json.JSONDecodeError:
                pass

        soup = BeautifulSoup(body, "html.parser")

        if _is_login_page(soup):
            log.warning(f"  Halaman login Google (attempt {attempt})")
            if attempt < max_retries:
                time.sleep(random.uniform(15, 25))
            continue

        if _is_captcha_page(soup):
            log.warning(f"  CAPTCHA (attempt {attempt}) -- tunggu lebih lama")
            if attempt < max_retries:
                time.sleep(random.uniform(20, 35))
            continue

        return soup

    return None


def _is_login_page(soup: BeautifulSoup) -> bool:
    text = soup.get_text(" ", strip=True).lower()
    hits = sum(1 for s in [
        "sign in to continue to google scholar",
        "forgot email", "create account", "email or phone",
    ] if s in text)
    return hits >= 2


def _is_captcha_page(soup: BeautifulSoup) -> bool:
    text = soup.get_text(" ", strip=True).lower()
    return any(s in text for s in [
        "unusual traffic", "captcha",
        "verify you're not a robot", "i'm not a robot",
    ])


# =============================================================================
# LAPIS 1 — LIST PAGE
# =============================================================================

def get_publications(scholar_id: str) -> list[dict]:
    """
    Ambil semua publikasi dari halaman author profile.
    Menghasilkan field dasar: judul, penulis, venue, tahun, total_kutipan, paper_url.
    """
    pubs      = []
    cstart    = 0
    page_size = 100

    while True:
        url = (
            f"{SCHOLAR_BASE}/citations"
            f"?hl=en&user={scholar_id}"
            f"&view_op=list_works&sortby=pubdate"
            f"&cstart={cstart}&pagesize={page_size}"
        )
        log.info(f"    [List] Fetch cstart={cstart} ...")
        soup = fetch_soup(url)

        if not soup:
            log.warning(f"    Fetch gagal di cstart={cstart}")
            break

        rows = soup.find_all("tr", class_="gsc_a_tr")
        if not rows:
            break

        for row in rows:
            try:
                title_el = row.find("a", class_="gsc_a_at")
                if not title_el:
                    continue
                judul     = title_el.get_text(strip=True)
                href      = title_el.get("href", "")
                paper_url = SCHOLAR_BASE + href if href.startswith("/") else href

                gray_divs = row.find_all("div", class_="gs_gray")
                penulis   = gray_divs[0].get_text(strip=True) if len(gray_divs) > 0 else ""
                venue     = gray_divs[1].get_text(strip=True) if len(gray_divs) > 1 else ""

                year_el   = row.find("span", class_="gsc_a_h")
                tahun     = year_el.get_text(strip=True) if year_el else ""

                cite_el       = row.find("a", class_="gsc_a_ac")
                total_kutipan = cite_el.get_text(strip=True) if cite_el else "0"
                if not total_kutipan:
                    total_kutipan = "0"

                pubs.append({
                    "judul":         judul,
                    "penulis":       penulis,
                    "venue":         venue,
                    "tahun":         tahun,
                    "total_kutipan": total_kutipan,
                    "paper_url":     paper_url,
                    # field detail — diisi kosong dulu
                    "journal_conference": "",
                    "publisher":          "",
                    "abstract":           "",
                    "doi":                "",
                    "link_external":      "",
                })
            except Exception:
                continue

        log.info(f"    +{len(rows)} baris | total: {len(pubs)}")

        if len(rows) < page_size:
            break

        cstart += page_size
        time.sleep(random.uniform(DELAY_PAGE_MIN, DELAY_PAGE_MAX))

    return pubs


# =============================================================================
# LAPIS 2 — DETAIL PAGE
# =============================================================================

# Mapping label yang mungkin muncul di tabel detail Scholar
# Format: { label_lowercase: field_name }
_DETAIL_LABEL_MAP = {
    # Journal / conference
    "journal":                  "journal_conference",
    "conference":               "journal_conference",
    "book":                     "journal_conference",
    "book title":               "journal_conference",
    "source":                   "journal_conference",
    "publication":              "journal_conference",
    "proceedings":              "journal_conference",
    "series":                   "journal_conference",
    # Publisher
    "publisher":                "publisher",
    "penerbit":                 "publisher",
    # DOI / link
    "scholar articles":         "doi",     # Google Scholar sering tampilkan link di sini
}

# Pattern untuk detect DOI dari teks bebas
_DOI_PATTERN = re.compile(
    r"(?:doi\.org/|DOI:?\s*)(10\.\d{4,9}/[^\s\"'<>]+)",
    re.IGNORECASE,
)

# Pattern untuk detect URL eksternal (bukan scholar.google.com)
_URL_PATTERN = re.compile(r"https?://(?!scholar\.google)[^\s\"'<>]+")


def _extract_doi_from_text(text: str) -> str:
    m = _DOI_PATTERN.search(text)
    if m:
        return "https://doi.org/" + m.group(1).rstrip(".")
    return ""


def _extract_external_url(soup: BeautifulSoup) -> str:
    """Cari link eksternal (bukan Scholar) di halaman detail."""
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("http") and "scholar.google" not in href:
            # Skip link umum yang bukan paper
            if any(s in href for s in ["javascript:", "mailto:", "#"]):
                continue
            return href
    return ""


def enrich_with_detail(pub: dict) -> dict:
    """
    Fetch halaman detail paper dan tambahkan field yang masih kosong.
    Hanya field kosong yang akan diisi — field yang sudah terisi dari list page
    TIDAK ditimpa.
    """
    paper_url = pub.get("paper_url", "")
    if not paper_url or "scholar.google.com" not in paper_url:
        return pub

    # Cek apakah ada field yang masih perlu diisi
    needs = [
        f for f in ("journal_conference", "publisher", "abstract", "doi", "link_external")
        if not pub.get(f, "").strip()
    ]
    if not needs:
        return pub  # Semua sudah terisi, skip fetch

    log.info(f"      [Detail] {paper_url[:80]}...")
    soup = fetch_soup(paper_url)
    if not soup:
        return pub

    # ── Abstract ──────────────────────────────────────────────────────────────
    # div#gsc_oci_descr atau div.gsc_oci_value yang panjang
    if "abstract" in needs:
        abstract = ""
        desc_div = soup.find("div", id="gsc_oci_descr")
        if desc_div:
            abstract = desc_div.get_text(" ", strip=True)
        if not abstract:
            # Fallback: value terpanjang di tabel (kemungkinan abstract)
            for val in soup.find_all("div", class_="gsc_oci_value"):
                text = val.get_text(" ", strip=True)
                if len(text) > len(abstract):
                    abstract = text
        if abstract:
            pub["abstract"] = abstract[:2000]  # potong kalau terlalu panjang

    # ── Tabel field (label → value) ───────────────────────────────────────────
    # Struktur: div.gsc_oci_field (label) + div.gsc_oci_value (value)
    fields_in_page = soup.find_all("div", class_="gsc_oci_field")
    values_in_page = soup.find_all("div", class_="gsc_oci_value")

    for label_el, value_el in zip(fields_in_page, values_in_page):
        label_text = label_el.get_text(strip=True).lower()
        value_text = value_el.get_text(" ", strip=True)

        mapped = _DETAIL_LABEL_MAP.get(label_text)
        if mapped and mapped in needs and not pub.get(mapped, "").strip():
            pub[mapped] = value_text

        # Coba ekstrak DOI dari semua field
        if "doi" in needs and not pub.get("doi", "").strip():
            doi = _extract_doi_from_text(value_text)
            if doi:
                pub["doi"] = doi

        # Coba ekstrak link eksternal dari semua field
        if "link_external" in needs and not pub.get("link_external", "").strip():
            url = _extract_external_url(value_el)
            if url:
                pub["link_external"] = url

    # ── Fallback link_external: cari di seluruh halaman ───────────────────────
    if "link_external" in needs and not pub.get("link_external", "").strip():
        url = _extract_external_url(soup)
        if url:
            pub["link_external"] = url

    return pub


# =============================================================================
# PROSES SATU DOSEN
# =============================================================================

def process_dosen(dosen: dict) -> list[dict]:
    nama        = dosen["nama_dosen"]
    scholar_id  = dosen["scholar_id"]
    profile_url = dosen.get("scholar_profile_url",
                            f"{SCHOLAR_BASE}/citations?user={scholar_id}")
    jurusan     = dosen.get("jurusan", "")
    posisi      = dosen.get("posisi", "")

    log.info(f">> {nama} (ID: {scholar_id})")

    # Lapis 1: List page
    pubs = get_publications(scholar_id)
    log.info(f"   Total publikasi: {len(pubs)}")

    papers = []
    for idx, pub in enumerate(pubs, 1):
        # Lapis 2: Detail page (opsional, hanya kalau ada field kosong)
        if _fetch_detail:
            log.info(f"   Paper {idx}/{len(pubs)}: '{pub['judul'][:50]}...'")
            pub = enrich_with_detail(pub)
            time.sleep(random.uniform(DELAY_DETAIL_MIN, DELAY_DETAIL_MAX))
        else:
            log.info(f"   Paper {idx}/{len(pubs)}: '{pub['judul'][:50]}' (skip detail)")

        papers.append({
            "nama_dosen":          nama,
            "jurusan":             jurusan,
            "posisi":              posisi,
            "judul":               pub["judul"],
            "penulis":             pub["penulis"],
            "venue":               pub["venue"],
            "journal_conference":  pub.get("journal_conference", ""),
            "publisher":           pub.get("publisher", ""),
            "tahun":               pub["tahun"],
            "total_kutipan":       pub["total_kutipan"],
            "abstract":            pub.get("abstract", ""),
            "doi":                 pub.get("doi", ""),
            "link_external":       pub.get("link_external", ""),
            "scholar_id":          scholar_id,
            "scholar_profile_url": profile_url,
            "paper_url":           pub["paper_url"],
            "scraped_at":          datetime.now().isoformat(),
        })

    return papers


# =============================================================================
# OUTPUT
# =============================================================================

def append_papers(papers: list[dict]):
    if not papers:
        return

    file_exists = os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIXED_COLUMNS, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerows(papers)

    existing: list = []
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, encoding="utf-8") as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = []
    existing.extend(papers)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


def log_no_papers(nama: str, scholar_id: str, reason: str = ""):
    with open(NO_PAPERS_FILE, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} | {nama} | {scholar_id} | {reason}\n")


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
    log.info(f"  Delay {t:.1f}s sebelum dosen berikutnya...")
    time.sleep(t)


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Scrape publikasi Scholar dari scholar_ids.csv via Scrape.do",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  python scrape_papers_by_id.py --token YOUR_TOKEN
  python scrape_papers_by_id.py --token YOUR_TOKEN --limit 10
  python scrape_papers_by_id.py --token YOUR_TOKEN --reset
  python scrape_papers_by_id.py --token YOUR_TOKEN --no-detail
        """
    )
    parser.add_argument("--token", type=str, default=None)
    parser.add_argument("--limit", type=int, default=0,
                        help="Jumlah dosen (0 = semua)")
    parser.add_argument("--reset", action="store_true",
                        help="Hapus checkpoint dan mulai dari awal")
    parser.add_argument("--no-detail", action="store_true",
                        help="Skip fetch detail page (lebih cepat, data kurang lengkap)")
    args = parser.parse_args()

    global _token, _fetch_detail
    _fetch_detail = not args.no_detail

    # Resolusi token
    _token = args.token or os.environ.get("SCRAPEDO_TOKEN", "")
    if not _token:
        for env_file in [Path(".env"), Path(__file__).parent / ".env"]:
            try:
                if env_file.exists():
                    for line in env_file.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line.startswith("SCRAPEDO_TOKEN="):
                            _token = line.split("=", 1)[1].strip().strip('"').strip("'")
                            log.info(f"Token dari: {env_file.resolve()}")
                            break
                if _token:
                    break
            except Exception:
                continue

    if not _token:
        print("ERROR: Token Scrape.do tidak ditemukan!")
        print("  Opsi 1: --token YOUR_TOKEN")
        print("  Opsi 2: .env → SCRAPEDO_TOKEN=your_token")
        print("  Opsi 3: set SCRAPEDO_TOKEN=your_token (environment variable)")
        print("\nDaftar gratis: https://dashboard.scrape.do/sign-up")
        return

    log.info(f"Token   : {_token[:8]}{'*' * max(0, len(_token)-8)}")
    log.info(f"Detail  : {'ON' if _fetch_detail else 'OFF (--no-detail)'}")

    if args.reset and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        log.info("Checkpoint dihapus.")

    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: File tidak ditemukan: {INPUT_CSV}")
        print("Jalankan find_scholar_ids.py terlebih dahulu.")
        return

    all_dosen = load_csv(INPUT_CSV)
    valid = [
        d for d in all_dosen
        if d.get("scholar_id", "").strip() and d["scholar_id"].strip() != "NOT_FOUND"
    ]
    log.info(f"Total dosen valid: {len(valid)} dari {len(all_dosen)}")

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

            if not papers:
                log_no_papers(key, dosen["scholar_id"], "0 publikasi ditemukan")
                no_pub += 1
            else:
                done += 1

            cp["done"].append(key)
            save_checkpoint(cp)
            sleep_random()

    except KeyboardInterrupt:
        log.info("\nDihentikan. Jalankan lagi untuk melanjutkan dari checkpoint.")

    log.info(f"\n=== Selesai ===")
    log.info(f"  Berhasil   : {done} dosen")
    log.info(f"  0 publikasi: {no_pub} dosen")
    log.info(f"  Di-skip    : {skipped} dosen")
    log.info(f"  Output CSV : {OUTPUT_CSV}")
    log.info(f"  Output JSON: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()