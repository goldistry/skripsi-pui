"""
Google Scholar Scraper (Scrape.do) - Dosen Universitas Kristen Petra
=====================================================================
Pendekatan mengikuti: https://scrape.do/blog/google-scholar-scraping/
Disesuaikan untuk scraping author profile dosen Petra.

Field publikasi diambil FLEKSIBEL:
  - Dari div.gs_gray: baris pertama = authors, baris kedua = venue
    (venue bisa journal, conference, book, dll — apapun yang ada)
  - Tidak hardcode asumsi "ini journal" atau "ini conference"

SETUP:
    pip install requests beautifulsoup4 lxml

    Jalankan:
      python scrape_scholar_scrapedo.py --skenario 1 --limit 5 --token YOUR_TOKEN
      python scrape_scholar_scrapedo.py --skenario 2 --jurusan "Civil Engineering" --token YOUR_TOKEN
      python scrape_scholar_scrapedo.py --skenario 3 --token YOUR_TOKEN

    DEBUG:
      python scrape_scholar_scrapedo.py --debug --token YOUR_TOKEN
      python scrape_scholar_scrapedo.py --debug --debug-name "Budi Hartono" --token YOUR_TOKEN

    TIP: Simpan token di .env → SCRAPEDO_TOKEN=your_token_here

OUTPUT:
    output/papers_scrapedo.csv      <- semua paper
    output/papers_scrapedo.json     <- untuk ML/analisis
    output/checkpoint_scrapedo.json <- progress (jangan dihapus!)
    output/no_profile_scrapedo.txt  <- dosen tanpa Scholar profile
    output/scraper_scrapedo.log     <- log lengkap
    output/debug_response.html      <- (debug) raw HTML

CATATAN KREDIT:
    super=true = 5 credits/request (free tier: 1000 credits)
    Estimasi per dosen: 1 search + 1-2 halaman list = ~3 requests = 15 credits
    Free tier cukup untuk ~66 dosen (list saja, tanpa detail per paper)
"""

import argparse
import csv
import json
import logging
import os
import random
import re
import time
import unicodedata
import urllib.parse
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────────────────────────────────────
INPUT_CSV       = "output/dosen_dedup.csv"
OUTPUT_DIR      = "output"
CHECKPOINT_FILE = f"{OUTPUT_DIR}/checkpoint_scrapedo.json"
OUTPUT_CSV      = f"{OUTPUT_DIR}/papers_scrapedo.csv"
OUTPUT_JSON     = f"{OUTPUT_DIR}/papers_scrapedo.json"
NO_PROFILE_FILE = f"{OUTPUT_DIR}/no_profile_scrapedo.txt"
DEBUG_HTML_FILE = f"{OUTPUT_DIR}/debug_response.html"

SCHOLAR_BASE    = "https://scholar.google.com"
SCRAPEDO_API    = "http://api.scrape.do"

# Delay antar request (detik)
DELAY_MIN     = 2
DELAY_MAX     = 5
DELAY_PUB_MIN = 1
DELAY_PUB_MAX = 3

# Kolom tetap di output CSV (urutan paling depan)
# "venue" = apapun yang ada di baris kedua gs_gray (journal/conference/book/dll)
FIXED_COLUMNS = [
    "jurusan", "nama_dosen", "posisi",
    "judul", "penulis", "venue", "tahun", "total_kutipan",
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
        logging.FileHandler(f"{OUTPUT_DIR}/scraper_scrapedo.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

_token: str = ""


# =============================================================================
# SCRAPE.DO CORE
# Mengikuti pola dari scrape.do/blog/google-scholar-scraping
# =============================================================================

def _scrapedo_url(target_url: str) -> str:
    """Bangun URL Scrape.do dari URL target. super=true wajib untuk Scholar."""
    return (
        f"{SCRAPEDO_API}/"
        f"?token={_token}"
        f"&url={urllib.parse.quote(target_url)}"
        f"&super=true"
    )


def fetch_soup(target_url: str, max_retries: int = 3) -> BeautifulSoup | None:
    """
    Fetch URL target lewat Scrape.do, kembalikan BeautifulSoup.
    Retry otomatis untuk error sementara.
    Deteksi login page dan CAPTCHA.
    """
    api_url = _scrapedo_url(target_url)

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(api_url, timeout=60)
        except Exception as e:
            log.warning(f"  Request error (attempt {attempt}): {e}")
            if attempt < max_retries:
                time.sleep(random.uniform(5, 10))
            continue

        if resp.status_code == 401:
            raise RuntimeError(
                "Token Scrape.do ditolak (HTTP 401). "
                "Cek token di dashboard.scrape.do"
            )

        if resp.status_code in (429, 503):
            log.warning(f"  HTTP {resp.status_code} (attempt {attempt}) -- tunggu...")
            time.sleep(random.uniform(10, 20))
            continue

        if resp.status_code != 200:
            log.warning(f"  HTTP {resp.status_code} (attempt {attempt})")
            return None

        body = resp.text.strip()

        # Scrape.do kadang return JSON error pendek dengan status 200
        if len(body) < 300:
            try:
                err = json.loads(body)
                log.warning(f"  Scrape.do error (attempt {attempt}): {err.get('Message', body)[:100]}")
                if attempt < max_retries:
                    time.sleep(random.uniform(5, 10))
                continue
            except json.JSONDecodeError:
                pass

        soup = BeautifulSoup(body, "lxml")

        # Cek login page -- ini masalah utama yang dilaporkan
        if _is_login_page(soup):
            log.warning(f"  Halaman login Google (attempt {attempt})")
            log.warning(f"  Scrape.do free tier mungkin tidak cukup bypass login Scholar.")
            log.warning(f"  Coba upgrade ke Hobby plan atau ganti ke SerpAPI.")
            if attempt < max_retries:
                time.sleep(random.uniform(15, 25))
            continue

        # Cek CAPTCHA
        if _is_captcha_page(soup):
            log.warning(f"  CAPTCHA terdeteksi (attempt {attempt})")
            if attempt < max_retries:
                time.sleep(random.uniform(20, 35))
            continue

        return soup

    return None


def _is_login_page(soup: BeautifulSoup) -> bool:
    text = soup.get_text(" ", strip=True).lower()
    hits = sum(1 for s in [
        "sign in to continue to google scholar",
        "forgot email",
        "create account",
        "email or phone",
    ] if s in text)
    return hits >= 2


def _is_captcha_page(soup: BeautifulSoup) -> bool:
    text = soup.get_text(" ", strip=True).lower()
    return any(s in text for s in [
        "unusual traffic", "captcha", "verify you're not a robot", "i'm not a robot",
    ])


# =============================================================================
# DEBUG MODE
# =============================================================================

def run_debug(test_name: str = "Adi Santosa"):
    """
    Fetch satu halaman author profile search, simpan HTML, cetak diagnostik.
    Berguna untuk verifikasi apakah Scrape.do bisa bypass Scholar.
    """
    log.info("=== DEBUG MODE ===")
    log.info(f"Test nama : '{test_name}'")
    log.info(f"Token     : {_token[:8]}{'*' * max(0, len(_token) - 8)}")

    # Test 1: Search author
    search_url = (
        f"{SCHOLAR_BASE}/citations"
        f"?hl=en&view_op=search_authors&mauthors={urllib.parse.quote(test_name + ' petra')}"
    )
    log.info(f"\n[Test 1] Search author URL: {search_url}")
    log.info(f"API URL: {_scrapedo_url(search_url).replace(_token, _token[:8]+'***')}")
    log.info("Mengirim request...")

    try:
        resp = requests.get(_scrapedo_url(search_url), timeout=60)
    except Exception as e:
        log.error(f"Request gagal: {e}")
        return

    log.info(f"Status : {resp.status_code} | Length: {len(resp.text)} chars")

    with open(DEBUG_HTML_FILE, "w", encoding="utf-8") as f:
        f.write(resp.text)
    log.info(f"HTML disimpan: {DEBUG_HTML_FILE}")

    soup = BeautifulSoup(resp.text, "lxml")
    title = soup.title.string if soup.title else "(no title)"
    log.info(f"<title>: {title}")

    if _is_login_page(soup):
        log.warning("\nHALAMAN LOGIN TERDETEKSI")
        log.warning("  Google Scholar meminta sign-in.")
        log.warning("  Kemungkinan free tier Scrape.do tidak cukup untuk bypass ini.")
        log.warning("  Solusi: upgrade ke Hobby plan ($29/bulan) atau pakai SerpAPI.")
        return

    if _is_captcha_page(soup):
        log.warning("\nCAPTCHA TERDETEKSI -- tunggu beberapa menit lalu coba lagi.")
        return

    # Cek selector author cards (dari blog scrape.do)
    log.info("\n-- Selector check --")
    checks = [
        ("div.gs_ai.gs_scl", "Author cards (utama)"),
        ("div.gs_ai",        "Author cards (fallback)"),
        ("div.gsc_1usr",     "Author cards (format lama)"),
        ("h3.gs_ai_name",    "Author name heading"),
    ]
    found = False
    for sel, desc in checks:
        els = soup.select(sel)
        if els:
            log.info(f"  OK {sel:<25} -> {len(els)} elemen  ({desc})")
            found = True
        else:
            log.info(f"  -- {sel:<25} -> tidak ditemukan  ({desc})")

    if not found:
        log.warning("\nTidak ada author card ditemukan.")
        log.warning(f"  Preview HTML: {soup.get_text(' ', strip=True)[:300]}")
        return

    # Coba extract kandidat
    candidates = _extract_author_candidates(soup)
    if candidates:
        log.info(f"\nExtract berhasil: {len(candidates)} kandidat")
        for c in candidates:
            log.info(f"  . {c['name']:<30} | {c['affiliation'][:50]} | ID: {c['scholar_id']}")
    else:
        log.warning("\nSelector ditemukan tapi extract gagal. Cek HTML manual.")

    # Test 2: Kalau ada kandidat, coba ambil publikasi
    if candidates:
        cand = candidates[0]
        log.info(f"\n[Test 2] Ambil publikasi: {cand['name']} (ID: {cand['scholar_id']})")
        pubs = get_publication_list(cand["scholar_id"], max_pubs=5)
        log.info(f"  Hasil: {len(pubs)} publikasi (max 5 untuk debug)")
        for p in pubs[:3]:
            log.info(f"  . {p['judul'][:60]}")
            log.info(f"    venue : {p['venue'][:60]}")
            log.info(f"    tahun : {p['tahun']} | kutipan: {p['total_kutipan']}")

    log.info(f"\n[Debug selesai] Buka {DEBUG_HTML_FILE} untuk inspeksi HTML lengkap.")


# =============================================================================
# NAME MATCHING
# =============================================================================

def _normalize(name: str) -> list[str]:
    n = unicodedata.normalize("NFD", name)
    n = "".join(c for c in n if unicodedata.category(c) != "Mn")
    return n.lower().replace(".", "").replace(",", "").split()


def is_name_match(nama_csv: str, nama_profile: str, threshold: float = 0.4) -> bool:
    if not nama_profile:
        return False
    toks_csv     = _normalize(nama_csv)
    toks_profile = _normalize(nama_profile)
    set_csv      = set(toks_csv)

    if len(toks_csv) == 1:
        return set_csv == set(toks_profile)

    # Expand inisial gabung (mis. "gs" -> ["g","s"])
    expanded = []
    for tok in toks_profile:
        if 2 <= len(tok) <= 4 and tok not in set_csv:
            initials = {t[0] for t in toks_csv}
            if all(ch in initials for ch in tok):
                expanded.extend(list(tok))
            else:
                expanded.append(tok)
        else:
            expanded.append(tok)
    set_exp = set(expanded)

    def matched(tc: str) -> bool:
        return tc in set_exp or tc[0] in set_exp

    hits  = [tc for tc in toks_csv if matched(tc)]
    ratio = len(hits) / len(toks_csv)

    if len(toks_csv) == 2:
        return len(hits) == 2
    return ratio >= threshold and matched(toks_csv[-1])


# =============================================================================
# SCHOLAR PARSING
# Mengikuti selector dari scrape.do/blog/google-scholar-scraping
# =============================================================================

def _extract_author_candidates(soup: BeautifulSoup) -> list[dict]:
    """
    Extract kandidat author dari halaman search_authors.
    Selector mengikuti blog scrape.do: div.gs_ai.gs_scl > h3.gs_ai_name > a
    """
    cards = (
        soup.select("div.gs_ai.gs_scl") or
        soup.select("div.gs_ai") or
        soup.select("div.gsc_1usr")
    )

    candidates = []
    for card in cards:
        try:
            name_el = (
                card.select_one("h3.gs_ai_name a") or
                card.select_one("h3 a") or
                card.select_one("a[href*='user=']")
            )
            if not name_el:
                continue

            name = name_el.get_text(strip=True) or name_el.get("title", "")
            if not name:
                continue

            href = name_el.get("href", "")
            m    = re.search(r"user=([^&]+)", href)
            scid = m.group(1) if m else ""

            affil_el = (
                card.select_one("div.gs_ai_aff") or
                card.select_one("div.gsc_prf_il") or
                card.select_one(".gs_ai_inst")
            )
            affil = affil_el.get_text(strip=True) if affil_el else ""

            candidates.append({
                "name":        name,
                "affiliation": affil,
                "scholar_id":  scid,
                "profile_url": SCHOLAR_BASE + href if href.startswith("/") else href,
            })
        except Exception:
            continue

    return candidates


def get_publication_list(scholar_id: str, max_pubs: int = 0) -> list[dict]:
    """
    Ambil daftar publikasi dari halaman author profile.

    Mengikuti teknik dari blog scrape.do:
      - Pagination via ?cstart=N&pagesize=100 (Scholar server-side rendered, tidak perlu render=true)
      - Selector per row: tr.gsc_a_tr

    Field yang diambil dari setiap row:
      a.gsc_a_at       -> judul + link ke halaman detail Scholar
      div.gs_gray[0]   -> penulis (authors)
      div.gs_gray[1]   -> venue (FLEKSIBEL: journal, conference, book chapter, dll)
      span.gsc_a_h     -> tahun publikasi
      a.gsc_a_ac       -> jumlah kutipan

    Kenapa "venue" bukan "journal"?
      Google Scholar tidak membedakan tipe publikasi di list ini.
      Baris kedua div.gs_gray bisa berisi nama journal, nama conference,
      nama buku, nama tesis, dll. Semua disimpan di kolom "venue" apa adanya,
      sehingga analisis tipe publikasi bisa dilakukan di tahap berikutnya.
    """
    pubs      = []
    cstart    = 0
    page_size = 100

    while True:
        url = (
            f"{SCHOLAR_BASE}/citations"
            f"?hl=en&user={scholar_id}&view_op=list_works"
            f"&sortby=pubdate&cstart={cstart}&pagesize={page_size}"
        )
        soup = fetch_soup(url)
        if not soup:
            break

        # Selector dari blog scrape.do: tr.gsc_a_tr
        rows = soup.select("tr.gsc_a_tr")
        if not rows:
            break

        for row in rows:
            try:
                # Judul dan link ke halaman detail Scholar
                title_el = row.select_one("a.gsc_a_at")
                if not title_el:
                    continue

                judul = title_el.get_text(strip=True)
                href  = title_el.get("href", "")
                paper_url = SCHOLAR_BASE + href if href.startswith("/") else href

                # Penulis dan venue dari div.gs_gray
                # Baris pertama = penulis, baris kedua = venue
                # venue bisa berisi nama journal, nama conference, atau apapun
                gray_divs = row.select("div.gs_gray")
                penulis   = gray_divs[0].get_text(strip=True) if len(gray_divs) > 0 else ""
                venue     = gray_divs[1].get_text(strip=True) if len(gray_divs) > 1 else ""

                # Tahun publikasi
                year_el = row.select_one("span.gsc_a_h")
                tahun   = year_el.get_text(strip=True) if year_el else ""

                # Jumlah kutipan
                cite_el       = row.select_one("a.gsc_a_ac")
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
                })
            except Exception:
                continue

        # Cek batas max_pubs
        if max_pubs > 0 and len(pubs) >= max_pubs:
            pubs = pubs[:max_pubs]
            break

        # Stop kalau halaman ini tidak penuh (sudah halaman terakhir)
        if len(rows) < page_size:
            break

        cstart += page_size
        sleep_random(DELAY_PUB_MIN, DELAY_PUB_MAX)

    return pubs


# =============================================================================
# FIND PROFILE
# =============================================================================

def find_profile(nama_dosen: str, nama_variants: str = "") -> dict | None:
    """
    Cari profile Scholar dosen dengan query "<nama> petra".
    Validasi: nama cocok DAN affiliasi mengandung kata kunci Petra.
    Coba variant nama kalau nama utama tidak ketemu.
    """
    names_to_try = [nama_dosen]
    for v in nama_variants.split(" | "):
        v = v.strip()
        if v and v != nama_dosen and v not in names_to_try:
            names_to_try.append(v)

    for attempt, nama in enumerate(names_to_try, 1):
        if attempt > 1:
            log.info(f"  [Fallback] Coba variant: '{nama}'")
            sleep_random(2, 3)

        log.info(f"  Search: '{nama} petra'")
        search_url = (
            f"{SCHOLAR_BASE}/citations"
            f"?hl=en&view_op=search_authors&mauthors={urllib.parse.quote(nama + ' petra')}"
        )
        soup = fetch_soup(search_url)
        if not soup:
            continue

        candidates = _extract_author_candidates(soup)
        log.info(f"  {len(candidates)} kandidat ditemukan")

        for cand in candidates:
            cname  = cand["name"]
            caffil = cand["affiliation"].lower()
            log.info(f"  Cek: '{cname}' | '{caffil[:55]}'")

            if not is_name_match(nama, cname):
                log.info(f"    nama tidak cocok")
                continue

            if caffil and not any(kw in caffil for kw in ["petra", "surabaya", "pcu"]):
                log.info(f"    affiliasi tidak cocok")
                continue

            log.info(f"    Profile ditemukan: '{cname}' (ID: {cand['scholar_id']})")
            return cand

        log.info(f"  Tidak ada yang cocok untuk: '{nama}'")

    return None


# =============================================================================
# PROCESS DOSEN
# =============================================================================

def process_dosen(dosen: dict) -> list[dict]:
    """
    Proses satu dosen: cari profile -> ambil daftar publikasi.
    Setiap publikasi langsung mengandung judul, penulis, venue, tahun, kutipan.
    Tidak perlu fetch detail per paper (hemat kredit).
    """
    nama          = dosen["nama_dosen"]
    nama_variants = dosen.get("nama_variants", "")
    jurusan_str   = dosen.get("jurusan", "")
    posisi        = dosen.get("posisi", "")

    log.info(f">> {nama}")
    log.info(f"   Jurusan : {jurusan_str[:80]}")

    profile = find_profile(nama, nama_variants)
    if not profile:
        reason = f"Profile tidak ditemukan (cari: '{nama} petra')"
        log_no_profile(nama, jurusan_str, reason)
        log.info(f"   {reason}")
        return []

    scholar_id  = profile["scholar_id"]
    profile_url = profile["profile_url"]

    sleep_random(1, 2)
    log.info(f"   Mengambil publikasi (ID: {scholar_id})...")
    pubs = get_publication_list(scholar_id)
    log.info(f"   Total: {len(pubs)} publikasi")

    papers = []
    for pub in pubs:
        paper = {
            "jurusan":             jurusan_str,
            "nama_dosen":          nama,
            "posisi":              posisi,
            "judul":               pub["judul"],
            "penulis":             pub["penulis"],
            "venue":               pub["venue"],
            "tahun":               pub["tahun"],
            "total_kutipan":       pub["total_kutipan"],
            "scholar_id":          scholar_id,
            "scholar_profile_url": profile_url,
            "paper_url":           pub["paper_url"],
            "scraped_at":          datetime.now().isoformat(),
        }
        papers.append(paper)

    log.info(f"   {len(papers)} paper selesai")
    return papers


# =============================================================================
# CSV / JSON OUTPUT
# =============================================================================

def load_existing_columns() -> list[str]:
    if not os.path.exists(OUTPUT_CSV):
        return []
    with open(OUTPUT_CSV, encoding="utf-8", newline="") as f:
        try:
            return next(csv.reader(f))
        except StopIteration:
            return []


def append_papers(papers: list[dict]):
    if not papers:
        return

    # Kumpulkan kolom dinamis (di luar FIXED_COLUMNS)
    extra = []
    for p in papers:
        for k in p:
            if k not in FIXED_COLUMNS and k not in extra:
                extra.append(k)

    existing = load_existing_columns()
    if existing:
        added = [c for c in extra if c not in existing]
        if added:
            log.info(f"  Kolom baru: {added} -- rebuild CSV")
            _rebuild_csv(existing + added)
            all_cols = existing + added
        else:
            all_cols = existing
    else:
        all_cols = FIXED_COLUMNS + [c for c in extra if c not in FIXED_COLUMNS]

    file_exists = os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerows(papers)

    existing_json: list = []
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, encoding="utf-8") as f:
            try:
                existing_json = json.load(f)
            except json.JSONDecodeError:
                existing_json = []
    existing_json.extend(papers)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(existing_json, f, ensure_ascii=False, indent=2)


def _rebuild_csv(new_cols: list[str]):
    if not os.path.exists(OUTPUT_CSV):
        return
    with open(OUTPUT_CSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=new_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def log_no_profile(nama: str, jurusan: str, reason: str = ""):
    with open(NO_PROFILE_FILE, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} | {jurusan} | {nama} | {reason}\n")


# =============================================================================
# UTILITAS
# =============================================================================

def sleep_random(mn=DELAY_MIN, mx=DELAY_MAX):
    time.sleep(random.uniform(mn, mx))


def load_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _jurusan_list(d: dict) -> list[str]:
    return [j.strip() for j in d.get("jurusan", "").split(" | ") if j.strip()]


def dosen_in_jurusan(all_dosen: list[dict], target: str) -> list[dict]:
    return [d for d in all_dosen if target in _jurusan_list(d)]


def all_jurusans(all_dosen: list[dict]) -> list[str]:
    s: set[str] = set()
    for d in all_dosen:
        s.update(_jurusan_list(d))
    return sorted(s)


def checkpoint_key(dosen: dict) -> str:
    return dosen["nama_dosen"].strip()


def load_checkpoint() -> dict:
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"done": [], "no_profile": [], "last_updated": None}


def save_checkpoint(cp: dict):
    cp["last_updated"] = datetime.now().isoformat()
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(cp, f, ensure_ascii=False, indent=2)


# =============================================================================
# SKENARIO
# =============================================================================

def run_skenario_1(all_dosen: list[dict], limit: int = 10):
    """Test: scrape N dosen pertama tanpa checkpoint."""
    log.info(f"=== SKENARIO 1: Test ({limit} dosen) ===")
    all_papers: list[dict] = []
    try:
        for dosen in all_dosen[:limit]:
            papers = process_dosen(dosen)
            all_papers.extend(papers)
            append_papers(papers)
            sleep_random()
    except KeyboardInterrupt:
        log.info("Dihentikan manual.")
    log.info(f"Selesai. Total paper: {len(all_papers)}")


def run_skenario_2(all_dosen: list[dict], target_jurusan: str | None = None):
    """Batch per jurusan dengan checkpoint otomatis."""
    log.info("=== SKENARIO 2: Batch per Jurusan ===")
    cp       = load_checkpoint()
    jurusans = [target_jurusan] if target_jurusan else all_jurusans(all_dosen)

    try:
        for jurusan in jurusans:
            targets = dosen_in_jurusan(all_dosen, jurusan)
            log.info(f"\n+-- {jurusan} ({len(targets)} dosen)")
            for dosen in targets:
                key = checkpoint_key(dosen)
                if key in cp["done"]:
                    log.info(f"  [SKIP] {dosen['nama_dosen']}")
                    continue
                papers = process_dosen(dosen)
                append_papers(papers)
                cp["done"].append(key)
                if not papers:
                    cp["no_profile"].append(key)
                save_checkpoint(cp)
                sleep_random()
            log.info(f"+-- Selesai: {jurusan}")
    except KeyboardInterrupt:
        log.info("\nDihentikan. Jalankan lagi untuk melanjutkan.")

    log.info("Skenario 2 selesai.")


def run_skenario_3(all_dosen: list[dict]):
    """Full: semua dosen dengan checkpoint otomatis."""
    log.info(f"=== SKENARIO 3: Full ({len(all_dosen)} dosen) ===")
    cp = load_checkpoint()

    try:
        for i, dosen in enumerate(all_dosen, 1):
            key = checkpoint_key(dosen)
            if key in cp["done"]:
                log.info(f"[{i}/{len(all_dosen)}] SKIP: {dosen['nama_dosen']}")
                continue
            log.info(f"[{i}/{len(all_dosen)}]")
            papers = process_dosen(dosen)
            append_papers(papers)
            cp["done"].append(key)
            if not papers:
                cp["no_profile"].append(key)
            save_checkpoint(cp)
            sleep_random()
    except KeyboardInterrupt:
        log.info("\nDihentikan. Jalankan lagi perintah yang sama untuk melanjutkan.")

    log.info("Skenario 3 selesai.")


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Google Scholar Scraper via Scrape.do - Dosen Petra",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  Debug dulu:
    python scrape_scholar_scrapedo.py --debug --token TOKEN
    python scrape_scholar_scrapedo.py --debug --debug-name "Budi Santoso" --token TOKEN

  Skenario 1 - test 5 dosen:
    python scrape_scholar_scrapedo.py --skenario 1 --limit 5 --token TOKEN

  Skenario 2 - satu jurusan:
    python scrape_scholar_scrapedo.py --skenario 2 --jurusan "Civil Engineering" --token TOKEN

  Skenario 3 - semua dosen:
    python scrape_scholar_scrapedo.py --skenario 3 --token TOKEN

  Lanjut dari checkpoint (otomatis, tidak perlu flag tambahan):
    python scrape_scholar_scrapedo.py --skenario 3 --token TOKEN

  Mulai dari awal:
    python scrape_scholar_scrapedo.py --skenario 3 --reset-checkpoint --token TOKEN
        """
    )
    parser.add_argument("--skenario", type=int, choices=[1, 2, 3])
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug-name", type=str, default="Adi Santosa")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--jurusan", type=str, default=None)
    parser.add_argument("--token", type=str, default=None)
    parser.add_argument("--reset-checkpoint", action="store_true")
    args = parser.parse_args()

    if not args.debug and args.skenario is None:
        parser.error("Pilih --skenario {1,2,3} atau --debug")

    # Resolusi token
    global _token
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
        print("  1. --token YOUR_TOKEN")
        print("  2. File .env: SCRAPEDO_TOKEN=your_token")
        print("  3. Environment variable: set SCRAPEDO_TOKEN=your_token")
        print("\nDaftar gratis: https://dashboard.scrape.do/sign-up")
        return

    log.info(f"Token: {_token[:8]}{'*' * max(0, len(_token) - 8)}")

    if args.debug:
        run_debug(args.debug_name)
        return

    if args.reset_checkpoint and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        log.info("Checkpoint dihapus.")

    all_dosen = load_csv(INPUT_CSV)
    log.info(f"Total dosen: {len(all_dosen)}")

    if args.skenario == 1:
        run_skenario_1(all_dosen, args.limit)
    elif args.skenario == 2:
        run_skenario_2(all_dosen, args.jurusan)
    elif args.skenario == 3:
        run_skenario_3(all_dosen)


if __name__ == "__main__":
    main()