"""
Google Scholar Scraper - Dosen Universitas Kristen Petra
=========================================================
Membaca hasil dedup_dosen.py (dosen_dedup.csv) dan scraping paper dari
Google Scholar untuk setiap dosen unik (352 dosen).

Kolom input dari dosen_dedup.csv:
    nama_dosen    → nama utama dosen
    nama_variants → semua varian nama dipisah " | " (untuk fallback pencarian)
    jurusan       → semua jurusan dipisah " | " (satu dosen bisa multi-jurusan)
    posisi        → semua posisi dipisah " | "

SKENARIO:
    1 → Test mode  : scrape N dosen pertama (default 10)
    2 → Batch mode : scrape per jurusan dengan checkpoint otomatis
    3 → Full mode  : scrape semua 352 dosen dengan checkpoint otomatis

CARA PAKAI:
    python scholar_scraper.py --skenario 1 --limit 10
    python scholar_scraper.py --skenario 2 --jurusan "Civil Engineering"
    python scholar_scraper.py --skenario 2   # semua jurusan, satu per satu
    python scholar_scraper.py --skenario 3   # semua dosen sekaligus

CHECKPOINT:
    Progress disimpan otomatis di output/checkpoint.json (key = nama_dosen).
    Kalau script dihentikan (Ctrl+C), tinggal jalankan lagi perintah yang sama
    dan script akan lanjut dari dosen terakhir yang belum selesai.

OUTPUT:
    output/papers_all.csv    → semua paper (bisa dibuka di Excel)
    output/papers_all.json   → semua paper (untuk training model ML)
    output/checkpoint.json   → progress tracker (jangan dihapus)
    output/no_profile.txt    → dosen yang tidak punya Google Scholar profile
"""

import argparse
import csv
import json
import os
import random
import time
import logging
from datetime import datetime
from pathlib import Path

import unicodedata
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    TimeoutException, NoSuchElementException, WebDriverException
)

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI — ubah sesuai kebutuhan
# ─────────────────────────────────────────────────────────────────────────────
INPUT_CSV       = "output/dosen_dedup.csv"   # hasil dedup_dosen.py
OUTPUT_DIR      = "output"
CHECKPOINT_FILE = f"{OUTPUT_DIR}/checkpoint.json"
OUTPUT_CSV      = f"{OUTPUT_DIR}/papers_all.csv"
OUTPUT_JSON     = f"{OUTPUT_DIR}/papers_all.json"
NO_PROFILE_FILE = f"{OUTPUT_DIR}/no_profile.txt"

# Delay antar request (detik) — lebih lama = lebih aman dari block
DELAY_MIN       = 30   # minimum delay antar aksi (dinaikkan untuk hindari block)
DELAY_MAX       = 45   # maximum delay antar aksi
DELAY_PAPER_MIN = 30    # minimum delay antar paper detail
DELAY_PAPER_MAX = 45   # maximum delay antar paper detail

# Timeout tunggu element muncul (detik)
PAGE_TIMEOUT    = 15

# Scholar URL
SCHOLAR_SEARCH  = "https://scholar.google.com/scholar?hl=id&as_sdt=0%2C5&q={query}&btnG="
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{OUTPUT_DIR}/scraper.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
# UTILITAS
# ═════════════════════════════════════════════════════════════════════════════

def sleep_random(min_s=DELAY_MIN, max_s=DELAY_MAX):
    """Tidur sejumlah detik acak supaya tidak ketahuan bot."""
    t = random.uniform(min_s, max_s)
    time.sleep(t)


def load_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_jurusan_list(dosen: dict) -> list[str]:
    """Kembalikan jurusan sebagai list (split ' | ')."""
    return [j.strip() for j in dosen.get("jurusan", "").split(" | ") if j.strip()]


def dosen_in_jurusan(all_dosen: list[dict], target: str) -> list[dict]:
    """Filter dosen yang mengajar di jurusan tertentu (multi-jurusan aware)."""
    return [d for d in all_dosen if target in get_jurusan_list(d)]


def all_jurusans(all_dosen: list[dict]) -> list[str]:
    """Kembalikan semua jurusan unik dari seluruh dosen, sorted."""
    jurusans = set()
    for d in all_dosen:
        jurusans.update(get_jurusan_list(d))
    return sorted(jurusans)


def load_checkpoint() -> dict:
    """Muat checkpoint dari file, atau buat baru kalau belum ada."""
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"done": [], "no_profile": [], "last_updated": None}


def save_checkpoint(cp: dict):
    cp["last_updated"] = datetime.now().isoformat()
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(cp, f, ensure_ascii=False, indent=2)


def checkpoint_key(dosen: dict) -> str:
    """Key unik per dosen di checkpoint — pakai nama_dosen saja (sudah unik di dedup)."""
    return dosen["nama_dosen"].strip()


def append_papers_to_csv(papers: list[dict]):
    """Tambahkan rows ke CSV output (buat header kalau file belum ada)."""
    if not papers:
        return
    fieldnames = [
        "jurusan", "nama_dosen", "posisi",
        "judul", "pengarang", "tanggal_terbit",
        "jurnal", "jilid", "terbitan",
        "deskripsi", "total_kutipan",
        "scholar_profile_url", "paper_url",
        "scraped_at",
    ]
    file_exists = os.path.exists(OUTPUT_CSV)
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerows(papers)


def append_papers_to_json(papers: list[dict]):
    """Tambahkan papers ke JSON output (load-append-save)."""
    if not papers:
        return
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


def log_no_profile(nama: str, jurusan: str, reason: str = ""):
    with open(NO_PROFILE_FILE, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} | {jurusan} | {nama} | {reason}\n")


# ═════════════════════════════════════════════════════════════════════════════
# DRIVER
# ═════════════════════════════════════════════════════════════════════════════

def create_driver() -> uc.Chrome:
    """Buat Chrome driver undetected (mirip manusia buka browser)."""
    options = uc.ChromeOptions()
    # Hilangkan baris di bawah kalau mau lihat browsernya (non-headless)
    # options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1280,900")
    options.add_argument("--lang=id-ID")
    # User agent yang wajar
    options.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
    driver = uc.Chrome(options=options, use_subprocess=True)
    driver.set_page_load_timeout(30)
    return driver


# ═════════════════════════════════════════════════════════════════════════════
# LOGIKA SCRAPING
# ═════════════════════════════════════════════════════════════════════════════

def normalize_name(name: str) -> list[str]:
    """
    Ubah nama jadi list token huruf kecil tanpa aksen/diakritik.
    Contoh: "Willy Husada"  → ["willy", "husada"]
            "GS Budi"       → ["gs", "budi"]
    """
    normalized = unicodedata.normalize("NFD", name)
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    return normalized.lower().split()


def is_name_match(nama_csv: str, nama_profile: str, threshold: float = 0.4) -> bool:
    """
    Cek apakah nama di Google Scholar profile cocok dengan nama dosen di CSV.

    Mendukung berbagai format penulisan nama di Scholar:
    - Full name  : "Willy Husada"
    - Inisial    : "W Husada", "B Lumantarna"
    - Multi-init : "GS Budi" (Gogot Setyo Budi), "AMJ Reynaldo"
    - Nama panjang disingkat: "A Tjahyana" (Angela Jasmine Tanya Tjahyana)

    Aturan:
    1. Nama 1 token CSV → exact match wajib (cegah "Andi" → "Andi Gunawan")
    2. Nama 2 token CSV → kedua token harus match (langsung atau via inisial)
    3. Nama 3+ token CSV → ≥40% token match + token terakhir (surname) harus match
    """
    if not nama_profile:
        return False

    toks_csv = normalize_name(nama_csv)
    toks_profile = normalize_name(nama_profile)
    set_csv = set(toks_csv)

    # Nama 1 token → exact
    if len(toks_csv) == 1:
        return set_csv == set(toks_profile)

    # Expand multi-char initials di profile: "gs" → ["g","s"], "amj" → ["a","m","j"]
    # Heuristik: token 2–3 char di PROFILE yang tidak ada di set_csv
    # kemungkinan inisial gabung (bukan kata nyata seperti "roy", "njo")
    # Catatan: expand hanya dilakukan pada token PROFILE, bukan token CSV,
    # supaya kata pendek nyata di CSV (misal "Ong", "Njo") tidak salah diexpand.
    expanded_profile = []
    for tok in toks_profile:
        if 2 <= len(tok) <= 4 and tok not in set_csv:
            # Cek apakah semua huruf bisa jadi inisial token CSV
            # (setiap huruf harus cocok dengan huruf pertama setidaknya satu token CSV)
            csv_initials = {t[0] for t in toks_csv}
            if all(ch in csv_initials for ch in tok):
                expanded_profile.extend(list(tok))   # "gs" → ["g", "s"]
            else:
                expanded_profile.append(tok)          # "roy" tetap "roy"
        else:
            expanded_profile.append(tok)
    set_profile_exp = set(expanded_profile)

    def token_matched(tc: str) -> bool:
        """Token CSV dianggap match jika: (a) ada langsung di profile,
        atau (b) ada inisial 1-huruf di profile yang = huruf pertama token."""
        return tc in set_profile_exp or tc[0] in set_profile_exp

    matched = [tc for tc in toks_csv if token_matched(tc)]
    ratio = len(matched) / len(toks_csv)

    # Nama 2 token → keduanya harus match
    if len(toks_csv) == 2:
        return len(matched) == 2

    # Nama 3+ token → ratio + surname (token terakhir) harus match
    surname_ok = token_matched(toks_csv[-1])
    return ratio >= threshold and surname_ok


def find_profile_url(driver: uc.Chrome, nama_dosen: str, nama_variants: str = "") -> tuple[str | None, str]:
    """
    Cari profile Google Scholar seorang dosen.
    Coba nama utama dulu, kalau tidak ketemu coba semua varian nama (fallback).

    Return:
        (profile_url, reason)
    """
    # Susun daftar nama yang akan dicoba: nama utama + variants unik
    names_to_try = [nama_dosen]
    if nama_variants:
        for v in nama_variants.split(" | "):
            v = v.strip()
            if v and v != nama_dosen and v not in names_to_try:
                names_to_try.append(v)

    for attempt, nama in enumerate(names_to_try, 1):
        if attempt > 1:
            log.info(f"  [Fallback {attempt-1}] Mencoba nama variant: '{nama}'")
            sleep_random(2, 4)

        query = f"{nama} petra"
        url = SCHOLAR_SEARCH.format(query=query.replace(" ", "+"))
        log.info(f"  Searching: {url}")
        driver.get(url)
        sleep_random(2, 4)

        # Deteksi CAPTCHA
        if "captcha" in driver.current_url.lower() or "sorry" in driver.current_url.lower():
            log.warning("  ⚠ CAPTCHA terdeteksi! Tunggu beberapa menit lalu jalankan ulang.")
            time.sleep(60)
            return None, "CAPTCHA terdeteksi"

        # Cari kandidat profile card
        try:
            profile_cards = driver.find_elements(
                By.CSS_SELECTOR, "h4.gs_rt2 a[href*='/citations?user=']"
            )
            if not profile_cards:
                profile_cards = driver.find_elements(
                    By.CSS_SELECTOR, 'a[href*="/citations?user="]'
                )
                profile_cards = [
                    el for el in profile_cards
                    if "view_op" not in (el.get_attribute("href") or "")
                    and "oi=ao" not in (el.get_attribute("href") or "")
                ]

            if not profile_cards:
                log.info(f"  Tidak ada profile card untuk: '{nama}'")
                continue  # coba variant berikutnya

            # Validasi nama untuk tiap kandidat
            for card in profile_cards:
                href = card.get_attribute("href") or ""
                nama_di_profile = card.text.strip()
                if not nama_di_profile:
                    try:
                        nama_di_profile = card.find_element(
                            By.XPATH, "ancestor::h4"
                        ).text.strip()
                    except Exception:
                        nama_di_profile = ""

                log.info(f"  Kandidat: '{nama_di_profile}' → {href[:60]}...")

                # Cek cocok dengan nama yang dicari (bukan nama_dosen utama,
                # tapi nama yang sedang dicoba di iterasi ini)
                if is_name_match(nama, nama_di_profile):
                    log.info(f"  ✓ Profile valid: '{nama_di_profile}' cocok dengan '{nama}'")
                    return href, ""
                else:
                    log.info(f"  ✗ Nama tidak cocok: query='{nama}' vs profile='{nama_di_profile}'")

        except Exception as e:
            log.warning(f"  Error saat cari profile untuk '{nama}': {e}")
            continue

    # Semua nama sudah dicoba, tidak ada yang cocok
    tried = " | ".join(names_to_try)
    return None, f"Tidak ditemukan setelah mencoba: {tried}"


def get_all_paper_urls(driver: uc.Chrome, profile_url: str) -> list[str]:
    """
    Buka profile dosen dan kumpulkan semua URL paper.
    Klik tombol 'Tampilkan lebih banyak' sampai habis.
    """
    # Pastikan URL profile menampilkan daftar artikel (list_works)
    if "view_op=list_works" not in profile_url:
        if "?" in profile_url:
            profile_url += "&view_op=list_works&sortby=pubdate"
        else:
            profile_url += "?view_op=list_works&sortby=pubdate"

    log.info(f"  Membuka profile: {profile_url}")
    driver.get(profile_url)
    sleep_random(3, 5)

    # Klik 'Tampilkan lebih banyak' sampai tidak ada lagi
    while True:
        try:
            show_more = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable(
                    (By.ID, "gsc_bpf_more")
                )
            )
            if show_more.is_enabled():
                driver.execute_script("arguments[0].click();", show_more)
                sleep_random(2, 4)
            else:
                break
        except TimeoutException:
            break
        except Exception as e:
            log.warning(f"  Error klik show more: {e}")
            break

    # Kumpulkan semua link paper
    paper_links = driver.find_elements(
        By.CSS_SELECTOR, "td.gsc_a_t a.gsc_a_at"
    )
    urls = []
    for lnk in paper_links:
        href = lnk.get_attribute("href")
        if href:
            # Ubah ke URL lengkap kalau relatif
            if href.startswith("/"):
                href = "https://scholar.google.com" + href
            urls.append(href)

    log.info(f"  Total paper ditemukan: {len(urls)}")
    return urls


def scrape_paper_detail(
    driver: uc.Chrome,
    paper_url: str,
    dosen_info: dict,
    profile_url: str,
) -> dict | None:
    """
    Buka halaman detail paper dan ambil semua field yang dibutuhkan.
    Kembalikan dict paper atau None kalau gagal.
    """
    try:
        driver.get(paper_url)
        sleep_random(DELAY_PAPER_MIN, DELAY_PAPER_MAX)

        result = {
            "jurusan":            dosen_info.get("jurusan", ""),   # multi-jurusan: "A | B | C"
            "nama_dosen":         dosen_info["nama_dosen"],
            "posisi":             dosen_info.get("posisi", ""),
            "judul":              "",
            "pengarang":          "",
            "tanggal_terbit":     "",
            "jurnal":             "",
            "jilid":              "",
            "terbitan":           "",
            "deskripsi":          "",
            "total_kutipan":      "",
            "scholar_profile_url": profile_url,
            "paper_url":          paper_url,
            "scraped_at":         datetime.now().isoformat(),
        }

        # Judul
        try:
            result["judul"] = driver.find_element(
                By.ID, "gsc_oci_title"
            ).text.strip()
        except NoSuchElementException:
            pass

        # Field-field tabel (Pengarang, Tanggal terbit, Jurnal, Jilid, Terbitan)
        field_map = {
            "Pengarang":      "pengarang",
            "Penulis":        "pengarang",       # alias
            "Authors":        "pengarang",
            "Tanggal terbit": "tanggal_terbit",
            "Publication date": "tanggal_terbit",
            "Jurnal":         "jurnal",
            "Journal":        "jurnal",
            "Jilid":          "jilid",
            "Volume":         "jilid",
            "Terbitan":       "terbitan",
            "Issue":          "terbitan",
            "Nomor":          "terbitan",
        }
        try:
            rows = driver.find_elements(By.CSS_SELECTOR, "#gsc_oci_table .gs_scl")
            for row in rows:
                try:
                    label = row.find_element(
                        By.CSS_SELECTOR, ".gsc_oci_field"
                    ).text.strip()
                    value = row.find_element(
                        By.CSS_SELECTOR, ".gsc_oci_value"
                    ).text.strip()
                    key = field_map.get(label)
                    if key:
                        result[key] = value
                except NoSuchElementException:
                    continue
        except NoSuchElementException:
            pass

        # Deskripsi / abstrak
        try:
            result["deskripsi"] = driver.find_element(
                By.ID, "gsc_oci_descr"
            ).text.strip()
        except NoSuchElementException:
            pass

        # Total kutipan
        try:
            citation_el = driver.find_element(
                By.CSS_SELECTOR, "#gsc_oci_graph_stats a"
            )
            result["total_kutipan"] = citation_el.text.strip()
        except NoSuchElementException:
            # Coba alternatif
            try:
                citation_el = driver.find_element(
                    By.CSS_SELECTOR, ".gsc_oci_g_al"
                )
                result["total_kutipan"] = citation_el.text.strip()
            except NoSuchElementException:
                result["total_kutipan"] = "0"

        return result

    except WebDriverException as e:
        log.warning(f"  WebDriverException saat scrape paper: {e}")
        return None
    except Exception as e:
        log.warning(f"  Error scrape paper {paper_url}: {e}")
        return None


def process_dosen(driver: uc.Chrome, dosen: dict) -> list[dict]:
    """
    Proses satu dosen: cari profile → kumpulkan paper → scrape detail tiap paper.
    Kembalikan list paper hasil scraping.
    """
    nama = dosen["nama_dosen"]
    jurusan_str = dosen.get("jurusan", "")   # bisa multi: "Civil Engineering | Master's ..."
    nama_variants = dosen.get("nama_variants", "")
    log.info(f"▶ Processing: {nama}")
    log.info(f"  Jurusan  : {jurusan_str}")
    if nama_variants and nama_variants != nama:
        log.info(f"  Variants : {nama_variants}")

    papers = []

    # Step 1: Cari profile URL (dengan validasi nama + fallback variants)
    profile_url, reason = find_profile_url(driver, nama, nama_variants)
    if not profile_url:
        log_no_profile(nama, jurusan_str, reason or "Profile tidak ditemukan")
        return []

    # Step 2: Kumpulkan semua URL paper dari profile
    sleep_random(2, 4)
    paper_urls = get_all_paper_urls(driver, profile_url)
    if not paper_urls:
        log.info(f"  Tidak ada paper di profile: {nama}")
        return []

    # Step 3: Scrape detail tiap paper
    for i, paper_url in enumerate(paper_urls, 1):
        log.info(f"  Paper {i}/{len(paper_urls)}: {paper_url[:80]}...")
        detail = scrape_paper_detail(driver, paper_url, dosen, profile_url)
        if detail:
            papers.append(detail)
            log.info(f"    ✓ {detail['judul'][:60]}...")
        else:
            log.warning(f"    ✗ Gagal scrape paper ini")
        sleep_random(DELAY_PAPER_MIN, DELAY_PAPER_MAX)

    log.info(f"  Selesai: {len(papers)} paper dari {nama}")
    return papers


# ═════════════════════════════════════════════════════════════════════════════
# SKENARIO
# ═════════════════════════════════════════════════════════════════════════════

def run_skenario_1(all_dosen: list[dict], limit: int = 10):
    """
    SKENARIO 1 — Test Mode
    Scrape N dosen pertama dari CSV (untuk validasi script).
    TIDAK menggunakan checkpoint (selalu mulai dari awal).
    """
    log.info(f"═══ SKENARIO 1: Test Mode (limit={limit} dosen) ═══")
    target = all_dosen[:limit]
    driver = create_driver()
    all_papers = []
    try:
        for dosen in target:
            papers = process_dosen(driver, dosen)
            all_papers.extend(papers)
            append_papers_to_csv(papers)
            append_papers_to_json(papers)
            sleep_random()
    except KeyboardInterrupt:
        log.info("Dihentikan manual (Ctrl+C). Progress TIDAK disimpan di skenario 1.")
    finally:
        driver.quit()
    log.info(f"Skenario 1 selesai. Total paper: {len(all_papers)}")


def run_skenario_2(all_dosen: list[dict], target_jurusan: str | None = None):
    """
    SKENARIO 2 — Batch per Jurusan
    Scrape per jurusan dengan checkpoint otomatis.
    - Kalau target_jurusan diisi → hanya scrape dosen di jurusan itu.
    - Kalau kosong → scrape semua jurusan satu per satu.
    Satu dosen bisa mengajar di banyak jurusan — tetap hanya di-scrape sekali
    (dicek via checkpoint key = nama_dosen).
    """
    log.info(f"═══ SKENARIO 2: Batch per Jurusan ═══")
    cp = load_checkpoint()

    jurusans = [target_jurusan] if target_jurusan else all_jurusans(all_dosen)

    driver = create_driver()
    try:
        for jurusan in jurusans:
            target_list = dosen_in_jurusan(all_dosen, jurusan)
            log.info(f"\n┌── Jurusan: {jurusan} ({len(target_list)} dosen)")

            for dosen in target_list:
                key = checkpoint_key(dosen)

                if key in cp["done"]:
                    log.info(f"  [SKIP] {dosen['nama_dosen']} sudah selesai")
                    continue

                papers = process_dosen(driver, dosen)
                append_papers_to_csv(papers)
                append_papers_to_json(papers)

                cp["done"].append(key)
                if not papers:
                    cp["no_profile"].append(key)
                save_checkpoint(cp)

                sleep_random()

            log.info(f"└── Selesai jurusan: {jurusan}")

    except KeyboardInterrupt:
        log.info("\n⚠  Dihentikan manual. Progress tersimpan di checkpoint.")
        log.info("   Jalankan perintah yang sama untuk melanjutkan.")
    finally:
        driver.quit()

    log.info("Skenario 2 selesai.")


def run_skenario_3(all_dosen: list[dict]):
    """
    SKENARIO 3 — Full Mode (semua 352 dosen sekaligus)
    Sama seperti skenario 2 tapi tanpa grouping per jurusan.
    Kalau dihentikan, tinggal jalankan lagi → lanjut dari yang belum selesai.
    """
    log.info(f"═══ SKENARIO 3: Full Mode ({len(all_dosen)} dosen) ═══")
    cp = load_checkpoint()

    driver = create_driver()
    try:
        for i, dosen in enumerate(all_dosen, 1):
            key = checkpoint_key(dosen)

            if key in cp["done"]:
                log.info(f"[{i}/{len(all_dosen)}] SKIP: {dosen['nama_dosen']}")
                continue

            log.info(f"[{i}/{len(all_dosen)}]")
            papers = process_dosen(driver, dosen)
            append_papers_to_csv(papers)
            append_papers_to_json(papers)

            cp["done"].append(key)
            if not papers:
                cp["no_profile"].append(key)
            save_checkpoint(cp)

            sleep_random()

    except KeyboardInterrupt:
        log.info("\n⚠  Dihentikan manual. Progress tersimpan di checkpoint.")
        log.info("   Jalankan `python scholar_scraper.py --skenario 3` untuk melanjutkan.")
    finally:
        driver.quit()

    log.info("Skenario 3 selesai.")


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def main():
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    parser = argparse.ArgumentParser(description="Google Scholar Scraper - Dosen Petra")
    parser.add_argument(
        "--skenario", type=int, choices=[1, 2, 3], required=True,
        help="1=Test, 2=Batch per jurusan, 3=Full semua dosen"
    )
    parser.add_argument(
        "--limit", type=int, default=10,
        help="(Skenario 1) Jumlah dosen yang di-scrape. Default: 10"
    )
    parser.add_argument(
        "--jurusan", type=str, default=None,
        help='(Skenario 2) Nama jurusan spesifik. Contoh: "Civil Engineering"'
    )
    parser.add_argument(
        "--reset-checkpoint", action="store_true",
        help="Hapus checkpoint dan mulai dari awal"
    )
    args = parser.parse_args()

    # Reset checkpoint kalau diminta
    if args.reset_checkpoint and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        log.info("Checkpoint dihapus. Mulai dari awal.")

    all_dosen = load_csv(INPUT_CSV)
    log.info(f"Total dosen di CSV: {len(all_dosen)}")

    if args.skenario == 1:
        run_skenario_1(all_dosen, limit=args.limit)
    elif args.skenario == 2:
        run_skenario_2(all_dosen, target_jurusan=args.jurusan)
    elif args.skenario == 3:
        run_skenario_3(all_dosen)


if __name__ == "__main__":
    main()