"""
app/keunikan/susun_profil_pui.py

Menyusun profil bidang fokus 85 PUI-PT (bahasa Inggris) dengan Gemini, untuk saringan keunikan
(subbab 3.4.7): profil PUI nanti di-embed SPECTER2 dan dibandingkan ke centroid topik UKP.

Input : data/pui/input_gemini_pui.csv          (daftar sumber per PUI)
        data/pui/sumber_pdf/NNN_*.pdf | .txt     (sumber yang disimpan/disalin manual)
Output: data/pui/sumber_teks/NNN.txt            (teks mentah yang dikirim ke Gemini = jejak audit)
        data/pui/sumber_teks/NNN.meta.json       (status tiap sumber: ok / gagal / tipis)
        data/pui/output_gemini/NNN.json          (jawaban mentah + hasil parse Gemini)
        data/pui/profil_gemini.csv               (rekap 85 baris, siap di-embed)

ALUR PER BARIS
  1. AMBIL  : unduh semua sumber_url (HTML -> teks utama; PDF -> teks) + baca file lokal kalau kolom
              file_lokal terisi: semua file di sumber_pdf/ yang namanya diawali nomor PUI ('07_', '007_')
              (.pdf -> halaman_pdf saja, kosong = semua; .txt -> seluruh isi).
              url_asal_pdf & url_konfirmasi TIDAK diunduh.
  2. GEMINI : kirim teks + instruksi_khusus + catatan dengan prompt baku (temperature 0, output JSON).
  3. CEK    : (a) tiap frasa 'bukti' dicari di teks sumber (cek halusinasi otomatis),
              (b) panjang bidang_fokus_en 60-120 kata, (c) cukup_informasi.
  teks_embedding_en = nama_en + ". " + bidang_fokus_en (dihitung di sini, bukan oleh Gemini).

MODE
  "ambil"  : hanya langkah 1 (cek dulu sumber mana yang gagal/tipis, tanpa memakai kuota API)
  "gemini" : hanya langkah 2-3 (memakai teks yang sudah ada di sumber_teks/)
  "semua"  : 1 lalu 2-3
  HANYA_NO = [33, 47, 62] -> uji beberapa baris dulu; [] = semua baris.

RESUME
  - Langkah 1: sumber tidak diunduh ulang kalau daftar sumbernya (sumber_url, file_lokal, halaman_pdf)
    tidak berubah. Paksa unduh ulang: UNDUH_ULANG = True, atau hapus sumber_teks/NNN.*.
  - Langkah 2: baris tidak dikirim ulang kalau teks sumber, instruksi, catatan, prompt, dan model sama
    (dicek via hash) dan hasil sebelumnya sukses.

API KEY: sama dengan translate.py -> GEMINI_API_KEY, GEMINI_API_KEY_2, ... di .env (rotasi saat 429).
"""

import hashlib
import io
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

# ─────────────────────────────────────────────
# PENGATURAN
# ─────────────────────────────────────────────
MODE = "semua"                # "ambil" | "gemini" | "semua"
HANYA_NO: list[int] = [10]      # mis. [33, 47, 62] untuk uji coba; [] = semua
UNDUH_ULANG = False

MODEL_NAME = "gemini-3.5-flash-lite"
THINKING_LEVEL = "medium"     # None = tanpa thinking_config
TEMPERATURE = 0.0
SLEEP_BETWEEN_CALLS = 4.5
TIMEOUT_UNDUH = 40            # detik per URL
JEDA_UNDUH = 1.5              # detik antar-URL (sopan ke server kampus)
MIN_KATA_SUMBER = 100         # teks sumber < ini -> status 'tipis'
MAKS_KARAKTER_SUMBER = 60000  # batas teks per PUI yang dikirim ke Gemini
IZINKAN_SSL_TIDAK_VALID = False  # beberapa situs kampus sertifikatnya salah; True hanya kalau perlu,
                                 # dan baris itu ditandai di meta (ssl_tidak_diverifikasi)

TUNGGU_LIMIT_MENIT = 65
MAKS_PUTARAN_LIMIT = 5
MAKS_SIBUK = 4
VERSI_PROMPT = "v2-2026-11-08"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
load_dotenv(dotenv_path=BASE_DIR / ".env")

PUI_DIR = BASE_DIR / "data" / "pui"
INPUT_CSV = PUI_DIR / "input_gemini_pui.csv"
PDF_DIR = PUI_DIR / "sumber_pdf"
TEKS_DIR = PUI_DIR / "sumber_teks"
OUT_DIR = PUI_DIR / "output_gemini"
REKAP_CSV = PUI_DIR / "profil_gemini.csv"

SYSTEM_PROMPT = ("You extract research-focus profiles of Indonesian university centers of excellence from "
                 "source text. You never add information that is not in the source text. "
                 "You reply with JSON only.")

PROMPT_TEMPLATE = """Anda mengekstrak profil bidang riset sebuah Pusat Unggulan Iptek Perguruan Tinggi (PUI-PT) di Indonesia dari teks sumber yang diberikan.

PUI: {nama_pui}
Perguruan tinggi: {perguruan_tinggi}
Instruksi khusus: {instruksi_khusus}
Catatan sumber: {catatan}

ATURAN
1. Gunakan HANYA informasi dari TEKS SUMBER di bawah. Jangan menambah dari pengetahuan Anda sendiri.
2. Ambil hanya bidang riset, topik, objek kajian, metode, dan produk riset.
3. ABAIKAN: visi-misi yang hanya berisi pernyataan umum (jika misi menyebut bidang/topik riset, gunakan isinya), alamat/kontak, struktur organisasi, rencana kelembagaan, SDM, anggaran, komersialisasi/pemasaran, indikator kinerja (publikasi, paten/HKI, kerja sama, reputasi, peringkat, target luaran), fasilitas kelembagaan (teaching industry, science techno park, inkubator), daftar pustaka, CV, ucapan terima kasih, menu/navigasi situs.
4. Jika teks tidak memuat informasi bidang riset yang cukup, isi "cukup_informasi": false dan kosongkan bidang_fokus_en serta kata_kunci_en.
5. bidang_fokus_en: satu paragraf bahasa Inggris, 60-120 kata, gaya abstrak ilmiah, parafrase (bukan salinan).
6. kata_kunci_en: 5-8 istilah bahasa Inggris dipisah titik koma, semuanya harus muncul (atau padanan langsungnya) di teks sumber.
7. bukti: 2-4 potongan frasa pendek (maks. 15 kata) yang DISALIN PERSIS dari teks sumber (bahasa aslinya) dan mendukung bidang_fokus_en.
8. Terjemahkan istilah sesuai konteks (mis. "pemetaan jalan" dalam konteks pengelolaan teknologi = "technology roadmapping").
9. Tulis bidang_fokus_en langsung tentang bidang risetnya, seperti abstrak. JANGAN membuka dengan atau menyebut "This center/The research center ...", nama perguruan tinggi, atau nama kota, kecuali lokasi itu sendiri objek kajian (mis. lahan gambut Riau).

Balas HANYA dengan JSON:
{{"nama_en": "...", "bidang_fokus_en": "...", "kata_kunci_en": "a; b; c", "cukup_informasi": true, "bukti": ["...", "..."]}}

TEKS SUMBER:
{teks_sumber}"""


# ─────────────────────────────────────────────
# 0. API KEY + PEMANGGILAN GEMINI (logika sama dengan translate.py)
# ─────────────────────────────────────────────
class SemuaKeyHabis(Exception):
    pass


class ServerSibuk(Exception):
    pass


def _nomor_key(nama: str) -> int:
    m = re.search(r"_(\d+)$", nama)
    return int(m.group(1)) if m else 1


class KeyPool:
    def __init__(self):
        from google import genai  # impor di sini supaya MODE "ambil" tidak butuh google-genai
        self._genai = genai
        found = {}
        for nama, nilai in os.environ.items():
            if re.fullmatch(r"GEMINI_API_KEY(_\d+)?", nama, flags=re.I) and nilai.strip():
                v = nilai.strip()
                if v not in found.values():
                    found[nama.upper()] = v
        if not found:
            raise SystemExit(f"Tidak ada GEMINI_API_KEY di terminal maupun {BASE_DIR / '.env'}")
        self.keys = sorted(found.items(), key=lambda kv: _nomor_key(kv[0]))
        self.i = 0
        self.limit_menit, self.limit_hari, self.rusak = set(), set(), set()
        self._clients = {}
        print("API key terbaca: " + ", ".join(f"{n} ({v[:4]}...{v[-2:]})" for n, v in self.keys))

    @property
    def nama(self):
        return self.keys[self.i][0]

    def client(self):
        if self.i not in self._clients:
            self._clients[self.i] = self._genai.Client(api_key=self.keys[self.i][1])
        return self._clients[self.i]

    def _tersedia(self, j):
        return j not in self.limit_menit and j not in self.limit_hari and j not in self.rusak

    def tandai_dan_ganti(self, jenis: str) -> bool:
        {"menit": self.limit_menit, "hari": self.limit_hari, "rusak": self.rusak}[jenis].add(self.i)
        for step in range(1, len(self.keys) + 1):
            j = (self.i + step) % len(self.keys)
            if self._tersedia(j):
                print(f"  [key] {self.keys[self.i][0]} kena limit/{jenis} -> pindah ke {self.keys[j][0]}")
                self.i = j
                return True
        return False

    def reset_limit_menit(self) -> bool:
        self.limit_menit.clear()
        for j in range(len(self.keys)):
            if self._tersedia(j):
                self.i = j
                return True
        return False


def _is_rate_limit(es):
    return "429" in es or "RESOURCE_EXHAUSTED" in es or "quota" in es.lower() or "rate limit" in es.lower()


def _is_daily(es):
    es_l = es.lower()
    return "perday" in es_l or "per day" in es_l or "per_day" in es_l or "daily" in es_l


def _is_server_busy(es):
    es_l = es.lower()
    return any(k in es for k in ("503", "500", "UNAVAILABLE", "INTERNAL", "DEADLINE")) \
        or "overloaded" in es_l or "high demand" in es_l


def _is_bad_key(es):
    return "API_KEY_INVALID" in es or "API key not valid" in es or "PERMISSION_DENIED" in es


def panggil_gemini(pool: KeyPool, contents: str):
    """Return teks jawaban (JSON string) atau None kalau error lain."""
    global THINKING_LEVEL
    from google.genai import types
    putaran, sibuk, error_lain = 0, 0, 0
    while True:
        cfg = dict(system_instruction=SYSTEM_PROMPT, temperature=TEMPERATURE,
                   response_mime_type="application/json")
        if THINKING_LEVEL:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=THINKING_LEVEL)
        try:
            resp = pool.client().models.generate_content(
                model=MODEL_NAME, contents=contents, config=types.GenerateContentConfig(**cfg))
            return (resp.text or "").strip() or None
        except Exception as e:  # noqa: BLE001
            es = str(e)
            if _is_rate_limit(es):
                if pool.tandai_dan_ganti("hari" if _is_daily(es) else "menit"):
                    continue
                putaran += 1
                if putaran > MAKS_PUTARAN_LIMIT or not pool.reset_limit_menit():
                    raise SemuaKeyHabis(es[:200])
                print(f"  [key] semua key kena limit -> tunggu {TUNGGU_LIMIT_MENIT} dtk (putaran {putaran})")
                time.sleep(TUNGGU_LIMIT_MENIT)
                continue
            if _is_bad_key(es):
                print(f"  [key] {pool.nama} tidak valid/ditolak -> dilewati")
                if pool.tandai_dan_ganti("rusak"):
                    continue
                raise SemuaKeyHabis("semua key tidak valid")
            if _is_server_busy(es):
                sibuk += 1
                if sibuk > MAKS_SIBUK:
                    raise ServerSibuk(es[:200])
                jeda = min(30 * (2 ** (sibuk - 1)), 240)
                print(f"  [x] server sibuk -> tunggu {jeda} dtk")
                time.sleep(jeda)
                continue
            if "thinking" in es.lower() and THINKING_LEVEL:
                print("  [!] model menolak thinking_config -> dimatikan")
                THINKING_LEVEL = None
                continue
            error_lain += 1
            print(f"  [x] Error: {es[:150]}")
            if error_lain >= 2:
                return None
            time.sleep(5)


# ─────────────────────────────────────────────
# 1. AMBIL TEKS SUMBER
# ─────────────────────────────────────────────
def pisah(s: str) -> list[str]:
    return [x.strip() for x in str(s or "").split(";") if x.strip()]


def jumlah_kata(t: str) -> int:
    return len(re.findall(r"\w+", t or ""))


def rapikan(t: str) -> str:
    t = re.sub(r"[ \t ]+", " ", t or "")
    t = re.sub(r"\n\s*\n\s*\n+", "\n\n", t)
    return t.strip()


def parse_halaman(spec: str, n_hal: int) -> list[int]:
    """'2-3; 18-19' -> [1, 2, 17, 18] (indeks 0). Kosong -> semua halaman."""
    if not str(spec).strip():
        return list(range(n_hal))
    hasil = []
    for bag in re.split(r"[;,]", str(spec)):
        bag = bag.strip()
        if not bag:
            continue
        a, _, b = bag.partition("-")
        a, b = int(a), int(b or a)
        hasil.extend(i - 1 for i in range(a, b + 1) if 1 <= i <= n_hal)
    return hasil


def teks_dari_pdf(data: bytes, spec_halaman: str = "") -> str:
    from pypdf import PdfReader
    r = PdfReader(io.BytesIO(data))
    idx = parse_halaman(spec_halaman, len(r.pages))
    return rapikan("\n\n".join((r.pages[i].extract_text() or "") for i in idx))


def teks_dari_html(html: str, url: str) -> str:
    try:
        import trafilatura
        t = trafilatura.extract(html, url=url, include_comments=False, include_tables=True, favor_recall=True)
        if t and jumlah_kata(t) >= 30:
            return rapikan(t)
    except ImportError:
        pass
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form", "svg"]):
        tag.decompose()
    return rapikan(soup.get_text("\n"))


def baca_txt(path: Path) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return rapikan(path.read_text(encoding=enc))
        except UnicodeDecodeError:
            continue
    return ""


def unduh(url: str) -> tuple[str, dict]:
    info = {"sumber": url, "jenis": "url"}
    url_get = url.split("#")[0]
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "id,en;q=0.8"}
    try:
        try:
            r = requests.get(url_get, headers=headers, timeout=TIMEOUT_UNDUH)
        except requests.exceptions.SSLError:
            if not IZINKAN_SSL_TIDAK_VALID:
                raise
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
            r = requests.get(url_get, headers=headers, timeout=TIMEOUT_UNDUH, verify=False)
            info["ssl_tidak_diverifikasi"] = True
        info["http"] = r.status_code
        if r.status_code >= 400:
            info["status"] = f"gagal: HTTP {r.status_code}"
            return "", info
        ctype = r.headers.get("Content-Type", "").lower()
        if "pdf" in ctype or url_get.lower().endswith(".pdf") or r.content[:5] == b"%PDF-":
            info["jenis"] = "pdf_online"
            teks = teks_dari_pdf(r.content)
        else:
            r.encoding = r.encoding or r.apparent_encoding
            teks = teks_dari_html(r.text, url_get)
    except Exception as e:  # noqa: BLE001
        info["status"] = f"gagal: {type(e).__name__}: {str(e)[:120]}"
        return "", info
    if re.search(r"lorem ipsum", teks, re.I):
        info["peringatan"] = "mengandung 'lorem ipsum' (halaman template?)"
    n = jumlah_kata(teks)
    info["kata"] = n
    info["status"] = "ok" if n >= MIN_KATA_SUMBER else "tipis"
    return teks, info


def cari_file_lokal(no: int) -> list[str]:
    """File di sumber_pdf/ yang namanya diawali nomor PUI: '07_...', '007_...', '7_...' -> no. 7."""
    hasil = []
    for f in sorted(PDF_DIR.glob("*")):
        m = re.match(r"^0*(\d+)_", f.name)
        if m and int(m.group(1)) == no and f.suffix.lower() in (".pdf", ".txt"):
            hasil.append(str(f))
    return hasil


def baca_lokal(no: int, pola: str, spec_halaman: str) -> list[tuple[str, dict]]:
    files = cari_file_lokal(no)
    if not files:
        return [("", {"sumber": pola, "jenis": "file_lokal", "status": "gagal: file tidak ditemukan"})]
    if len(files) > 1:
        print(f"  [!] no.{no}: {len(files)} file cocok dengan {pola} -> semua dibaca: "
              + ", ".join(Path(f).name for f in files))
    hasil = []
    for f in files:
        p = Path(f)
        info = {"sumber": f"sumber_pdf/{p.name}", "jenis": "file_lokal"}
        try:
            teks = teks_dari_pdf(p.read_bytes(), spec_halaman) if p.suffix.lower() == ".pdf" else baca_txt(p)
        except Exception as e:  # noqa: BLE001
            hasil.append(("", {**info, "status": f"gagal: {type(e).__name__}: {str(e)[:120]}"}))
            continue
        if re.search(r"lorem ipsum", teks, re.I):
            info["peringatan"] = "mengandung 'lorem ipsum' (halaman template?)"
        n = jumlah_kata(teks)
        hasil.append((teks, {**info, "kata": n, "status": "ok" if n >= MIN_KATA_SUMBER else "tipis"}))
    return hasil


def hash_spesifikasi_sumber(row) -> str:
    isi = "\n".join(str(row.get(c, "")) for c in ("sumber_url", "file_lokal", "halaman_pdf"))
    # ikut sertakan waktu ubah file lokal: file txt/pdf diganti -> dibaca ulang
    for f in cari_file_lokal(int(row["no"])) if str(row.get("file_lokal", "")).strip() else []:
        isi += f"\n{Path(f).name}:{os.path.getsize(f)}:{int(os.path.getmtime(f))}"
    return hashlib.md5(isi.encode("utf-8")).hexdigest()


def ambil_sumber(row) -> dict:
    no = int(row["no"])
    f_teks, f_meta = TEKS_DIR / f"{no:03d}.txt", TEKS_DIR / f"{no:03d}.meta.json"
    h = hash_spesifikasi_sumber(row)
    if not UNDUH_ULANG and f_teks.exists() and f_meta.exists():
        meta = json.loads(f_meta.read_text(encoding="utf-8"))
        if meta.get("hash_spesifikasi") == h:
            return meta

    bagian, infos = [], []
    for url in pisah(row.get("sumber_url")):
        teks, info = unduh(url)
        infos.append(info)
        if teks:
            bagian.append(f"=== SUMBER: {url} ===\n{teks}")
        time.sleep(JEDA_UNDUH)
    if str(row.get("file_lokal", "")).strip():
        for teks, info in baca_lokal(no, row["file_lokal"], row.get("halaman_pdf", "")):
            infos.append(info)
            if teks:
                bagian.append(f"=== SUMBER: {info['sumber']} (hal. {row.get('halaman_pdf') or 'semua'}) ===\n{teks}")

    gabung = "\n\n".join(bagian)
    n = jumlah_kata(gabung)
    # Semua sumber gagal (mis. server kampus sedang down) -> JANGAN timpa teks lama yang masih berisi.
    if not n and f_teks.exists() and jumlah_kata(f_teks.read_text(encoding="utf-8")):
        print(f"  [!] no.{no}: semua sumber gagal saat ini -> teks lama dipertahankan, coba lagi nanti")
        meta_lama = json.loads(f_meta.read_text(encoding="utf-8")) if f_meta.exists() else {"no": no, "sumber": []}
        meta_lama["status_akses"] = "gagal saat ini (teks lama dipakai)"
        meta_lama["sumber_gagal_terakhir"] = infos
        return meta_lama
    st = [i["status"] for i in infos]
    if not n:
        status = "gagal semua"
    elif any(s.startswith("gagal") for s in st):
        status = "sebagian gagal"
    elif n < MIN_KATA_SUMBER:
        status = "tipis"
    else:
        status = "ok"
    meta = {"no": no, "hash_spesifikasi": h, "status_akses": status, "kata_total": n,
            "sumber": infos, "waktu_ambil": datetime.now().isoformat(timespec="seconds")}
    TEKS_DIR.mkdir(parents=True, exist_ok=True)
    f_teks.write_text(gabung, encoding="utf-8")
    f_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


# ─────────────────────────────────────────────
# 2-3. GEMINI + CEK
# ─────────────────────────────────────────────
def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(t).lower())).strip()


def cek_bukti(bukti: list, sumber: str) -> tuple[int, int]:
    """Berapa frasa bukti yang benar-benar ada di teks sumber (sama persis setelah normalisasi,
    atau >= 80% kata frasa muncul berurutan dalam satu jendela teks)."""
    s = norm(sumber)
    s_kata = s.split()
    cocok = 0
    for b in bukti or []:
        nb = norm(b)
        if not nb:
            continue
        if nb in s:
            cocok += 1
            continue
        kb = nb.split()
        w = len(kb)
        set_kb = set(kb)
        for i in range(0, max(1, len(s_kata) - w + 1)):
            jendela = set(s_kata[i:i + w + 3])
            if len(set_kb & jendela) / len(set_kb) >= 0.8:
                cocok += 1
                break
    return cocok, len([b for b in bukti or [] if norm(b)])


def parse_json(teks: str):
    if not teks:
        return None
    try:
        return json.loads(teks)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", teks, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def susun_prompt(row, teks_sumber: str) -> str:
    teks = teks_sumber[:MAKS_KARAKTER_SUMBER]
    return PROMPT_TEMPLATE.format(
        nama_pui=row["nama_pui"], perguruan_tinggi=row["perguruan_tinggi"],
        instruksi_khusus=row.get("instruksi_khusus") or "-", catatan=row.get("catatan") or "-",
        teks_sumber=teks)


def hash_input_gemini(prompt: str) -> str:
    return hashlib.md5(f"{VERSI_PROMPT}|{MODEL_NAME}|{SYSTEM_PROMPT}|{prompt}".encode("utf-8")).hexdigest()


def proses_gemini(pool, row, teks_sumber: str) -> dict:
    no = int(row["no"])
    f_out = OUT_DIR / f"{no:03d}.json"
    prompt = susun_prompt(row, teks_sumber)
    h = hash_input_gemini(prompt)
    if f_out.exists():
        lama = json.loads(f_out.read_text(encoding="utf-8"))
        if lama.get("hash_input") == h and lama.get("status_gemini") == "sukses":
            return lama

    hasil = {"no": no, "hash_input": h, "model": MODEL_NAME, "thinking_level": THINKING_LEVEL,
             "versi_prompt": VERSI_PROMPT, "waktu": datetime.now().isoformat(timespec="seconds"),
             "terpotong": len(teks_sumber) > MAKS_KARAKTER_SUMBER}
    jawab = panggil_gemini(pool, prompt)
    hasil["jawaban_mentah"] = jawab
    data = parse_json(jawab)
    if data is None:
        hasil["status_gemini"] = "gagal_parse" if jawab else "gagal_api"
    else:
        hasil["status_gemini"] = "sukses"
        hasil["hasil"] = data
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f_out.write_text(json.dumps(hasil, ensure_ascii=False, indent=1), encoding="utf-8")
    return hasil


def baris_rekap(row, meta: dict, g: dict | None, teks_sumber: str) -> dict:
    r = {"no": int(row["no"]), "nama_pui": row["nama_pui"], "perguruan_tinggi": row["perguruan_tinggi"],
         "tingkat": row.get("tingkat", ""), "status_akses": meta.get("status_akses", ""),
         "kata_sumber": meta.get("kata_total", 0),
         "sumber_gagal": " | ".join(f"{i['sumber']} -> {i['status']}" for i in meta.get("sumber", [])
                                    if i["status"] != "ok"),
         "peringatan_sumber": " | ".join(f"{i['sumber']}: {i['peringatan']}" for i in meta.get("sumber", [])
                                         if i.get("peringatan"))}
    d = (g or {}).get("hasil") or {}
    nama_en = str(d.get("nama_en", "") or "").strip()
    fokus = str(d.get("bidang_fokus_en", "") or "").strip()
    bukti = d.get("bukti") or []
    if isinstance(bukti, str):
        bukti = [bukti]
    cocok, total = cek_bukti(bukti, teks_sumber) if bukti else (0, 0)
    n_kata = jumlah_kata(fokus)
    flag = []
    if g and g.get("status_gemini") == "sukses":
        if d.get("cukup_informasi") is False:
            flag.append("tidak_cukup_informasi")
        if fokus and not 60 <= n_kata <= 120:
            flag.append(f"panjang_{n_kata}_kata")
        if total and cocok < total:
            flag.append(f"bukti_{cocok}/{total}_cocok")
        if total == 0 and fokus:
            flag.append("tanpa_bukti")
        if g.get("terpotong"):
            flag.append("sumber_terpotong")
    r.update({
        "nama_en": nama_en, "bidang_fokus_en": fokus, "kata_kunci_en": d.get("kata_kunci_en", ""),
        "cukup_informasi": d.get("cukup_informasi", ""),
        "teks_embedding_en": f"{nama_en}. {fokus}" if nama_en and fokus else "",
        "bukti": " || ".join(map(str, bukti)), "bukti_cocok": f"{cocok}/{total}" if total else "",
        "kata_bidang_fokus": n_kata if fokus else "",
        "status_gemini": (g or {}).get("status_gemini", "belum"),
        "perlu_dicek": "; ".join(flag),
        "model": (g or {}).get("model", ""), "waktu_gemini": (g or {}).get("waktu", ""),
    })
    return r


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    if not INPUT_CSV.exists():
        raise SystemExit(f"{INPUT_CSV} belum ada.")
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    df["no"] = df["no"].astype(int)
    if df["no"].duplicated().any():
        raise SystemExit("Kolom 'no' duplikat di input.")
    if HANYA_NO:
        df = df[df["no"].isin(HANYA_NO)]
    print(f"MODE {MODE} | {len(df)} PUI | input {INPUT_CSV}")

    # ── Langkah 1 ──
    metas = {}
    if MODE in ("ambil", "semua"):
        for k, (_, row) in enumerate(df.iterrows(), start=1):
            meta = ambil_sumber(row)
            metas[row["no"]] = meta
            tanda = "" if meta["status_akses"] == "ok" else f"  <-- {meta['status_akses']}"
            print(f"[ambil {k}/{len(df)}] no.{row['no']:>2} {meta['kata_total']:>6} kata{tanda}")
        rekap = pd.Series({n: m["status_akses"] for n, m in metas.items()}).value_counts()
        print("\n--- Status akses ---\n" + rekap.to_string())
        bermasalah = [(n, i["sumber"], i["status"]) for n, m in metas.items() for i in m["sumber"]
                      if i["status"] != "ok"]
        if bermasalah:
            print("\nSumber gagal/tipis (simpan manual ke sumber_pdf/NNN_*.txt atau ganti URL):")
            for n, s, st in bermasalah:
                print(f"  no.{n}: {s} -> {st}")
        peringatan = [(n, i["sumber"], i["peringatan"]) for n, m in metas.items() for i in m["sumber"]
                      if i.get("peringatan")]
        for n, s, p in peringatan:
            print(f"  [!] no.{n}: {s} -> {p}")
    else:
        for _, row in df.iterrows():
            f_meta = TEKS_DIR / f"{row['no']:03d}.meta.json"
            if not f_meta.exists():
                raise SystemExit(f"{f_meta} belum ada -> jalankan MODE 'ambil' dulu.")
            metas[row["no"]] = json.loads(f_meta.read_text(encoding="utf-8"))

    # ── Langkah 2-3 ──
    hasil_g = {}
    berhenti = None
    if MODE in ("gemini", "semua"):
        pool = KeyPool()
        try:
            for k, (_, row) in enumerate(df.iterrows(), start=1):
                no = row["no"]
                teks = (TEKS_DIR / f"{no:03d}.txt").read_text(encoding="utf-8")
                if not teks.strip():
                    if not (OUT_DIR / f"{no:03d}.json").exists():   # ada hasil lama -> biarkan rekap memakainya
                        hasil_g[no] = {"status_gemini": "dilewati_tanpa_teks"}
                    print(f"[gemini {k}/{len(df)}] no.{no:>2} dilewati (tidak ada teks sumber)")
                    continue
                f_out = OUT_DIR / f"{no:03d}.json"
                sudah = f_out.exists() and json.loads(f_out.read_text(encoding="utf-8")).get("hash_input") \
                    == hash_input_gemini(susun_prompt(row, teks))
                g = proses_gemini(pool, row, teks)
                hasil_g[no] = g
                print(f"[gemini {k}/{len(df)}] no.{no:>2} {g['status_gemini']}"
                      + (" (cache)" if sudah and g['status_gemini'] == "sukses" else f" | key {pool.nama}"))
                if not sudah:
                    time.sleep(SLEEP_BETWEEN_CALLS)
        except SemuaKeyHabis as e:
            berhenti = f"Semua API key kena limit ({e}). Jalankan ulang setelah kuota pulih."
        except ServerSibuk as e:
            berhenti = f"Server Gemini sibuk terus ({e}). Jalankan ulang beberapa saat lagi."
        except KeyboardInterrupt:
            berhenti = "Dihentikan manual (Ctrl+C)."

    # ── Rekap (selalu ditulis ulang dari semua file yang ada) ──
    semua = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    semua["no"] = semua["no"].astype(int)
    rows = []
    for _, row in semua.iterrows():
        no = row["no"]
        f_meta, f_teks, f_out = TEKS_DIR / f"{no:03d}.meta.json", TEKS_DIR / f"{no:03d}.txt", OUT_DIR / f"{no:03d}.json"
        meta = json.loads(f_meta.read_text(encoding="utf-8")) if f_meta.exists() else {}
        teks = f_teks.read_text(encoding="utf-8") if f_teks.exists() else ""
        g = hasil_g.get(no) or (json.loads(f_out.read_text(encoding="utf-8")) if f_out.exists() else None)
        rows.append(baris_rekap(row, meta, g, teks))
    rk = pd.DataFrame(rows)
    rk.to_csv(REKAP_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {REKAP_CSV}")
    print("\n--- Status Gemini ---\n" + rk["status_gemini"].value_counts().to_string())
    cek = rk[rk["perlu_dicek"] != ""]
    if len(cek):
        print(f"\n--- Perlu dicek manual ({len(cek)} baris) ---")
        for _, r in cek.iterrows():
            print(f"  no.{r['no']:>2}: {r['perlu_dicek']}")
    if berhenti:
        print(f"\n[STOP] {berhenti}\nProgres aman; jalankan ulang untuk melanjutkan.")


if __name__ == "__main__":
    main()