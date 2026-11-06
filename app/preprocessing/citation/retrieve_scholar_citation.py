"""
app/preprocessing/sitasi/ambil_sitasi_scholar.py

Mengambil jumlah sitasi Google Scholar untuk paper di korpus, lewat PROFIL Google Scholar dosen
(bukan mencari judul satu per satu, dan bukan membuka halaman detail tiap paper):
  satu halaman profil (pagesize=100, urut terbaru) sudah memuat judul, penulis, venue, tahun, dan "Cited by".

Tiga tahap (jalankan berurutan):
  1. org    : daftar semua profil Scholar dengan email terverifikasi Petra dari halaman ORGANISASI Petra
              -> dicocokkan ke Dosen.csv pakai dosen_matcher (aturan nama yang sama dgn seluruh pipeline)
              -> data/sitasi/scholar_penulis.csv  (+ dosen_tanpa_scholar.csv)
  2. profil : ambil halaman profil tiap dosen yang cocok, paper tahun >= TAHUN_MIN
              -> data/sitasi/scholar_paper.csv
  3. cocok  : cocokkan paper Scholar ke korpus (judul asli / judul EN, tahun +-1, hanya paper milik dosen itu)
              -> data/sitasi/sitasi_scholar.csv  (1 baris per paper korpus yang cocok)
              Paper di profil yang TIDAK ada di korpus diabaikan -> profil yang tercampur paper orang lain
              tidak mengotori data.
  uji-html FILE : parse file HTML yang disimpan dari browser (halaman org atau profil) TANPA internet,
              untuk memastikan parser benar sebelum memakai credit Scrape.do.

Pengambilan halaman:
  - --selenium : Chrome sungguhan (undetected-chromedriver), jendela terlihat. Kalau muncul CAPTCHA/login,
    skrip BERHENTI SEMENTARA: selesaikan CAPTCHA di jendela Chrome lalu tekan Enter di terminal.
    Butuh: pip install undetected-chromedriver selenium
  - lewat Scrape.do (token di .env: SCRAPEDO_TOKEN=...), atau --langsung (requests biasa; hanya utk uji kecil,
    Google cepat memblokir).
  - SETIAP halaman disimpan di data/sitasi/html_cache/ -> jalan ulang tidak memakai credit lagi.
  - Halaman CAPTCHA/login tidak disimpan dan dihitung gagal.

Catatan metodologi: angka sitasi Google Scholar berubah terus -> tanggal pengambilan dicatat di output.
Ketentuan layanan Google melarang akses otomatis; penggunaan untuk skripsi perlu disetujui pembimbing dan
ditulis terbuka di metodologi.

Butuh: pip install requests beautifulsoup4 pandas

Contoh:
  python ambil_sitasi_scholar.py uji-html contoh_org.html
  python ambil_sitasi_scholar.py uji-html contoh_profil.html
  python ambil_sitasi_scholar.py org --selenium
  python ambil_sitasi_scholar.py profil --selenium --limit 3
  python ambil_sitasi_scholar.py org
  python ambil_sitasi_scholar.py profil --limit 3        (uji 3 dosen dulu, cek pemakaian credit)
  python ambil_sitasi_scholar.py profil
  python ambil_sitasi_scholar.py cocok
"""

import argparse
import difflib
import hashlib
import os
import random
import re
import sys
import time
import urllib.parse
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

# ─────────────────────────────────────────────
# PENGATURAN
# ─────────────────────────────────────────────
ORG_ID = "11284188005466151945"   # org Petra Christian University di Google Scholar
TAHUN_MIN = 2021            # sama dgn periode korpus
SCRAPEDO_SUPER = True       # proxy residensial (lebih tahan blokir; cek pemakaian credit di dashboard)
JEDA = (2.0, 5.0)           # detik antar permintaan
JEDA_LANGSUNG = (20.0, 40.0)
JEDA_SELENIUM = (20.0, 40.0)     # mirip manusia; ~350 halaman -> kira-kira 1 jam
VERSI_CHROME = None             # None = otomatis; kalau error versi ChromeDriver, isi versi utama Chrome Anda (mis. 147)
MIN_SKOR_JUDUL = 0.85       # kemiripan judul minimal supaya dianggap paper yang sama
SELISIH_TAHUN = 1
MAKS_HALAMAN_ORG = 60       # pengaman (10 profil per halaman)
MAKS_HALAMAN_PROFIL = 5     # pengaman (100 paper per halaman)

SCHOLAR = "https://scholar.google.com"


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
DOSEN_CSV = BASE_DIR / "data" / "dosen" / "Dosen.csv"
ALIAS_CSV = BASE_DIR / "data" / "dosen" / "dosen_alias.csv"
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
OUT_DIR = BASE_DIR / "data" / "sitasi"
CACHE = OUT_DIR / "html_cache"
F_PENULIS = OUT_DIR / "scholar_penulis.csv"
F_TANPA = OUT_DIR / "dosen_tanpa_scholar.csv"
F_MANUAL = OUT_DIR / "scholar_id_manual.csv"      # opsional: kolom Nama, scholar_id (tambahan/koreksi manual)
F_PAPER = OUT_DIR / "scholar_paper.csv"
F_SITASI = OUT_DIR / "sitasi_scholar.csv"

sys.path.insert(0, str(BASE_DIR / "app" / "utils"))


# ─────────────────────────────────────────────
# AMBIL HALAMAN (cache + Scrape.do)
# ─────────────────────────────────────────────
def baca_token() -> str:
    tok = os.environ.get("SCRAPEDO_TOKEN", "")
    env = BASE_DIR / ".env"
    if not tok and env.exists():
        for baris in env.read_text(encoding="utf-8").splitlines():
            if baris.strip().startswith("SCRAPEDO_TOKEN="):
                tok = baris.split("=", 1)[1].strip().strip('"').strip("'")
    return tok


def halaman_terblokir(html: str) -> str:
    t = BeautifulSoup(html, "html.parser").get_text(" ", strip=True).lower()
    if any(s in t for s in ("unusual traffic", "not a robot", "captcha")):
        return "captcha"
    if sum(s in t for s in ("sign in to continue", "forgot email", "email or phone")) >= 2:
        return "login"
    return ""


class Pengambil:
    def __init__(self, langsung: bool):
        self.langsung = langsung
        self.token = "" if langsung else baca_token()
        if not langsung and not self.token:
            raise SystemExit("SCRAPEDO_TOKEN belum ada di .env (atau pakai --langsung untuk uji kecil).")
        self.n_request = 0
        CACHE.mkdir(parents=True, exist_ok=True)

    def get(self, url: str) -> str | None:
        f = CACHE / (hashlib.md5(url.encode()).hexdigest() + ".html")
        if f.exists():
            return f.read_text(encoding="utf-8")
        time.sleep(random.uniform(*(JEDA_LANGSUNG if self.langsung else JEDA)))
        for coba in range(1, 4):
            try:
                if self.langsung:
                    r = requests.get(url, timeout=40, headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
                        "Accept-Language": "en-US,en;q=0.9"})
                else:
                    api = (f"http://api.scrape.do/?token={self.token}&url={urllib.parse.quote(url, safe='')}"
                           + ("&super=true" if SCRAPEDO_SUPER else ""))
                    r = requests.get(api, timeout=90)
                self.n_request += 1
            except requests.RequestException as e:
                print(f"    [!] gagal ({coba}/3): {e}")
                time.sleep(5 * coba)
                continue
            if r.status_code == 401:
                raise SystemExit("Token Scrape.do tidak valid / credit habis (HTTP 401).")
            if r.status_code in (429, 502, 503):
                print(f"    [!] HTTP {r.status_code}, tunggu ({coba}/3)")
                time.sleep(15 * coba)
                continue
            if r.status_code != 200:
                print(f"    [!] HTTP {r.status_code}: {r.text[:120]}")
                return None
            blok = halaman_terblokir(r.text)
            if blok:
                print(f"    [!] halaman {blok} ({coba}/3)")
                time.sleep(20 * coba)
                continue
            f.write_text(r.text, encoding="utf-8")
            return r.text
        return None


class PengambilSelenium:
    """Interface sama dgn Pengambil (get + n_request), tapi lewat Chrome sungguhan."""

    def __init__(self):
        self.driver = None
        self.n_request = 0
        CACHE.mkdir(parents=True, exist_ok=True)

    def _mulai(self):
        import undetected_chromedriver as uc
        opt = uc.ChromeOptions()
        opt.add_argument("--lang=en-US")
        opt.add_argument("--window-size=1280,900")
        self.driver = uc.Chrome(options=opt, use_subprocess=True, version_main=VERSI_CHROME)
        self.driver.set_page_load_timeout(45)
        print("  [i] Chrome dibuka. Jangan tutup jendelanya selama skrip berjalan.")

    def _ambil_html(self) -> str:
        time.sleep(random.uniform(2, 4))
        return self.driver.page_source

    def get(self, url: str) -> str | None:
        f = CACHE / (hashlib.md5(url.encode()).hexdigest() + ".html")
        if f.exists():
            return f.read_text(encoding="utf-8")
        if self.driver is None:
            self._mulai()
        else:
            time.sleep(random.uniform(*JEDA_SELENIUM))
        from selenium.common.exceptions import WebDriverException
        try:
            self.driver.get(url)
            html = self._ambil_html()
        except WebDriverException as e:
            print(f"    [!] gagal memuat: {str(e)[:120]}")
            return None
        self.n_request += 1
        blok = halaman_terblokir(html) or ("captcha" if "/sorry/" in self.driver.current_url else "")
        while blok:
            print(f"\n    [!] Google menampilkan halaman {blok.upper()}.")
            jawab = input("    Selesaikan di jendela Chrome (biarkan halaman Scholar tampil), lalu tekan Enter. "
                          "Ketik 'lewati' untuk melewati halaman ini, 'stop' untuk berhenti: ").strip().lower()
            if jawab == "stop":
                self.tutup()
                raise SystemExit("Dihentikan. Halaman yang sudah berhasil tersimpan di cache; jalankan ulang untuk lanjut.")
            if jawab == "lewati":
                return None
            if url.split("#")[0] not in self.driver.current_url:
                try:
                    self.driver.get(url)
                except WebDriverException:
                    pass
            html = self._ambil_html()
            blok = halaman_terblokir(html) or ("captcha" if "/sorry/" in self.driver.current_url else "")
        f.write_text(html, encoding="utf-8")
        return html

    def tutup(self):
        if self.driver is not None:
            try:
                self.driver.quit()
            except Exception:
                pass
            self.driver = None


# ─────────────────────────────────────────────
# PARSER
# ─────────────────────────────────────────────
def angka(s) -> int:
    m = re.search(r"\d+", str(s or "").replace(",", ""))
    return int(m.group()) if m else 0


def parse_org(html: str) -> tuple[list, str | None]:
    """Halaman organisasi -> ([{scholar_id, nama_gs, afiliasi_gs, email_gs, cited_total}], url_berikutnya)."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for card in soup.select("div.gsc_1usr"):
        a = card.select_one("h3.gs_ai_name a") or card.select_one(".gs_ai_name a")
        if not a:
            continue
        uid = urllib.parse.parse_qs(urllib.parse.urlparse(a["href"]).query).get("user", [""])[0]
        rows.append({"scholar_id": uid, "nama_gs": a.get_text(" ", strip=True),
                     "afiliasi_gs": (card.select_one(".gs_ai_aff") or a).get_text(" ", strip=True),
                     "email_gs": (card.select_one(".gs_ai_eml").get_text(" ", strip=True)
                                  if card.select_one(".gs_ai_eml") else ""),
                     "cited_total": angka(card.select_one(".gs_ai_cby").get_text()
                                          if card.select_one(".gs_ai_cby") else "")})
    nxt = None
    btn = soup.select_one("button.gs_btnPR")
    if btn and not btn.has_attr("disabled") and btn.get("onclick"):
        m = re.search(r"window\.location='([^']+)'", btn["onclick"])
        if m:
            path = m.group(1).encode().decode("unicode_escape")      # \x3d -> =, \x26 -> &
            nxt = urllib.parse.urljoin(SCHOLAR, path)
    return rows, nxt


def parse_profil(html: str) -> tuple[str, list]:
    """Halaman profil -> (nama_profil, [{gs_paper_id, gs_judul, gs_penulis, gs_venue, gs_tahun, gs_kutipan}])."""
    soup = BeautifulSoup(html, "html.parser")
    nama = soup.select_one("#gsc_prf_in")
    rows = []
    for tr in soup.select("tr.gsc_a_tr"):
        a = tr.select_one("a.gsc_a_at")
        if not a:
            continue
        q = urllib.parse.parse_qs(urllib.parse.urlparse(a.get("href", "")).query)
        pid = q.get("citation_for_view", [""])[0]
        gray = tr.select("div.gs_gray")
        th = tr.select_one(".gsc_a_y span") or tr.select_one(".gsc_a_h")
        ct = tr.select_one("a.gsc_a_ac")
        rows.append({"gs_paper_id": pid, "gs_judul": a.get_text(" ", strip=True),
                     "gs_penulis": gray[0].get_text(" ", strip=True) if gray else "",
                     "gs_venue": gray[1].get_text(" ", strip=True) if len(gray) > 1 else "",
                     "gs_tahun": angka(th.get_text()) if th and angka(th.get_text()) else None,
                     "gs_kutipan": angka(ct.get_text()) if ct else 0})
    return (nama.get_text(" ", strip=True) if nama else ""), rows


# ─────────────────────────────────────────────
# TAHAP 1: ORG
# ─────────────────────────────────────────────
def tahap_org(p, dari_html: str = "", dari_csv: str = ""):
    from dosen_matcher import DosenMatcher
    semua = []
    if dari_csv:
        # CSV hasil skrip console browser (ambil_org_scholar.js): scholar_id, nama_gs, afiliasi_gs, email_gs, cited_total
        c = pd.read_csv(dari_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        c["cited_total"] = pd.to_numeric(c["cited_total"], errors="coerce").fillna(0).astype(int)
        semua = c.to_dict("records")
        print(f"  {Path(dari_csv).name}: {len(semua)} profil")
        dari_html = dari_html or "-"      # supaya tidak mengambil dari internet
    if dari_html and dari_html != "-":
        # halaman org yang disimpan manual dari browser (Ctrl+S, "Webpage, HTML only"), satu file per halaman
        files = sorted(Path(dari_html).glob("*.htm*"))
        if not files:
            raise SystemExit(f"Tidak ada file .html di {dari_html}")
        for f in files:
            rows, _ = parse_org(f.read_text(encoding="utf-8", errors="ignore"))
            semua += rows
            print(f"  {f.name}: {len(rows)} profil")
    if not ORG_ID and not dari_html:
        raise SystemExit("ORG_ID belum diisi (lihat bagian PENGATURAN).")
    url = f"{SCHOLAR}/citations?view_op=view_org&hl=en&org={ORG_ID}"
    for i in range(0 if dari_html else MAKS_HALAMAN_ORG):
        html = p.get(url)
        if html is None:
            print(f"[!] halaman org ke-{i + 1} gagal -> berhenti (jalankan ulang; halaman yg sudah ada dipakai dari cache)")
            break
        rows, url = parse_org(html)
        semua += rows
        print(f"  halaman {i + 1}: {len(rows)} profil (total {len(semua)})")
        if not url:
            break
    if not semua:
        raise SystemExit(
            "\nTidak ada profil terambil. Halaman organisasi kemungkinan diminta LOGIN oleh Google untuk akses "
            "otomatis.\nAlternatif (lihat penjelasan): (1) coba --tanpa-super, (2) coba --langsung dari internet "
            "rumah, (3) simpan halaman org manual dari browser lalu --dari-html FOLDER, atau (4) isi "
            f"{F_MANUAL.name} (kolom Nama, scholar_id) lalu langsung tahap 'profil'.")
    gs = pd.DataFrame(semua).drop_duplicates("scholar_id")
    m = DosenMatcher(DOSEN_CSV, ALIAS_CSV)
    cocok = []
    for r in gs.itertuples():
        hits = m.match_author(r.nama_gs)
        cocok.append({"nama_dosen": "; ".join(h["nama_dosen"] for h in hits),
                      "n_dosen_cocok": len(hits),
                      "satu_kata": any(h["perlu_afiliasi"] for h in hits)})
    gs = pd.concat([gs.reset_index(drop=True), pd.DataFrame(cocok)], axis=1)
    gs["email_petra"] = gs["email_gs"].str.contains("petra", case=False)
    gs["status"] = gs.apply(lambda r: "cocok" if r.n_dosen_cocok == 1 else
                            ("ambigu" if r.n_dosen_cocok > 1 else "tidak_cocok"), axis=1)
    # dua profil Scholar -> dosen yang sama
    ganda = gs[gs["status"] == "cocok"]["nama_dosen"].duplicated(keep=False)
    gs.loc[ganda[ganda].index, "status"] = "dosen_ganda"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gs.to_csv(F_PENULIS, index=False, encoding="utf-8-sig")

    dosen = pd.read_csv(DOSEN_CSV, dtype=str)["Nama"].str.strip()
    punya = set(gs.loc[gs["status"] == "cocok", "nama_dosen"])
    pd.DataFrame({"Nama": sorted(set(dosen) - punya), "scholar_id": ""}).to_csv(F_TANPA, index=False,
                                                                              encoding="utf-8-sig")
    print(f"\nProfil Scholar di org Petra: {len(gs)} | " +
          " | ".join(f"{k} {v}" for k, v in gs["status"].value_counts().items()))
    print(f"Dosen Dosen.csv yang punya profil cocok: {len(punya)} dari {dosen.nunique()}")
    print(f"Request baru: {p.n_request if p else 0} | Output: {F_PENULIS}\n        {F_TANPA}")
    print("Cek baris 'ambigu' / 'dosen_ganda' / 'satu_kata'. Profil yang tidak tertangkap (tidak di org Petra)"
          f" bisa ditambah manual ke {F_MANUAL.name} (kolom Nama, scholar_id).")


# ─────────────────────────────────────────────
# TAHAP 2: PROFIL
# ─────────────────────────────────────────────
def baca_manual() -> pd.DataFrame:
    """scholar_id_manual.csv -> kolom nama_dosen, scholar_id. Toleran: BOM, pemisah ; (Excel), huruf besar/kecil."""
    man = pd.read_csv(F_MANUAL, dtype=str, keep_default_na=False, sep=None, engine="python", encoding="utf-8-sig")
    man.columns = [re.sub(r"\s+", "_", c.replace("\ufeff", "").strip().lower()) for c in man.columns]
    man = man.rename(columns={"nama": "nama_dosen", "dosen": "nama_dosen", "id": "scholar_id",
                              "user": "scholar_id"})
    if not {"nama_dosen", "scholar_id"} <= set(man.columns):
        raise SystemExit(f"{F_MANUAL.name}: kolom harus 'Nama' dan 'scholar_id'. Terbaca: {list(man.columns)}")
    man["nama_dosen"] = man["nama_dosen"].str.strip()
    man["scholar_id"] = man["scholar_id"].str.strip()
    # kalau yang ditempel URL profil lengkap, ambil kode user=...
    man["scholar_id"] = man["scholar_id"].str.extract(r"(?:user=)?([A-Za-z0-9_-]{12})", expand=False).fillna("")
    return man[man["scholar_id"] != ""][["nama_dosen", "scholar_id"]]


def daftar_profil() -> pd.DataFrame:
    if not F_PENULIS.exists() and not F_MANUAL.exists():
        raise SystemExit(f"Jalankan tahap 'org' dulu, atau isi {F_MANUAL} (kolom Nama, scholar_id).")
    gs = pd.DataFrame(columns=["nama_dosen", "scholar_id"])
    if F_PENULIS.exists():
        gs = pd.read_csv(F_PENULIS, dtype=str, keep_default_na=False)
        # dosen_ganda: satu dosen punya 2 profil -> ambil keduanya (tahap cocok hanya memakai paper yang ada di korpus)
        gs = gs[gs["status"].isin(["cocok", "dosen_ganda"])][["nama_dosen", "scholar_id"]]
    if F_MANUAL.exists():
        man = baca_manual()
        gs = pd.concat([gs[~gs["nama_dosen"].isin(man["nama_dosen"])], man])   # manual menimpa otomatis
        print(f"[i] {len(man)} scholar_id dari {F_MANUAL.name}")
    return gs.drop_duplicates()


def tahap_profil(p: Pengambil, limit: int):
    prof = daftar_profil()
    if limit:
        prof = prof.head(limit)
    rows = []
    for k, r in enumerate(prof.itertuples(), 1):
        n_awal = len(rows)
        for hal in range(MAKS_HALAMAN_PROFIL):
            url = (f"{SCHOLAR}/citations?user={r.scholar_id}&hl=en&cstart={hal * 100}"
                   f"&pagesize=100&sortby=pubdate")
            html = p.get(url)
            if html is None:
                print(f"  [!] {r.nama_dosen}: halaman {hal + 1} gagal")
                break
            nama, ps = parse_profil(html)
            for x in ps:
                rows.append({"nama_dosen": r.nama_dosen, "scholar_id": r.scholar_id, "nama_profil": nama, **x})
            tahun = [x["gs_tahun"] for x in ps if x["gs_tahun"]]
            if len(ps) < 100 or (tahun and min(tahun) < TAHUN_MIN):
                break
        print(f"  [{k}/{len(prof)}] {r.nama_dosen}: {len(rows) - n_awal} paper (request baru total {p.n_request})")
    df = pd.DataFrame(rows)
    if df.empty:
        print("Tidak ada paper terambil.")
        return
    df["tanggal_ambil"] = date.today().isoformat()
    df = df[df["gs_tahun"].isna() | (df["gs_tahun"] >= TAHUN_MIN)]
    df.to_csv(F_PAPER, index=False, encoding="utf-8-sig")
    print(f"\nPaper Scholar (tahun >= {TAHUN_MIN} atau tanpa tahun): {len(df)} dari {df['scholar_id'].nunique()} "
          f"profil | request baru: {p.n_request} | {F_PAPER}")


# ─────────────────────────────────────────────
# TAHAP 3: COCOKKAN KE KORPUS
# ─────────────────────────────────────────────
def norm(s) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def pisah(s) -> list:
    return [re.sub(r"\s+", " ", x).strip() for x in re.split(r"[;|]", str(s)) if x.strip()]


def tahap_cocok():
    if not F_PAPER.exists():
        raise SystemExit("Jalankan tahap 'profil' dulu.")
    gs = pd.read_csv(F_PAPER, dtype=str, keep_default_na=False)
    gs["nrm"] = gs["gs_judul"].map(norm)
    gs["thn"] = pd.to_numeric(gs["gs_tahun"], errors="coerce")
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    for kol in ("tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan"):
        if kol in df.columns:
            df = df[~df[kol].str.strip().str.lower().eq("true")]
    df = df.reset_index(drop=True)
    th_k = pd.to_numeric(df["tahun"].str[:4], errors="coerce")
    per_dosen = {}
    for i, ds in enumerate(df["dosen_cocok"].map(pisah)):
        for d in ds:
            per_dosen.setdefault(d, []).append(i)
    punya_profil = set(gs["nama_dosen"])

    hasil = {}
    for d, g in gs.groupby("nama_dosen"):
        for i in per_dosen.get(d, []):
            j1, j2 = norm(df.at[i, "judul"]), norm(df.at[i, "title_en"])
            best = None
            for r in g.itertuples():
                if pd.notna(r.thn) and pd.notna(th_k[i]) and abs(r.thn - th_k[i]) > SELISIH_TAHUN:
                    continue
                s = max(difflib.SequenceMatcher(None, r.nrm, j1).ratio() if j1 else 0,
                        difflib.SequenceMatcher(None, r.nrm, j2).ratio() if j2 else 0)
                if s >= MIN_SKOR_JUDUL and (best is None or s > best[0]):
                    best = (s, r)
            if best:
                s, r = best
                lama = hasil.get(df.at[i, "paper_id"])
                if lama is None or s > lama["skor_judul"]:
                    hasil[df.at[i, "paper_id"]] = {
                        "paper_id": df.at[i, "paper_id"], "gs_kutipan": int(r.gs_kutipan or 0),
                        "skor_judul": round(s, 3), "gs_judul": r.gs_judul, "judul_korpus": df.at[i, "judul"],
                        "gs_tahun": r.gs_tahun, "tahun_korpus": df.at[i, "tahun"], "via_dosen": d,
                        "scholar_id": r.scholar_id, "gs_paper_id": r.gs_paper_id, "tanggal_ambil": r.tanggal_ambil}
    out = pd.DataFrame(hasil.values())
    out.to_csv(F_SITASI, index=False, encoding="utf-8-sig")

    # ── laporan cakupan ──
    bisa = df["dosen_cocok"].map(lambda s: any(d in punya_profil for d in pisah(s)))
    print(f"Korpus analisis: {len(df)} paper | punya >= 1 dosen dgn profil Scholar terambil: {int(bisa.sum())}")
    print(f"Tercocokkan ke Scholar: {len(out)} ({100 * len(out) / len(df):.1f}% korpus; "
          f"{100 * len(out) / max(int(bisa.sum()), 1):.1f}% dari yang dosennya punya profil)")
    if out.empty:
        return
    print(f"Skor judul: median {out['skor_judul'].median():.3f}, < 0.90: {int((out['skor_judul'] < 0.90).sum())} "
          f"(cek manual sebagian)")
    print(f"Sitasi Scholar: nol {int((out['gs_kutipan'] == 0).sum())} | > 0 {int((out['gs_kutipan'] > 0).sum())} | "
          f"median (>0) {out.loc[out['gs_kutipan'] > 0, 'gs_kutipan'].median()}")
    if "total_kutipan" in df.columns:
        b = out.merge(df[["paper_id", "total_kutipan", "sumber"]], on="paper_id")
        b["oa"] = pd.to_numeric(b["total_kutipan"], errors="coerce")
        b = b[~b["sumber"].str.strip().eq("garuda")]
        if len(b) > 10:
            print(f"Pembanding OpenAlex/Scopus ({len(b)} paper): nol {int((b['oa'] == 0).sum())} vs Scholar nol "
                  f"{int((b['gs_kutipan'] == 0).sum())} | korelasi Spearman "
                  f"{b['oa'].corr(b['gs_kutipan'], method='spearman'):.2f} | Scholar > OpenAlex pada "
                  f"{100 * (b['gs_kutipan'] > b['oa']).mean():.0f}% paper")
    print(f"Output: {F_SITASI}")


# ─────────────────────────────────────────────
def uji_html(path: str):
    html = Path(path).read_text(encoding="utf-8", errors="ignore")
    if "gsc_1usr" in html:
        rows, nxt = parse_org(html)
        print(f"Halaman ORG: {len(rows)} profil | halaman berikutnya: {nxt}")
        print(pd.DataFrame(rows).to_string(index=False))
    elif "gsc_a_tr" in html:
        nama, rows = parse_profil(html)
        print(f"Halaman PROFIL '{nama}': {len(rows)} paper")
        print(pd.DataFrame(rows).head(15).to_string(index=False))
    else:
        print(f"Tidak dikenali sebagai halaman org/profil Scholar. Terblokir? -> '{halaman_terblokir(html) or '-'}'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tahap", choices=["org", "profil", "cocok", "uji-html"])
    ap.add_argument("file", nargs="?", help="untuk uji-html")
    ap.add_argument("--langsung", action="store_true", help="tanpa Scrape.do (hanya uji kecil)")
    ap.add_argument("--selenium", action="store_true", help="pakai Chrome sungguhan (undetected-chromedriver)")
    ap.add_argument("--limit", type=int, default=0, help="tahap profil: hanya N dosen pertama")
    ap.add_argument("--tanpa-super", action="store_true", help="Scrape.do tanpa proxy residensial")
    ap.add_argument("--dari-html", default="", help="tahap org: folder berisi halaman org yang disimpan manual")
    ap.add_argument("--dari-csv", default="", help="tahap org: CSV hasil skrip console browser")
    a = ap.parse_args()
    global SCRAPEDO_SUPER
    if a.tanpa_super:
        SCRAPEDO_SUPER = False
    if a.tahap == "uji-html":
        if not a.file:
            raise SystemExit("Contoh: python ambil_sitasi_scholar.py uji-html contoh_profil.html")
        return uji_html(a.file)
    if a.tahap == "cocok":
        return tahap_cocok()
    if a.tahap == "org" and (a.dari_html or a.dari_csv):
        return tahap_org(None, a.dari_html, a.dari_csv)
    p = PengambilSelenium() if a.selenium else Pengambil(a.langsung)
    try:
        tahap_org(p) if a.tahap == "org" else tahap_profil(p, a.limit)
    finally:
        if a.selenium:
            p.tutup()


if __name__ == "__main__":
    main()