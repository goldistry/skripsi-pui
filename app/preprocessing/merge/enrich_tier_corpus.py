"""
app/preprocessing/merge/enrich_tier_corpus.py

Pengayaan tier SERAGAM untuk seluruh korpus gabungan (satu aturan untuk semua sumber).

Input : data/publikasi/final/corpus_gabungan.csv
Output: data/publikasi/final/corpus_gabungan_tier.csv

A. Tier Scopus (CiteScore, Scopus Serial Title API, view=CITESCORE)
   - Kunci: ISSN + tahun. Tahun = kolom 'tahun' (sudah pakai tahun Scopus kalau ada).
   - SEMUA ISSN paper dicoba (issn_l dulu, lalu issn_all) sampai ada yang dikenal Scopus.
   - Satu panggilan API per ISSN (respons memuat semua tahun) -> disimpan di cache,
     jadi aman dihentikan & dijalankan ulang.
   - Kuartil per bidang dari persentil (>=75 Q1, >=50 Q2, >=25 Q3, sisanya Q4).
     scopus_tier_akhir = kuartil bidang TERBAIK (sama dgn aturan skrip lama);
     scopus_rata_rata_q = rata-rata kuartil semua bidang (Q1=1 ... Q4=4).
   - HANYA_JURNAL=True  -> prosiding/buku/book chapter diberi 'Unranked (bukan jurnal)'.
     (Panduan PUI A6 menghitung jurnal bereputasi.)
   - Tahun terbit belum punya CiteScore (mis. 2026) -> pakai tahun terbaru yang tersedia
     kalau FALLBACK_TAHUN_TERBARU=True, dicatat di scopus_tahun_acuan.

B. Tier SINTA (hanya untuk baris yang sinta_tier_historis-nya masih kosong)
   - Cari jurnal di situs SINTA berdasarkan nama (cara yang sama dgn scraper Garuda),
     TAPI kandidat hanya diterima kalau ISSN-nya cocok dengan ISSN paper
     (mencegah jurnal internasional salah cocok ke jurnal lokal bernama mirip).
   - Hasil per jurnal disimpan di cache.

API key Scopus TIDAK ditulis di kode. Dibaca dari (urutan):
  1. environment variable terminal:  $env:SCOPUS_API_KEY = "..."
  2. file .env di root proyek, isinya:  SCOPUS_API_KEY=...
"""

import json
import os
import re
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DO_SCOPUS = True
DO_SINTA = True
HANYA_JURNAL = True
FALLBACK_TAHUN_TERBARU = True
SLEEP_SCOPUS = 0.4
SLEEP_SINTA = 1.0
SAVE_EVERY = 25


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
FINAL_DIR = BASE_DIR / "data" / "publikasi" / "final"
INPUT_CSV = FINAL_DIR / "corpus_gabungan.csv"
OUTPUT_CSV = FINAL_DIR / "corpus_gabungan_tier.csv"
CACHE_DIR = BASE_DIR / "data" / "cache"
SCOPUS_CACHE = CACHE_DIR / "citescore_per_issn.json"
SINTA_CACHE = CACHE_DIR / "sinta_per_jurnal.json"

ENV_FILE = BASE_DIR / ".env"
SERIAL_URL = "https://api.elsevier.com/content/serial/title"


def load_env_file(path: Path):
    """Baca file .env sederhana (KEY=VALUE per baris). Tidak menimpa variabel
    yang sudah di-set di terminal."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val

session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=2,
                                                        status_forcelist=[429, 500, 502, 503, 504])))

# SINTA menolak (HTTP 403) request dengan identitas bawaan python-requests -> pakai UA browser.
# Session terpisah supaya header Scopus tidak ikut terkirim ke SINTA.
sinta_session = requests.Session()
sinta_session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=2,
                                                              status_forcelist=[429, 500, 502, 503, 504])))
sinta_session.headers.update({"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                             "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")})
MAKS_GAGAL_BERUNTUN = 5          # berhenti kalau SINTA terus menolak (jangan isi cache dgn hasil palsu)
CEK_KONSISTENSI_GARUDA = True    # bandingkan tier SINTA warisan Garuda dgn hasil lookup (sampel)
N_SAMPEL_KONSISTENSI = 60
ULANG_YANG_KOSONG = True         # entri cache {} (tak ditemukan) dicari ulang dgn strategi kueri baru


# ── Utilitas ──────────────────────────────────────────────────────────────
def blank(v) -> bool:
    return v is None or str(v).strip().lower() in ("", "nan", "none")


def as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def issns_of(row) -> list:
    out = []
    for v in [row.get("issn_l", ""), row.get("issn_all", "")]:
        for t in re.findall(r"\d{4}-?\d{3}[\dxX]", str(v or "")):
            t = t.replace("-", "").upper()
            if t not in out:
                out.append(t)
    return out


def pct_to_q(p: float) -> str:
    return "Q1" if p >= 75 else "Q2" if p >= 50 else "Q3" if p >= 25 else "Q4"


def is_journal(row) -> bool:
    ts = str(row.get("tipe_sumber", "")).lower()
    tp = str(row.get("tipe_publikasi", "")).lower()
    if any(k in tp for k in ["conference", "chapter", "book", "proceeding"]):
        return False
    if any(k in ts for k in ["conference", "proceeding", "book", "repository"]):
        return False
    return True


def load_cache(path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_cache(path, data):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# ── A. Scopus CiteScore ───────────────────────────────────────────────────
def fetch_citescore(issn: str, api_key: str):
    """Return dict {'tahun': [[kode_bidang, persentil], ...], ...} ; {} kalau ISSN tak dikenal;
    None kalau gagal koneksi (jangan disimpan ke cache)."""
    try:
        r = session.get(SERIAL_URL, params={"issn": issn, "view": "CITESCORE"},
                        headers={"X-ELS-APIKey": api_key, "Accept": "application/json"}, timeout=20)
    except Exception:
        return None
    if r.status_code in (400, 404):
        return {}
    if r.status_code != 200:
        return None
    entries = as_list(r.json().get("serial-metadata-response", {}).get("entry"))
    if not entries or "error" in entries[0]:
        return {}
    out = {}
    info_years = entries[0].get("citeScoreYearInfoList", {}) or {}
    for yd in as_list(info_years.get("citeScoreYearInfo")):
        ranks = []
        for info in as_list(yd.get("citeScoreInformationList")):
            for score in as_list(info.get("citeScoreInfo")):
                for rank in as_list(score.get("citeScoreSubjectRank")):
                    if rank.get("percentile") not in (None, ""):
                        ranks.append([str(rank.get("subjectCode", "?")), float(rank["percentile"])])
        if ranks:
            out[str(yd.get("@year"))] = ranks
    return out


def tier_from_ranks(ranks):
    qs = [pct_to_q(p) for _, p in ranks]
    best = pct_to_q(max(p for _, p in ranks))
    rata = round(sum(int(q[1]) for q in qs) / len(qs), 2)
    detail = " | ".join(f"Bidang {c}: {pct_to_q(p)} ({p:.0f}%)" for c, p in ranks)
    return best, rata, detail


def scopus_tier(row, cache, api_key):
    if HANYA_JURNAL and not is_journal(row):
        return {"scopus_tier_akhir": "Unranked", "scopus_catatan": "bukan jurnal (prosiding/buku)"}
    tahun = re.search(r"\d{4}", str(row.get("tahun", "")))
    tahun = tahun.group(0) if tahun else ""
    issns = issns_of(row)
    if not issns:
        return {"scopus_tier_akhir": "Unranked", "scopus_catatan": "tanpa ISSN"}

    dikenal = False
    for issn in issns:
        if issn not in cache:
            data = fetch_citescore(issn, api_key)
            time.sleep(SLEEP_SCOPUS)
            if data is None:
                return {"scopus_tier_akhir": "", "scopus_catatan": "gagal koneksi -> jalankan ulang"}
            cache[issn] = data
        data = cache[issn]
        if not data:
            continue
        dikenal = True
        acuan = tahun if tahun in data else ""
        if not acuan and FALLBACK_TAHUN_TERBARU and tahun:
            tersedia = sorted(int(y) for y in data)
            if tersedia and int(tahun) > tersedia[-1]:
                acuan = str(tersedia[-1])
        if acuan:
            best, rata, detail = tier_from_ranks(data[acuan])
            return {"scopus_tier_akhir": best, "scopus_rata_rata_q": rata, "scopus_detail_bidang": detail,
                    "scopus_issn_dipakai": issn, "scopus_tahun_acuan": acuan,
                    "scopus_catatan": "" if acuan == tahun else "pakai tahun CiteScore terbaru"}
    return {"scopus_tier_akhir": "Unranked",
            "scopus_catatan": f"belum/tidak terindeks Scopus pada {tahun}" if dikenal else "ISSN tidak dikenal Scopus"}


# ── B. SINTA ──────────────────────────────────────────────────────────────
def norm_nama_jurnal(s: str, buang_kurung: bool = True) -> str:
    """Huruf kecil, (opsional) buang isi kurung, tanda baca -> spasi."""
    s = str(s).lower()
    if buang_kurung:
        s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def varian_nama(s: str) -> set:
    """Semua bentuk nama yang dianggap 'sama': utuh, tanpa kurung, isi kurung, tiap bagian ':'/' - '.
    Contoh 'APMBA (Asia Pacific Management and Business Application)' -> juga 'asia pacific ...'."""
    s = str(s)
    out = {norm_nama_jurnal(s, True), norm_nama_jurnal(s, False)}
    out |= {norm_nama_jurnal(x) for x in re.findall(r"\(([^)]*)\)", s)}
    out |= {norm_nama_jurnal(x) for x in re.split(r"\s*:\s*|\s+-\s+", re.sub(r"\([^)]*\)", " ", s))}
    return {v for v in out if len(v) >= 3}


def jenis_cocok(nama_data: str, nama_sinta: str) -> str:
    """'persis' | 'sebagian' | '' .
    persis   = nama utuh sama setelah dinormalisasi (dengan/tanpa isi kurung)
    sebagian = salah satu varian sama, atau yang satu memuat yang lain (butuh ISSN utk diterima)."""
    a_full = {norm_nama_jurnal(nama_data, True), norm_nama_jurnal(nama_data, False)}
    b_full = {norm_nama_jurnal(nama_sinta, True), norm_nama_jurnal(nama_sinta, False)}
    if a_full & b_full:
        return "persis"
    va, vb = varian_nama(nama_data), varian_nama(nama_sinta)
    if va & vb:
        return "sebagian"
    for x in va:
        for y in vb:
            if len(x) >= 6 and len(y) >= 6 and (re.search(rf"\b{re.escape(x)}\b", y) or re.search(rf"\b{re.escape(y)}\b", x)):
                return "sebagian"
    return ""


def ambil_issn(teks: str) -> list:
    return [t.replace("-", "").upper() for t in re.findall(r"\b\d{4}-?\d{3}[\dxX]\b", str(teks))
            if t.replace("-", "") != "00000000"]


def sinta_get(url: str):
    """GET ke SINTA. Return soup, atau None kalau gagal/ditolak (status != 200)."""
    from bs4 import BeautifulSoup
    try:
        r = sinta_session.get(url, timeout=20)
    except Exception:
        return None
    if r.status_code != 200:
        return None
    return BeautifulSoup(r.text, "html.parser")


def parse_sinta_tier(td) -> str:
    """Isi sel tabel riwayat akreditasi: teksnya 'Sinta 3' (atau di tooltip) -> 'S3'."""
    teks = " ".join([td.get_text(" ", strip=True), td.get("data-original-title") or "", td.get("title") or ""])
    m = re.search(r"sinta\s*([1-6])", teks, flags=re.I)
    return f"S{m.group(1)}" if m else "Unranked"


def daftar_kueri(journal_name: str, row_issns: list) -> list:
    """Urutan kueri pencarian SINTA. Berhenti di kueri pertama yang menghasilkan jurnal yang diterima.
    Nama dulu (murah), lalu ISSN (menolong nama yang beda tanda baca, mis. 'SHARE: SHaring - Action ...')."""
    mentah = re.split(r"[:(]", journal_name)[0].strip().lower()           # 'k@ta' tetap 'k@ta'
    kueri = [("nama", mentah), ("nama", norm_nama_jurnal(mentah))]
    for i in row_issns:
        kueri += [("issn", i), ("issn", f"{i[:4]}-{i[4:]}")]
    kata = [w for w in norm_nama_jurnal(mentah).split()
            if len(w) >= 4 and w not in {"jurnal", "journal", "international", "indonesian", "indonesia"}]
    if row_issns and kata:                                                 # kata khas pertama, hanya kalau ada ISSN utk verifikasi
        kueri.append(("kata", kata[0]))
    lihat, out = set(), []
    for jenis, q in kueri:
        if len(q) >= 3 and q not in lihat:
            lihat.add(q)
            out.append((jenis, q))
    return out


def buka_profil(url: str):
    """Return (issn_list, tiers) atau None kalau gagal koneksi."""
    time.sleep(SLEEP_SINTA)
    prof = sinta_get(url)
    if prof is None:
        return None
    code = prof.find("a", class_="affil-code")
    issn = ambil_issn(code.text) if code else []
    tiers = {}
    table = prof.find("table", class_="table-borderless")
    if table:
        trs = table.find_all("tr")
        if len(trs) >= 2:
            years = [td.get_text(strip=True) for td in trs[0].find_all("td")]
            vals = [parse_sinta_tier(td) for td in trs[1].find_all("td")]
            tiers = dict(zip(years, vals))
    return issn, tiers


def sinta_lookup(journal_name: str, row_issns: list):
    """Return {'tiers': {tahun: 'S2', ...}, 'issn': [...], 'nama': ..., 'via': ...} atau {} ;
    None = gagal koneksi / diblokir (JANGAN disimpan ke cache).

    Aturan terima (konservatif):
      - paper punya ISSN  -> ISSN harus beririsan dgn ISSN jurnal SINTA
                             (kecuali SINTA tak mencantumkan ISSN DAN nama persis sama)
      - paper tanpa ISSN  -> hanya nama yang persis sama
    """
    dibuka = set()
    for jenis, q in daftar_kueri(journal_name, row_issns):
        if not row_issns and jenis != "nama":
            break
        time.sleep(SLEEP_SINTA)
        soup = sinta_get(f"https://sinta.kemdiktisaintek.go.id/journals?q={quote(q)}")
        if soup is None:
            return None
        cands = []
        for div in soup.find_all("div", class_="affil-name"):
            a = div.find("a")
            if not (a and a.get("href")) or a["href"] in dibuka:
                continue
            cocok = jenis_cocok(journal_name, a.text)
            if jenis == "nama" and not cocok:
                continue                      # hasil cari nama yg tak mirip -> abaikan
            if not row_issns and cocok != "persis":
                continue
            # ISSN di kartu hasil pencarian (kalau ada) -> saring dulu tanpa buka profil
            wadah = div.find_parent("div", class_=re.compile(r"list-item|row")) or div.parent
            issn_kartu = ambil_issn(wadah.get_text(" ")) if wadah else []
            if row_issns and issn_kartu and not (set(row_issns) & set(issn_kartu)):
                continue
            cands.append((cocok != "persis", a.text.strip(), a["href"], cocok))
        cands.sort(key=lambda c: c[0])      # yang persis dicoba duluan
        for _, nama, url, cocok in cands[:5]:
            dibuka.add(url)
            prof = buka_profil(url)
            if prof is None:
                return None
            issn, tiers = prof
            if row_issns:
                if issn and not (set(row_issns) & set(issn)):
                    continue
                if not issn and cocok != "persis":
                    continue
            return {"tiers": tiers, "issn": issn, "nama": nama, "via": f"{jenis}:{q}"}
    return {}


def sinta_tier_tahun(hasil: dict, tahun: str) -> str:
    """Tier pada tahun terbit paper; tahun di luar riwayat akreditasi = Unranked."""
    return hasil.get("tiers", {}).get(tahun, "Unranked") if hasil else "Unranked"


def lookup_cached(row, cache):
    """Return (hasil, dari_cache). hasil None = gagal koneksi."""
    issns = issns_of(row)
    key = re.sub(r"\s+", " ", str(row["jurnal"]).lower().strip()) + "|" + ",".join(sorted(issns))
    if key in cache and (cache[key] or not ULANG_YANG_KOSONG or key in _SUDAH_DIULANG):
        return cache[key], True
    hasil = sinta_lookup(str(row["jurnal"]), issns)
    if hasil is not None:
        cache[key] = hasil
        _SUDAH_DIULANG.add(key)       # dalam satu run, tiap jurnal cukup dicari sekali
    return hasil, False


_SUDAH_DIULANG = set()


def main():
    print(f"INPUT : {INPUT_CSV}")
    print(f"OUTPUT: {OUTPUT_CSV}")
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False).astype(object)
    for c in ["scopus_tier_akhir", "scopus_rata_rata_q", "scopus_detail_bidang", "scopus_issn_dipakai",
              "scopus_tahun_acuan", "scopus_catatan", "sinta_catatan"]:
        if c not in df.columns:
            df[c] = ""

    # ── A ──
    if DO_SCOPUS:
        load_env_file(ENV_FILE)
        api_key = os.environ.get("SCOPUS_API_KEY", "").strip()
        if not api_key:
            raise SystemExit(f"SCOPUS_API_KEY tidak ditemukan (terminal maupun {ENV_FILE}).")
        print(f"API key Scopus terbaca ({api_key[:4]}...{api_key[-2:]})")
        cache = load_cache(SCOPUS_CACHE)
        print(f"\n[A] Tier Scopus | cache ISSN: {len(cache)}")
        for n, i in enumerate(df.index, start=1):
            for k, v in scopus_tier(df.loc[i], cache, api_key).items():
                df.at[i, k] = "" if v is None else str(v)
            if n % 100 == 0:
                print(f"   {n}/{len(df)}  (ISSN di cache: {len(cache)})")
                save_cache(SCOPUS_CACHE, cache)
        save_cache(SCOPUS_CACHE, cache)

    # ── B ──
    if DO_SINTA:
        cache = load_cache(SINTA_CACHE)
        # Buang entri cache kosong dari run lama yang diblokir 403 (bukan 'tidak ditemukan' sungguhan)
        if cache and all(not v for v in cache.values()):
            print(f"[!] Cache SINTA berisi {len(cache)} entri kosong semua (sisa run yang diblokir) -> dikosongkan.")
            cache = {}
        perlu = df[df["sinta_tier_historis"].apply(blank) & df["jurnal"].apply(lambda x: not blank(x))]
        print(f"\n[B] Tier SINTA untuk {len(perlu)} baris yang belum punya | cache jurnal: {len(cache)}")
        gagal_beruntun = 0
        for n, i in enumerate(perlu.index, start=1):
            row = df.loc[i]
            hasil, _ = lookup_cached(row, cache)
            if hasil is None:
                df.at[i, "sinta_catatan"] = "gagal koneksi -> jalankan ulang"
                gagal_beruntun += 1
                if gagal_beruntun >= MAKS_GAGAL_BERUNTUN:
                    save_cache(SINTA_CACHE, cache)
                    raise SystemExit(f"[STOP] SINTA menolak {MAKS_GAGAL_BERUNTUN}x beruntun. Cache disimpan; "
                                     "tunggu beberapa menit lalu jalankan ulang (DO_SCOPUS=False).")
                continue
            gagal_beruntun = 0
            tahun = re.search(r"\d{4}", str(row.get("tahun", "")))
            tahun = tahun.group(0) if tahun else ""
            df.at[i, "sinta_sumber"] = "sinta_lookup"
            if hasil:
                df.at[i, "sinta_tier_historis"] = sinta_tier_tahun(hasil, tahun)
                df.at[i, "sinta_catatan"] = f"cocok: {hasil.get('nama', '')} [{hasil.get('via', 'lama')}]"
            else:
                df.at[i, "sinta_tier_historis"] = "Unranked"
                df.at[i, "sinta_catatan"] = "tidak ditemukan di SINTA (atau ISSN tak cocok)"
            if n % SAVE_EVERY == 0:
                print(f"   {n}/{len(perlu)}  (jurnal di cache: {len(cache)})")
                save_cache(SINTA_CACHE, cache)
        save_cache(SINTA_CACHE, cache)

        # ── C. Cek konsistensi: tier warisan Garuda vs lookup SINTA (aturan tahun terbit) ──
        if CEK_KONSISTENSI_GARUDA:
            waris = df[(df["sinta_sumber"] == "garuda")
                       & df["sinta_tier_historis"].astype(str).str.upper().str.match(r"^S[1-6]$")
                       & df["jurnal"].apply(lambda x: not blank(x))]
            sampel = waris.sample(n=min(N_SAMPEL_KONSISTENSI, len(waris)), random_state=42)
            print(f"\n[C] Cek konsistensi {len(sampel)} sampel tier warisan Garuda vs lookup SINTA")
            baris = []
            for i, row in sampel.iterrows():
                hasil, _ = lookup_cached(row, cache)
                if hasil is None:
                    continue
                tahun = re.search(r"\d{4}", str(row.get("tahun", "")))
                tahun = tahun.group(0) if tahun else ""
                baru = sinta_tier_tahun(hasil, tahun) if hasil else "(tak ditemukan)"
                baris.append({"paper_id": row.get("paper_id", ""), "judul": row.get("judul", ""),
                              "jurnal": row["jurnal"], "tahun": tahun,
                              "tier_garuda": str(row["sinta_tier_historis"]).upper(), "tier_lookup": baru,
                              "riwayat_sinta": json.dumps(hasil.get("tiers", {}) if hasil else {})})
            save_cache(SINTA_CACHE, cache)
            if baris:
                rep = pd.DataFrame(baris)
                rep["sama"] = rep["tier_garuda"] == rep["tier_lookup"]
                ketemu = rep[rep["tier_lookup"] != "(tak ditemukan)"]
                print(f"   ditemukan di SINTA : {len(ketemu)}/{len(rep)}")
                if len(ketemu):
                    print(f"   tier sama persis   : {int(ketemu['sama'].sum())}/{len(ketemu)}")
                    print(pd.crosstab(ketemu["tier_garuda"], ketemu["tier_lookup"]).to_string())
                out = BASE_DIR / "data" / "review" / "sinta_konsistensi_garuda.csv"
                out.parent.mkdir(parents=True, exist_ok=True)
                rep.to_csv(out, index=False, encoding="utf-8-sig")
                print(f"   rincian: {out}")

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    # ── Ringkasan ──
    print("\n" + "=" * 60)
    print("RINGKASAN TIER")
    print("=" * 60)
    print("Scopus (scopus_tier_akhir):")
    print(df["scopus_tier_akhir"].replace("", "(kosong/gagal)").value_counts().to_string())
    q12 = df["scopus_tier_akhir"].isin(["Q1", "Q2"]).sum()
    print(f"  -> Q1+Q2 (A6): {q12}")
    print(f"  -> pakai tahun CiteScore terbaru: {(df['scopus_catatan'] == 'pakai tahun CiteScore terbaru').sum()}")
    print(f"  -> gagal koneksi (jalankan ulang): {df['scopus_catatan'].str.startswith('gagal').sum()}")
    print("\nSINTA (sinta_tier_historis):")
    print(df["sinta_tier_historis"].replace("", "(kosong)").value_counts().to_string())
    acc = df["sinta_tier_historis"].str.upper().str.match(r"^S[1-6]$").sum()
    print(f"  -> terakreditasi S1-S6 (A4): {acc}")
    print(f"\nOutput: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()