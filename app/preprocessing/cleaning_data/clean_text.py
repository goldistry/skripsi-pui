"""
app/preprocessing/cleaning_text/clean_text.py

Pembersihan teks INGGRIS (hasil translate.py) sebelum embedding/topic modeling.
Yang dibuang hanya "boilerplate" yang bukan isi riset, karena bisa membentuk topik palsu
(mis. semua paper Elsevier mengumpul karena kalimat hak cipta yang sama):
  1. sisa format Word/HTML (jaga-jaga; translate.py sudah membersihkan sebelum menerjemahkan)
  2. kalimat hak cipta / penerbit ("© 2021 Elsevier Ltd. All rights reserved.", "Published by ...")
  3. bagian kata kunci di akhir ("Keywords: ...", "Key words: ...", "Kata kunci: ...")
  4. label abstrak terstruktur ("Purpose:", "Design/methodology/approach:", "Findings:", ...) -> label saja
  5. URL, email, DOI
  6. label pembuka "Abstract:" / "ABSTRACT" dan elipsis "..." di awal
  7. kalimat pertama yang dobel (salinan terpotong + salinan utuh dari sumber)
  8. "abstrak" yang BUKAN abstrak -> abstrak_rusak=True, tidak ikut topic modeling (sama spt paper tanpa abstrak):
       - halaman web (AIP Conf. Proc.: 'Views Icon Views Article contents ...')
       - string sitasi ('Yulia, ... Journal of ... 2025;23:94-100.')
       - teks penerbit/boilerplate pendek ('Full Paper View / Download', 'We offer world-class services',
         'Potential competing interests: ...')
       - abstrak = judul (tidak ada abstrak sebenarnya)
  9. kata-kata MENEMPEL tanpa spasi ('ecommerceplatformsareoneofthemost...') -> dipisah dgn wordninja
     (hanya rangkaian huruf >= 20 karakter; potongan salah spt 'transformation al' digabung lagi;
     butuh: pip install wordninja wordfreq. Kata yang dikenal kamus en/id (wordfreq) TIDAK pernah dipisah;
     semua perubahan dicatat di data/review/kata_menempel_perubahan.csv; pengecualian manual di
     data/review/kata_menempel_kecuali.txt)
TIDAK mengubah kata/isi lain (stopword, lemmatisasi, dsb. TIDAK dilakukan: BERTopic/SPECTER2
bekerja lebih baik dengan kalimat utuh).

Input : data/publikasi/final/corpus_translated.csv
Output: data/publikasi/final/corpus_siap_topik.csv   (file baru; input tidak diubah)
  kolom baru: abstract_en_bersih, teks_topik (= judul EN + ". " + abstrak EN bersih), cleaning_notes,
              abstrak_rusak (abstrak ternyata halaman web), layak_topik_final (INI yang dipakai topic modeling)
Laporan: data/review/cleaning_contoh.csv (contoh sebelum/sesudah per aturan)
"""

import re
from pathlib import Path

import pandas as pd

MIN_KATA_PERINGATAN = 40   # abstrak bersih < 40 kata dilaporkan (mungkin terpotong)


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
FINAL_DIR = BASE_DIR / "data" / "publikasi" / "final"
INPUT_CSV = FINAL_DIR / "corpus_translated.csv"
OUTPUT_CSV = FINAL_DIR / "corpus_siap_topik.csv"
CONTOH_CSV = BASE_DIR / "data" / "review" / "cleaning_contoh.csv"

SAMPAH_RE = re.compile(r"mso-[a-z-]+\s*:|WordSection\d|font-family\s*:|@font-face|<[a-z/][^>]{0,80}>|&nbsp;", re.I)
KALIMAT_RE = re.compile(r"(?<=[.!?])\s+")
# Singkatan yang BUKAN akhir kalimat ('Law No. 28', 'PT. Deus', 'et al. found')
SINGKATAN_RE = re.compile(r"(?:\b(?:No|Nos|Vol|Fig|Figs|Eq|Eqs|Ref|Dr|Mr|Mrs|Ms|Prof|PT|CV|Tbk|St|vs|Inc|Ltd|Co|Jr|"
                          r"approx|e\.g|i\.e|et al|cf|resp|min|max|No\.)|\b[A-Z])\.$")


def pecah_kalimat(t: str) -> list:
    out = []
    for k in KALIMAT_RE.split(t):
        if out and SINGKATAN_RE.search(out[-1]):
            out[-1] += " " + k
        else:
            out.append(k)
    return out
HAKCIPTA_RE = re.compile(
    r"©|\(c\)\s*\d{4}|\bcopyright\s*(?:©|\(c\)|\d{4})|\b\d{4}\s+copyright\b|all rights reserved|"
    r"\b(?:this|the) (?:article|work|paper|manuscript) is (?:an open[- ]access|licensed|distributed|published|available)|"
    r"\bopen[- ]access article\b|\bthis is an open[- ]access\b|"
    r"\bpublished by\b.*\b(?:Ltd|Limited|Inc|Press|Publishing|Publisher|Elsevier|Springer|Wiley|IOP|Emerald|MDPI|Taylor)\b|"
    r"\bElsevier (?:Ltd|B\.V\.|Inc)|\bSpringer Nature\b|\bTaylor & Francis\b|\bIOP Publishing\b|"
    r"\bEmerald Publishing Limited\b|\bJohn Wiley & Sons\b", re.I)
# CATATAN: 'CC BY' / 'Creative Commons' / 'licensed under' SAJA tidak cukup -> bisa kalimat isi
# ('The dataset ... adopting the CC BY-NC License'). Hanya dibuang kalau kalimatnya tentang artikel ini.
# Sisa tautan penerbit/repositori di mana saja dalam teks
TAUTAN_SISA_RE = re.compile(r"\bFull[- ]?Text\s*:?\s*(?:PDF|HTML)\b|\bDownload (?:the )?(?:full[- ]text )?PDF\b|"
                            r"\bView (?:full[- ]text|PDF)\b|\[(?:Full Text|PDF|Abstract)\]", re.I)
KATAKUNCI_RE = re.compile(r"(?:\bkey\s?words?|(?<=[a-z])Keywords?|\bkata\s+kunci|\bindex terms)\s*[:—–\-]", re.I)
LABEL_STRUKTUR_RE = re.compile(
    r"\b(?:Title|Introduction|Purpose|Aims?|Objectives?|Background|Context|Problem|Design/methodology/approach|"
    r"Materials? and [Mm]ethods?|Methodology|Methods?|Approach|Case (?:presentation|report)|Findings|Results?|"
    r"Discussion|Research limitations/implications|Limitations|Practical implications|Social implications|"
    r"Implications|Originality/value|Originality|Value|Conclusions?|Novelty|Recommendations?)\s*[:—–]\s*")
# Halaman web ikut ter-scrape sbg "abstrak" (mis. AIP Conf. Proc.: 'Views Icon Views Article contents ...')
WEB_SAMPAH_RE = re.compile(
    r"Views Icon|Article contents|Figures & tables|Download citation file|Reference Manager|EasyBib|"
    r"Search Dropdown Menu|toolbar search|Cite Icon|Share Icon|Reprints and Permissions|Advanced Search|"
    r"Citation Search|Supplementary Data|Peer Review", re.I)
MIN_PENANDA_WEB = 3   # >= 3 penanda berbeda -> abstrak dianggap halaman web, bukan abstrak
# Sitasi gaya Vancouver/AMA: '2025;23:94-100', '2024; 2934 (1): 030004'
SITASI_RE = re.compile(r"\b(?:19|20)\d{2}\s*;\s*\d+\s*(?:\(\d+\))?\s*:\s*\d+")
# Boilerplate penerbit/konferensi yang kadang jadi 'abstrak' (hanya berlaku utk teks pendek)
BOILERPLATE_RE = re.compile(
    r"full paper view|download the full paper|conference proceedings \(view\)|world-class services|"
    r"fast turnaround|downloads every month|competing interests?|conflicts? of interest|"
    r"no abstract available|abstract not available|this article has no abstract|"
    r"view (?:the )?full (?:text|article)|click here", re.I)
MAKS_KATA_BOILERPLATE = 60
GLUED_RE = re.compile(r"[A-Za-z]{20,}")    # rangkaian huruf >= 20 tanpa spasi = kata menempel
# Potongan <= 2 huruf yang SAH berdiri sendiri; potongan pendek lain digabung ke kata sebelumnya
# (memperbaiki salah potong wordninja: 'transformation al' -> 'transformational', 'PL S' -> 'PLS', 'MS ME' -> 'MSME')
KATA_PENDEK_SAH = {"a", "an", "as", "at", "be", "by", "do", "e", "go", "if", "in", "is", "it", "no", "of",
                   "on", "or", "so", "to", "up", "us", "we"}

try:
    import wordninja
except ImportError:          # tetap jalan; baris yg butuh pemisahan dilaporkan
    wordninja = None
try:
    from wordfreq import zipf_frequency   # penjaga: kata yang DIKENAL (en/id) tidak pernah dipisah
except ImportError:
    zipf_frequency = None

KECUALI_TXT = BASE_DIR / "data" / "review" / "kata_menempel_kecuali.txt"   # 1 kata per baris, tak pernah dipisah
PERUBAHAN_CSV = BASE_DIR / "data" / "review" / "kata_menempel_perubahan.csv"
KECUALI = set()
if KECUALI_TXT.exists():
    KECUALI = {w.strip().lower() for w in KECUALI_TXT.read_text(encoding="utf-8").splitlines() if w.strip()}
LOG_PERUBAHAN = {}          # asli -> [baru, jumlah]


def kata_dikenal(w: str) -> bool:
    """True kalau w kata sah (ada di korpus bahasa Inggris/Indonesia wordfreq) atau ada di daftar pengecualian.
    'paywalls' (1.8), 'preprocessed' (1.4), 'masyarakat' -> dikenal; 'hotelemployees' (0.0) -> tidak."""
    wl = w.lower()
    if wl in KECUALI or wl in globals().get("KECUALI_BAWAAN", set()):
        return True
    if zipf_frequency is None:
        return False
    return zipf_frequency(wl, "en") > 0 or zipf_frequency(wl, "id") > 0


def norm_teks(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def cek_rusak(abstrak: str, judul: str) -> str:
    """Return alasan kalau 'abstrak' bukan abstrak sebenarnya, '' kalau normal."""
    penanda = {m.group(0).lower() for m in WEB_SAMPAH_RE.finditer(abstrak)}
    if len(penanda) >= MIN_PENANDA_WEB:
        return f"halaman web ({len(penanda)} penanda)"
    n_kata = len(abstrak.split())
    if n_kata <= MAKS_KATA_BOILERPLATE and SITASI_RE.search(abstrak):
        return "string sitasi"
    if n_kata <= MAKS_KATA_BOILERPLATE and BOILERPLATE_RE.search(abstrak):
        return "boilerplate penerbit"
    a, j = norm_teks(abstrak), norm_teks(judul)
    if a and j and (a == j or (len(a) <= len(j) * 1.2 and (a in j or j in a))):
        return "abstrak = judul"
    return ""


def _pisah_satu(run: str) -> str:
    out = []
    for p in wordninja.split(run):
        if out and p.isdigit() and len(p) <= 2 and out[-1][-1:].isupper():
            out[-1] += p                                    # 'KM'+'2' -> 'KM2'
            continue
        if out and len(p) <= 2:
            if p.isupper():
                gabung = out[-1].isupper()                 # 'PL'+'S' -> 'PLS', 'MS'+'ME' -> 'MSME'
            else:
                gabung = p.lower() not in KATA_PENDEK_SAH  # 'transformation'+'al' -> 'transformational'
            if gabung:
                out[-1] += p
                continue
        out.append(p)
    return " ".join(out)


_RANK = {}


def rank_kata(w: str) -> int:
    """Peringkat frekuensi kata di kamus wordninja (0 = paling sering); besar sekali kalau tak ada."""
    if not _RANK and wordninja is not None:
        wc = wordninja.DEFAULT_LANGUAGE_MODEL._wordcost
        import math
        n = math.log(len(wc))
        _RANK.update({k: int(round(math.exp(c) / n)) - 1 for k, c in wc.items()})
    return _RANK.get(w.lower(), 10 ** 9)


MAKS_RANK = 30000          # potongan hasil split harus kata umum (peringkat <= ini)
MIN_GABUNGAN_FUNGSI = 2   # dokumen dianggap 'menempel' kalau >= 2 gabungan dgn kata fungsi ('performanceon')
# Kata fungsi: gabungan yang memuat kata ini hampir pasti salah ketik/scrape ('hotelsfrom', 'apositive', 'mediatedby'),
# bukan istilah teknis. Gabungan dua kata ISI ('gridshell', 'neurohormonal') bisa istilah sah -> hanya dipisah kalau
# dokumennya memang terbukti menempel.
KATA_FUNGSI = {"a", "an", "the", "of", "on", "in", "by", "from", "to", "for", "with", "and", "is", "are", "was",
               "were", "that", "this", "as", "at", "or", "has", "have", "be", "its", "their", "which"}


FUNGSI_DEPAN = ["the", "an", "a"]
E_PREFIX_RE = re.compile(r"\b([eE]) (commerce|learning|government|wallet|money|book|books|business|service|services|"
                         r"mail|marketplace|procurement|banking|health|payment|ticketing|voting|tourism|library)\b")
# Salah ketik yang sering muncul (bukan kata menempel): diganti langsung. Tambah sendiri kalau perlu.
KOREKSI_EJAAN = {"anlysis": "analysis", "analisys": "analysis", "reserach": "research"}
KOREKSI_RE = re.compile(r"\b(" + "|".join(KOREKSI_EJAAN) + r")\b", re.I)
FUNGSI_BELAKANG = ["from", "with", "that", "were", "have", "and", "are", "for", "was", "has",
                   "on", "of", "in", "by", "to", "is", "as", "at", "or"]
# Istilah sah yang PERNAH salah dipisah (tak ada di kamus) -> selalu dibiarkan. Tambah lewat kata_menempel_kecuali.txt
KECUALI_BAWAAN = {"maleated", "servicescape", "servicescapes", "betanin", "comparation", "gridshell", "gridshells",
                  "neurohormonal"}


FUNGSI_DEPAN_LAIN = ["with", "from", "that", "and", "for", "of", "in", "on", "to", "by"]   # 'withpaper', 'ofproduct'


def _split_bawah(tok: str):
    """tok huruf kecil semua. Return (hasil, ada_kata_fungsi) atau None. Memotong di SATU titik."""
    # a. dua kata fungsi menempel: 'ofthe', 'thatthe', 'theon', 'inthe'
    for i in range(1, len(tok)):
        if tok[:i] in KATA_FUNGSI and tok[i:] in KATA_FUNGSI:
            return f"{tok[:i]} {tok[i:]}", True
    if len(tok) < 7:
        return None
    # b. kata fungsi di depan: 'apositive', 'thepurpose', 'withpaper'
    for f in FUNGSI_DEPAN + FUNGSI_DEPAN_LAIN:
        sisa = tok[len(f):]
        if not tok.startswith(f) or len(sisa) < (5 if f in ("a", "an") else 4):
            continue
        # tata bahasa Inggris: 'an' + vokal, 'a' + konsonan -> 'anlysis' (salah ketik) TIDAK jadi 'an lysis'
        if f == "an" and sisa[0] not in "aeiou":
            continue
        if f == "a" and sisa[0] in "aeiou":
            continue
        batas = 1.5 if f == "a" else 3.0
        if zipf_frequency(sisa, "en") >= batas:
            return f"{f} {sisa}", True
    # c. kata fungsi di belakang: 'performanceon', 'hotelsfrom', 'enrichthe'
    for f in ["the"] + FUNGSI_BELAKANG:
        sisa = tok[:-len(f)]
        if tok.endswith(f) and len(sisa) >= 4 and zipf_frequency(sisa, "en") >= 3.0:
            return f"{sisa} {f}", True
    # d. dua kata isi yang sama-sama umum: 'hotelemployees', 'deliverystrategy'
    terbaik = None
    for i in range(4, len(tok) - 3):
        kiri, kanan = tok[:i], tok[i:]
        zk, zn = zipf_frequency(kiri, "en"), zipf_frequency(kanan, "en")
        if zk >= 3.0 and zn >= 3.0 and (terbaik is None or min(zk, zn) > terbaik[0]):
            terbaik = (min(zk, zn), f"{kiri} {kanan}")
    return (terbaik[1], False) if terbaik else None


def _split_gabungan_pendek(tok: str):
    """Return (hasil, ada_kata_fungsi) atau None kalau tidak yakin.
      a. dua kata fungsi           : 'ofthe' -> 'of the', 'thatthe' -> 'that the'
      b. kata fungsi di depan      : 'apositive' -> 'a positive', 'Thepurpose' -> 'The purpose'
      c. kata fungsi di belakang   : 'performanceon' -> 'performance on', 'enrichthe' -> 'enrich the'
      d. dua kata isi yang umum    : 'hotelemployees' -> 'hotel employees' (hanya utk dokumen menempel)
    Tidak pernah memotong jadi potongan aneh ('male a ted', 'be tan in', 'comp a ration').
    Huruf kapital di awal ('Thepurpose') dipertahankan."""
    if zipf_frequency is None:                 # tanpa penjaga wordfreq, tahap ini dimatikan (terlalu berisiko)
        return None
    kapital = tok[:1].isupper() and tok[1:].islower()
    low = tok.lower()
    if not (tok.islower() or kapital) or len(low) < 4 or low in KECUALI_BAWAAN:
        return None
    # dua kata fungsi ('thatthe', 'theon') dicek SEBELUM kamus: bentuk salah ini sering muncul di web
    # sehingga wordfreq kadang 'mengenalnya'
    if tok.islower() and zipf_frequency(low, "en") < 3.5:      # 'within' (5.4), 'into', 'onto' = kata sungguhan
        for i in range(1, len(low)):
            if low[:i] in KATA_FUNGSI and low[i:] in {"the", "this", "that", "its", "their"}:
                return f"{low[:i]} {low[i:]}", True        # 'ofthe', 'thatthe' (bukan 'hasan', 'anon', 'toto')
    if kata_dikenal(low):
        return None
    hasil = _split_bawah(low)
    if hasil and kapital:
        hasil = (hasil[0][0].upper() + hasil[0][1:], hasil[1])
    return hasil


CAMEL_RE = re.compile(r"(?<![#@\w])([A-Za-z][a-z]{2,})([A-Z][a-z]{2,})(?![\w])")   # 'HomeEdition', 'environmentKeywords'


def _pisah_camel(t: str, n: list) -> str:
    """'HomeEdition' -> 'Home Edition', 'environmentKeywords' -> 'environment Keywords'.
    Hanya kalau gabungannya bukan kata/merek yang dikenal (PowerPoint, YouTube, LinkedIn tetap utuh)."""
    if zipf_frequency is None:
        return t

    def ganti(m):
        a, b = m.group(1), m.group(2)
        if kata_dikenal(a + b) or (a + b).lower() in KECUALI_BAWAAN:
            return m.group(0)
        if zipf_frequency(a.lower(), "en") >= 3.0 and zipf_frequency(b.lower(), "en") >= 3.0:
            n[0] += 1
            LOG_PERUBAHAN.setdefault(m.group(0), [f"{a} {b}", 0])[1] += 1
            return f"{a} {b}"
        return m.group(0)
    return CAMEL_RE.sub(ganti, t)


def pisah_kata_menempel(t: str):
    """Return (teks, n_diperbaiki).
    1. rangkaian huruf >= 20 ('ecommerceplatformsareoneof...') -> dipisah (kecuali #hashtag / @mention)
    2. camelCase yang bukan merek ('HomeEdition', 'environmentKeywords')
    3. gabungan pendek (lihat _split_gabungan_pendek); gabungan dua kata ISI hanya dipisah kalau dokumennya
       terbukti menempel."""
    if wordninja is None:
        return t, 0
    n = [0]

    def ganti(m):
        if m.start() > 0 and t[m.start() - 1] in "#@":
            return m.group(0)                        # '#TolakDivaksinSinovac' dibiarkan
        if kata_dikenal(m.group(0)):
            return m.group(0)                        # kata panjang yg sah
        n[0] += 1
        baru = _pisah_satu(m.group(0))
        LOG_PERUBAHAN.setdefault(m.group(0), [baru, 0])[1] += 1
        return baru
    t = GLUED_RE.sub(ganti, t)
    t = _pisah_camel(t, n)

    token_re = r"(?<![#@\w])[A-Za-z]{4,19}(?![\w])"          # boleh bersebelahan dgn '-': 'thepaper-based'
    kandidat = {}                                # asli -> (hasil, ada_kata_fungsi)
    for m in re.finditer(token_re, t):
        if m.group(0) not in kandidat:
            hasil = _split_gabungan_pendek(m.group(0))
            if hasil:
                kandidat[m.group(0)] = hasil
    n_fungsi = sum(1 for _, f in kandidat.values() if f)
    dokumen_menempel = n[0] > 0 or n_fungsi >= MIN_GABUNGAN_FUNGSI or \
        (n_fungsi >= 1 and len(kandidat) >= 3) or len(kandidat) >= 4
    for asli, (baru, fungsi) in kandidat.items():
        if not (fungsi or dokumen_menempel):     # 'gridshell', 'neurohormonal' di dokumen normal -> dibiarkan
            continue
        t2, k = re.subn(rf"(?<![#@\w]){asli}(?![\w])", baru, t)
        if k:
            t = t2
            n[0] += 1
            LOG_PERUBAHAN.setdefault(asli, [baru, 0])[1] += k
    if dokumen_menempel:
        # 'Level4' -> 'Level 4' (hanya kata umum; 'YOLOv4', 'km2', 'COVID19' aman di dokumen normal)
        t = re.sub(r"\b([A-Za-z]{3,})(\d{1,2})\b",
                   lambda m: f"{m.group(1)} {m.group(2)}" if zipf_frequency(m.group(1).lower(), "en") >= 3.0
                   else m.group(0), t)
    # 'e commerce' (hasil pisah) -> 'e-commerce', dst.
    t = E_PREFIX_RE.sub(lambda m: f"{m.group(1)}-{m.group(2)}", t)
    if n[0]:
        t = re.sub(r",(?=[A-Za-z])", ", ", t)    # 'respondents,namely' -> 'respondents, namely'
        t = re.sub(r"\b([a-z]{2,})(\d+)([a-z]{3,})\b", r"\1 \2 \3", t)   # 'as200respondents' -> 'as 200 respondents' (km2, m3 aman)
    return t, n[0]


URL_RE = re.compile(r"https?://\S+|www\.\S+|\bdoi:\s*\S+|\b10\.\d{4,9}/\S+", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")   # 'mAP@0.50' BUKAN email
# "Abstract:" / "ABSTRACT" / "Abstract This study..." di awal -> buang. TIDAK kena "Abstraction ..."
# atau "Abstract art is ..." (kata utuh + harus diikuti tanda baca atau huruf KAPITAL).
PEMBUKA_RE = re.compile(r"^\s*(?:\.{2,}|…)?\s*(?i:abstract|abstrak)\b(?:\s*[:.—–\-]\s*|\s+(?=[A-Z])|\s*$)")


def bersihkan_word(t: str) -> str:
    m = re.search(r"@font-face|/\*\s*Style Definitions|table\.Mso|mso-[\w-]+\s*:|font-family\s*:"
                  r"|\b\d+(?:\.\d+)?pt\s*;", t)
    if m and t.rfind("}") > m.start():
        t = t[:m.start()] + " " + t[t.rfind("}") + 1:]
    t = re.sub(r"<[^>]{0,200}>", " ", t).replace("&nbsp;", " ")
    return t


def bersihkan(teks: str):
    """Return (teks_bersih, daftar_aturan_yang_kena)."""
    t = str(teks or "")
    kena = []
    if SAMPAH_RE.search(t):
        t = bersihkan_word(t)
        kena.append("word_html")
    # kata menempel dipisah DULU, supaya 'AbstractIntroduction' dsb. bisa dikenali aturan berikutnya
    t2, n_glued = pisah_kata_menempel(t)
    if n_glued:
        t = t2
        kena.append("kata_menempel")
    elif GLUED_RE.search(t) and wordninja is None:
        kena.append("kata_menempel_BELUM_dipisah")
    t2 = KOREKSI_RE.sub(lambda m: KOREKSI_EJAAN[m.group(1).lower()], t)
    if t2 != t:
        t = t2
        kena.append("koreksi_ejaan")
    # 3. kata kunci di bagian akhir (>= 50% panjang teks) -> potong sampai akhir
    m = None
    for m in KATAKUNCI_RE.finditer(t):
        pass
    if m and m.start() >= len(t) * 0.5:
        t = t[:m.start()]
        kena.append("kata_kunci")
    # 2. kalimat hak cipta/penerbit -> buang kalimatnya
    kal = pecah_kalimat(t)
    sisa = [k for k in kal if not HAKCIPTA_RE.search(k)]
    if len(sisa) < len(kal):
        t = " ".join(sisa)
        kena.append("hak_cipta")
    # 4. label abstrak terstruktur -> label saja
    t2 = LABEL_STRUKTUR_RE.sub("", t)
    if t2 != t:
        t = t2
        kena.append("label_struktur")
    # 5. URL/DOI/email
    t2 = TAUTAN_SISA_RE.sub(" ", EMAIL_RE.sub(" ", URL_RE.sub(" ", t)))
    if t2 != t:
        t = t2
        kena.append("url_email")
    # 6. pembuka
    t2 = PEMBUKA_RE.sub("", t)
    t2 = re.sub(r"^\s*(?:Introduction|Background)\s+(?=[A-Z])", "", t2)   # 'Introduction Morphometric ...'
    if t2 != t:
        t = t2
        kena.append("pembuka")
    # kalimat pertama dobel (salinan terpotong + salinan utuh): "X ... masyarak X ... masyarakat di ..."
    t = t.strip()
    awal = t[:40]
    if len(awal) == 40:
        ulang = t.find(awal, 40)
        if 40 <= ulang <= 600:
            depan = t[:ulang].strip()
            belakang = t[ulang:ulang + len(depan)]
            sama = next((i for i, (a, b) in enumerate(zip(depan, belakang)) if a != b), min(len(depan), len(belakang)))
            if sama >= 0.9 * len(depan):          # depan hampir identik dgn awal salinan kedua -> benar dobel
                t = t[ulang:]
                kena.append("awal_dobel")
    t2 = re.sub(r"^\s*(?:\.{2,}|…)\s*", "", t)          # elipsis di awal (teks terpotong)
    if t2 != t:
        t = t2
        kena.append("elipsis_awal")
    t = re.sub(r"([a-z]{2})\.([A-Z][a-z])", r"\1. \2", t)  # 'grow.In this' -> 'grow. In this'
    t = re.sub(r"\s+([,.;:])", r"\1", t)                  # spasi sebelum tanda baca (sisa URL/email)
    t = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t, kena


def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


def main():
    if not INPUT_CSV.exists():
        raise SystemExit(f"{INPUT_CSV} belum ada -> jalankan translate.py dulu.")
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    target = df["layak_topik"].apply(is_true) & (df["translate_status"] == "success")
    belum = df["layak_topik"].apply(is_true) & (df["translate_status"] != "success")
    if belum.any():
        print(f"[!] {int(belum.sum())} baris layak_topik belum sukses translate -> tidak ikut dibersihkan.")

    df["abstract_en_bersih"] = ""
    df["teks_topik"] = ""
    df["abstrak_rusak"] = False
    df["cleaning_notes"] = ""
    contoh, hitung = [], {}
    rusak_list = []
    for i in df.index[target]:
        asli = df.at[i, "abstract_en"]
        alasan = cek_rusak(asli, df.at[i, "title_en"])
        if alasan:
            # bukan abstrak -> diperlakukan seperti paper TANPA abstrak (tidak ikut topic modeling)
            df.at[i, "abstrak_rusak"] = True
            df.at[i, "cleaning_notes"] = f"abstrak_rusak: {alasan}"
            rusak_list.append(i)
            continue
        bersih, kena = bersihkan(asli)
        judul = re.sub(r"\s+", " ", str(df.at[i, "title_en"])).strip().rstrip(".")
        df.at[i, "abstract_en_bersih"] = bersih
        df.at[i, "teks_topik"] = f"{judul}. {bersih}" if judul else bersih
        df.at[i, "cleaning_notes"] = ";".join(kena)
        for k in kena:
            hitung[k] = hitung.get(k, 0) + 1
            if sum(1 for c in contoh if c["aturan"] == k) < 5:
                contoh.append({"aturan": k, "paper_id": df.at[i, "paper_id"],
                               "sebelum": asli, "sesudah": bersih,
                               "dibuang_kar": len(asli) - len(bersih)})

    df["layak_topik_final"] = target & ~df["abstrak_rusak"]
    if rusak_list:
        print(f"[!] {len(rusak_list)} 'abstrak' ternyata BUKAN abstrak -> layak_topik_final=False:")
        r = df.loc[rusak_list]
        print(r["cleaning_notes"].str.replace(r" \(\d+ penanda\)", "", regex=True).value_counts().to_string())
        for _, x in r.iterrows():
            print(f"    {x['paper_id']} [{x['cleaning_notes'][14:]}]: {str(x['abstract_en'])[:70]}")
    if wordninja is None:
        print("\n[!] wordninja belum terpasang -> kata menempel belum dipisah. Jalankan: pip install wordninja")
    if zipf_frequency is None:
        print("[!] wordfreq belum terpasang -> pemisahan gabungan pendek DIMATIKAN. Jalankan: pip install wordfreq")
    if LOG_PERUBAHAN:
        lg = pd.DataFrame([{"asli": a, "menjadi": b, "jumlah": n} for a, (b, n) in LOG_PERUBAHAN.items()])
        lg = lg.sort_values("jumlah", ascending=False)
        PERUBAHAN_CSV.parent.mkdir(parents=True, exist_ok=True)
        lg.to_csv(PERUBAHAN_CSV, index=False, encoding="utf-8-sig")
        print(f"\nKata menempel yang dipisah: {len(lg)} bentuk unik -> cek {PERUBAHAN_CSV}")
        print(f"  Salah pisah? Tulis kata ASLINYA di {KECUALI_TXT} (1 per baris) lalu jalankan ulang.")
    t = df[df["layak_topik_final"]]
    n_kata = t["abstract_en_bersih"].str.split().str.len()
    print(f"Dibersihkan: {int(target.sum())} paper | layak_topik_final: {int(df['layak_topik_final'].sum())}")
    print("Aturan yang kena (jumlah paper):")
    for k, v in sorted(hitung.items(), key=lambda x: -x[1]):
        print(f"  {k:15s}: {v}")
    pendek = t[n_kata < MIN_KATA_PERINGATAN]
    print(f"\nAbstrak bersih < {MIN_KATA_PERINGATAN} kata: {len(pendek)} (cek di file contoh; mungkin terpotong)")
    for _, r in pendek.iterrows():
        print(f"  {r['paper_id']} ({len(r['abstract_en_bersih'].split())} kata, notes: {r['cleaning_notes'] or '-'}): "
              f"{r['abstract_en_bersih'][:110]}")
        contoh.append({"aturan": "pendek", "paper_id": r["paper_id"], "sebelum": r["abstract_en"],
                       "sesudah": r["abstract_en_bersih"], "dibuang_kar": 0})
    print(f"Panjang abstrak bersih (kata): median {int(n_kata.median())}, min {int(n_kata.min())}, max {int(n_kata.max())}")

    CONTOH_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(contoh).to_csv(CONTOH_CSV, index=False, encoding="utf-8-sig")
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nContoh sebelum/sesudah: {CONTOH_CSV}\nOutput: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()