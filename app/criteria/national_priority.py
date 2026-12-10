"""
national_priority.py   v1.0 (10 Nov 2026)
Taruh di: app/criteria/national_priority.py

KRITERIA KESELARASAN PRIORITAS NASIONAL - tahap data.
Sumber: Panduan Penelitian dan Pengabdian kepada Masyarakat Tahun 2026 (-rev), lampiran topik prioritas
(halaman PDF 201-219). Daftar topik sudah ada di data/prioritas_nasional/prioritas_nasional.csv
(hasil OCR dari cetakan halaman itu, sudah dicek visual).

MODE
  python national_priority.py cek
      -> apakah PDF lengkap punya lapisan teks? + info sampul (untuk sitasi) + halaman tabel ditemukan di mana.
         Output pendek, cukup di-copy ke chat.
  python national_priority.py banding
      (hanya kalau 'cek' bilang PDF berteks)
      -> ambil tabel langsung dari teks PDF, bandingkan dengan prioritas_nasional.csv (hasil OCR).
         Output: data/prioritas_nasional/banding_pdf_vs_ocr.csv (HANYA baris yang beda; file kecil).

Butuh: pip install pdfplumber
"""

import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

# ─────────────────────────────────────────────
# PENGATURAN
# ─────────────────────────────────────────────
HAL_DARI, HAL_SAMPAI = 201, 219          # nomor halaman PDF (bukan nomor tercetak), inklusif
MIN_HURUF = 200                          # di bawah ini per halaman = dianggap gambar/scan


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
PDF = (BASE_DIR / "draft" / "PENELITIAN PRIORITAS PEMERINTAH"
       / "Panduan Penelitian dan Pengabdian kepada Masyarakat Tahun 2026 -rev.pdf")
DIR_P = BASE_DIR / "data" / "prioritas_nasional"
F_CSV = DIR_P / "prioritas_nasional.csv"
F_PDF_CSV = DIR_P / "prioritas_dari_pdf.csv"
F_BANDING = DIR_P / "banding_pdf_vs_ocr.csv"


def buka():
    try:
        import pdfplumber
    except ImportError:
        raise SystemExit("Belum ada pdfplumber: pip install pdfplumber")
    if not PDF.exists():
        raise SystemExit(f"PDF tidak ditemukan:\n  {PDF}")
    return pdfplumber.open(PDF)


def rapi(x) -> str:
    return re.sub(r"\s+", " ", str(x or "")).strip()


def norm(x) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x or "").lower())


# ─────────────────────────────────────────────
# 1. cek
# ─────────────────────────────────────────────
def cek():
    with buka() as pdf:
        n = len(pdf.pages)
        print(f"PDF: {PDF.name} | {n} halaman\n")
        print("=== SAMPUL / HALAMAN DEPAN (untuk sitasi) ===")
        for i in range(min(4, n)):
            t = [rapi(b) for b in (pdf.pages[i].extract_text() or "").splitlines() if rapi(b)]
            print(f"-- hal PDF {i + 1}: " + (" | ".join(t[:12]) if t else "(tanpa teks)"))
        print(f"\n=== HALAMAN {HAL_DARI}-{HAL_SAMPAI} ===")
        berteks = 0
        for i in range(HAL_DARI - 1, min(HAL_SAMPAI, n)):
            t = pdf.pages[i].extract_text() or ""
            ada = len(t.strip()) >= MIN_HURUF
            berteks += ada
            angka = re.findall(r"\b(\d{2,3})\b", t.splitlines()[-1]) if t.strip() else []
            tabel = "ya" if "Topik Riset" in t else "-"
            print(f"  PDF {i + 1}: huruf={len(t.strip()):5d} | header 'Topik Riset'={tabel} | "
                  f"no. tercetak={angka[-1] if angka else '?'}")
        total = min(HAL_SAMPAI, n) - HAL_DARI + 1
        if berteks == 0:
            print("\nKESIMPULAN: halaman tabel TIDAK punya lapisan teks (scan). "
                  "prioritas_nasional.csv (OCR) dipakai apa adanya. Mode 'banding' tidak perlu.")
            return
        print(f"\nKESIMPULAN: {berteks}/{total} halaman berteks -> jalankan: python national_priority.py banding")
        # pastikan rentang halaman benar (file -rev bisa bergeser)
        lain = [i + 1 for i in range(n) if not (HAL_DARI - 1 <= i < HAL_SAMPAI)
                and "Topik Riset" in (pdf.pages[i].extract_text() or "")]
        if lain:
            print(f"[!] Header 'Topik Riset' juga ada di halaman PDF {lain} -> cek apakah HAL_DARI/HAL_SAMPAI perlu digeser.")


# ─────────────────────────────────────────────
# 2. banding
# ─────────────────────────────────────────────
def ambil_tabel() -> pd.DataFrame:
    rows, b, t = [], "", ""
    with buka() as pdf:
        for i in range(HAL_DARI - 1, min(HAL_SAMPAI, len(pdf.pages))):
            for tab in pdf.pages[i].extract_tables():
                for r in tab:
                    sel = [rapi(c) for c in r]
                    gabung = " ".join(sel)
                    if "Definisi" in gabung or "Indikator" in gabung:     # tabel TKT -> berhenti
                        return pd.DataFrame(rows)
                    if "Topik Riset" in gabung or len(sel) < 3:          # baris header
                        continue
                    bid, tem, top = sel[-3:]
                    b, t = bid or b, tem or t
                    if not top:
                        continue
                    if rows and top[0].islower():                       # topik terpotong ganti halaman
                        rows[-1]["topik"] += " " + top
                        continue
                    rows.append({"bidang": b, "tema": t, "topik": top, "hal_pdf_asli": i + 1})
    return pd.DataFrame(rows)


def mirip(x, pilihan):
    best, skor = "", 0.0
    for p in pilihan:
        s = SequenceMatcher(None, norm(x), norm(p)).ratio()
        if s > skor:
            best, skor = p, s
    return best, round(skor, 3)


def banding():
    if not F_CSV.exists():
        raise SystemExit(f"Belum ada {F_CSV} (taruh file prioritas_nasional.csv dari chat di sana)")
    p = ambil_tabel()
    if p.empty:
        raise SystemExit("Tidak ada tabel terbaca dari PDF. Jalankan 'cek' dulu.")
    p.to_csv(F_PDF_CSV, index=False, encoding="utf-8-sig")
    o = pd.read_csv(F_CSV, dtype=str, keep_default_na=False)
    beda = []
    for r in p.itertuples():
        m, s = mirip(r.topik, o["topik"])
        if s < 1:
            beda.append({"arah": "pdf->ocr", "teks_pdf": r.topik, "teks_ocr_terdekat": m, "kemiripan": s,
                         "hal_pdf_asli": r.hal_pdf_asli})
    for r in o.itertuples():
        m, s = mirip(r.topik, p["topik"])
        if s < 0.9:
            beda.append({"arah": "ocr->pdf", "teks_pdf": m, "teks_ocr_terdekat": r.topik, "kemiripan": s,
                         "hal_pdf_asli": ""})
    for col in ("bidang", "tema"):
        for x in sorted(set(p[col]) - set(o[col])):
            m, s = mirip(x, set(o[col]))
            beda.append({"arah": f"{col}", "teks_pdf": x, "teks_ocr_terdekat": m, "kemiripan": s,
                         "hal_pdf_asli": ""})
    d = pd.DataFrame(beda).sort_values("kemiripan") if beda else pd.DataFrame()
    d.to_csv(F_BANDING, index=False, encoding="utf-8-sig")
    po = d[d["arah"] == "pdf->ocr"] if len(d) else d
    print(f"Baris dari PDF: {len(p)} | baris OCR: {len(o)}")
    print(f"Topik identik: {len(p) - len(po)} | beda kecil (>=0.9): {(po['kemiripan'] >= 0.9).sum() if len(po) else 0}"
          f" | beda besar (<0.9): {(po['kemiripan'] < 0.9).sum() if len(po) else 0}")
    print(f"Bidang/tema beda: {len(d[d['arah'].isin(['bidang', 'tema'])]) if len(d) else 0}")
    print(f"-> {F_BANDING.name} ({len(d)} baris). Kirim file ini ke chat (kecil).")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "cek":
        cek()
    elif mode == "banding":
        banding()
    else:
        raise SystemExit("pakai: python national_priority.py cek | banding")