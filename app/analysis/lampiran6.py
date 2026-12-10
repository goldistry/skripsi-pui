"""
isi_lampiran6.py  (HANYA MEMBACA data; MENULIS salinan xlsx baru)
Mengisi sheet "Lampiran 6a" (34 topik) dan "Lampiran 6b" (bidang) di tabel_bab4_buku.xlsx.

Taruh tabel_bab4_buku.xlsx di folder yang sama dengan skrip ini, lalu jalankan dari folder analysis:
    python isi_lampiran6.py
Output: tabel_bab4_buku_lampiran6.xlsx (file asli tidak ditimpa)

Sumber:
- data/topik/skor_topik.csv      -> nama topik, jumlah dosen (kolom sdm), campuran, peringkat
- data/topik/dokumen_topik.csv   -> jumlah paper per topik (paper riset 2021–2025, sama dengan dasar skor)
- bidang_ringkas.csv (dicari di bawah data/) -> bidang tiap topik
"""
import sys
from copy import copy
from pathlib import Path

import openpyxl
import pandas as pd

SINI = Path(__file__).resolve().parent
BASE = next(p for p in [SINI, *SINI.parents] if (p / "data" / "topik").exists())
SKOR = BASE / "data" / "topik" / "skor_topik.csv"
DOK = BASE / "data" / "topik" / "dokumen_topik.csv"
XLSX = SINI / "tabel_bab4_buku.xlsx"
OUT = SINI / "tabel_bab4_buku_lampiran6.xlsx"


def ya(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "ya", "yes"])


def cari_kolom(df, *kata, wajib=True):
    for k in kata:
        for c in df.columns:
            if c.lower() == k:
                return c
    for k in kata:
        for c in df.columns:
            if k in c.lower():
                return c
    if wajib:
        sys.exit(f"Kolom {kata} tidak ditemukan. Kolom yang ada: {list(df.columns)}")
    return None


# ---------- data ----------
s = pd.read_csv(SKOR)
s["topik"] = pd.to_numeric(s["topik"], errors="coerce").astype(int)
s["campuran"] = ya(s["campuran"]) if "campuran" in s else False

d = pd.read_csv(DOK, low_memory=False)
d["topik"] = pd.to_numeric(d["topik"], errors="coerce")
d["tahun"] = pd.to_numeric(d["tahun"], errors="coerce")
d = d[d["topik"] >= 0]
semua = d.groupby("topik").size()
r = d[d["tahun"].between(2021, 2025)]
if "pkm" in r:
    r = r[~ya(r["pkm"])]
riset = r.groupby("topik").size()

kandidat = list((BASE / "data").rglob("bidang_ringkas.csv"))
if not kandidat:
    sys.exit("bidang_ringkas.csv tidak ditemukan di bawah data/. Isi kolom Bidang manual.")
b = pd.read_csv(kandidat[0])
print("bidang_ringkas.csv:", kandidat[0], "| kolom:", list(b.columns))
kt = cari_kolom(b, "topik", "topik_anggota", "anggota")
kb = cari_kolom(b, "bidang", "kode_bidang", "id_bidang", "klaster")
# Bentuk 1: satu baris per topik. Bentuk 2: satu baris per bidang dengan daftar topik.
if pd.to_numeric(b[kb], errors="coerce").notna().all():
    print("PERINGATAN: kode bidang berupa angka; diubah ke B1, B2, ... (angka+1). "
          "Cocokkan dengan nama bidang di Lampiran 6b sebelum dipakai.")
if pd.to_numeric(b[kt], errors="coerce").notna().all():
    peta = dict(zip(b[kt].astype(int), b[kb]))
else:
    peta = {}
    for _, row in b.iterrows():
        for t in str(row[kt]).replace("T", "").replace(";", ",").split(","):
            if t.strip().isdigit():
                peta[int(t)] = row[kb]


def kode_bidang(v):
    v = str(v).strip()
    return v if v.upper().startswith("B") else f"B{int(float(v)) + 1}" if v.replace(".", "").isdigit() else v


s["bidang"] = s["topik"].map(peta).map(kode_bidang)
if s["bidang"].isna().any():
    print("PERINGATAN: topik tanpa bidang:", s.loc[s["bidang"].isna(), "topik"].tolist())
s["n_riset"] = s["topik"].map(riset).fillna(0).astype(int)
s["n_semua"] = s["topik"].map(semua).fillna(0).astype(int)
s = s.sort_values("topik")

# ---------- tulis ----------
wb = openpyxl.load_workbook(XLSX)


def isi(ws, baris_awal, baris_data):
    gaya = [ws.cell(baris_awal, c) for c in range(1, ws.max_column + 1)]
    ws.delete_rows(baris_awal, ws.max_row - baris_awal + 1)
    for i, nilai in enumerate(baris_data):
        for c, v in enumerate(nilai, start=1):
            sel = ws.cell(baris_awal + i, c, v)
            g = gaya[c - 1]
            sel.font, sel.border, sel.alignment = copy(g.font), copy(g.border), copy(g.alignment)
            sel.fill = copy(g.fill)


ws = wb["Lampiran 6a"]
ws.cell(3, 3).value = "Jumlah Paper Riset 2021–2025"
isi(ws, 4, [[f"T{t.topik}", t.nama, t.n_riset, int(t.sdm), t.bidang, "Ya" if t.campuran else "Tidak"]
            for t in s.itertuples()])
n = 4 + len(s)
ws.cell(n, 1).value = ("Catatan: jumlah paper dihitung pada paper riset bertopik terbitan 2021–2025, "
                       "sama dengan dasar skor; jumlah dosen sama dengan nilai Kriteria SDM. "
                       "Topik diurutkan menurut nomor.")
ws.cell(n, 1).font = copy(ws.cell(4, 1).font)

ws = wb["Lampiran 6b"]
catatan = ws.cell(ws.max_row, 2).value
nama_b = {ws.cell(r_, 1).value: ws.cell(r_, 2).value for r_ in range(4, ws.max_row + 1)}
rows = []
for kode in sorted(s["bidang"].dropna().unique(), key=lambda x: (len(str(x)), str(x))):
    anggota = ", ".join(f"T{t}" for t in s.loc[s["bidang"] == kode, "topik"])
    rows.append([kode, nama_b.get(kode, "[ISI nama bidang]"), anggota])
rows.append(["Catatan", catatan, ""])
isi(ws, 4, rows)

wb.save(OUT)
print(f"\nTersimpan: {OUT}")
print(f"Total paper riset 2021–2025 bertopik: {s['n_riset'].sum()} | semua tahun: {s['n_semua'].sum()}")
print(s[["topik", "nama", "n_riset", "n_semua", "sdm", "bidang"]].to_string(index=False))