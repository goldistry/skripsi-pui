# Google Scholar Scraper — Dosen Universitas Kristen Petra

## Instalasi

```bash
pip install undetected-chromedriver selenium
```

> **Catatan:** Script ini butuh **Google Chrome** terinstall di komputer.
> `undetected-chromedriver` akan otomatis download ChromeDriver yang sesuai.

---

## Struktur Folder

```
project/
├── scrape_scholar.py          ← script utama
├── requirements.txt
├── data/
│   └── dosen_petra_clean_1.csv ← file input
└── output/                     ← dibuat otomatis
    ├── papers_all.csv          ← hasil (bisa dibuka Excel)
    ├── papers_all.json         ← hasil (untuk ML)
    ├── checkpoint.json         ← progress tracker (JANGAN dihapus)
    ├── no_profile.txt          ← dosen tanpa Google Scholar profile
    └── scraper.log             ← log lengkap
```

---

## Cara Pakai

### Skenario 1 — Test (10 dosen pertama)
```bash
python scrape_scholar.py --skenario 1 --limit 10
```
Gunakan ini dulu untuk memastikan script berjalan normal sebelum scrape semua.
Tidak pakai checkpoint (selalu mulai dari awal).

### Skenario 2 — Batch per Jurusan
```bash
# Satu jurusan spesifik:
python scrape_scholar.py --skenario 2 --jurusan "Civil Engineering"

# Semua jurusan, satu per satu (dengan checkpoint otomatis):
python scrape_scholar.py --skenario 2
```
Kalau dihentikan (Ctrl+C), tinggal jalankan perintah yang sama dan
script otomatis lanjut dari dosen yang belum selesai.

### Skenario 3 — Full Semua Dosen
```bash
python scrape_scholar.py --skenario 3
```
Scrape semua 643 dosen sekaligus. Bisa jalan berjam-jam.
Checkpoint otomatis aktif — aman dihentikan kapan saja.

### Reset Checkpoint (mulai dari awal)
```bash
python scrape_scholar.py --skenario 3 --reset-checkpoint
```

---

## Output CSV (papers_all.csv)

| Kolom | Keterangan |
|---|---|
| jurusan | Jurusan dosen |
| nama_dosen | Nama dosen |
| posisi | Jabatan di jurusan |
| judul | Judul paper |
| pengarang | Daftar pengarang |
| tanggal_terbit | Tahun/tanggal terbit |
| jurnal | Nama jurnal |
| jilid | Volume jurnal |
| terbitan | Issue/nomor jurnal |
| deskripsi | Abstrak paper |
| total_kutipan | Jumlah sitasi |
| scholar_profile_url | URL profile Google Scholar dosen |
| paper_url | URL halaman detail paper |
| scraped_at | Waktu scraping |

---

## Tips Anti-Block

- Jangan ubah `DELAY_MIN` dan `DELAY_MAX` terlalu kecil
- Kalau muncul CAPTCHA, hentikan script dan tunggu 1–2 jam
- Skenario 2 (per jurusan) lebih aman karena ada jeda natural antar jurusan
- Jalankan di waktu off-peak (malam hari) kalau bisa
- Browser akan terbuka terlihat (bukan headless) — biarkan saja, jangan disentuh

---

## Dosen Tanpa Profile

Dosen yang tidak ditemukan profile-nya dicatat di `output/no_profile.txt`.
Format: `timestamp | jurusan | nama_dosen | alasan`

Kemungkinan penyebab:
- Dosen belum punya akun Google Scholar
- Nama terlalu umum (misal: "Andi", "Antoni") sehingga tidak ketemu
- Nama dosen di CSV berbeda dengan nama di Google Scholar
