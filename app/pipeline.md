# Urutan Pipeline dan Kapan Harus Diulang

Semua skrip dijalankan dari folder `app\`. Prinsipnya: tahap yang mengubah TEKS (judul/abstrak) memaksa tahap teks berikutnya diulang; tahap yang hanya menambah PENANDA (kolom True/False) cukup diulang dari tahap penanda itu sendiri.

## Urutan

1. Pengumpulan dan verifikasi: fetch OpenAlex, scrape Garuda, Scopus, filter/verifikasi penulis.
2. Merge tiga sumber: `merge_three_sources.py` menghasilkan `corpus_gabungan.csv`.
3. Tier: `enrich_tier_corpus.py` (CiteScore Scopus + lookup SINTA untuk SEMUA baris yang tier SINTA-nya masih kosong, termasuk paper OpenAlex/Scopus), lalu `perbaiki_sinta_garuda.py`. Hasil: `corpus_gabungan_tier.csv`.
4. Deteksi bahasa: `lang_detection.py` (+ `cek_bilingual.py`, `check_label_language.py`) menghasilkan `corpus_bahasa.csv`.
5. Translasi: `translate.py` menghasilkan `corpus_translated.csv`.
6. Cleaning teks: `clean_text.py` menghasilkan `corpus_siap_topik.csv` (file ini DITULIS ULANG setiap kali dijalankan, semua penanda hilang).
7. Penanda tipe publikasi: `mark_pubType.py` (menambah kolom ke `corpus_siap_topik.csv`).
8. Penanda jurnal: `mark_journal.py` (jurnal internal Petra + jurnal mahasiswa, dari `jurnal_internal_petra.csv`). Kata Kita ikut dikecualikan sebagai jurnal mahasiswa (keputusan 2 Okt 2026).
9. Penanda atribusi: `mark_attribute.py` (dari `data/review/keputusan_atribusi.csv`: hapus dosen yang salah atribusi/homonim, hitung ulang prodi, tandai paper tanpa dosen Petra dan duplikat sebagai `atribusi_dikecualikan`).
   Langkah 7-9 sengaja dibiarkan tiga skrip terpisah (keputusan 3 Okt 2026): tiap tahap punya laporan dan backup sendiri, dan bisa diulang sendiri.
10. Embedding: `embed_specter2.py` (pakai cache; hanya teks yang berubah yang di-embed ulang).
11. Topic modeling: `topic_modeling.py` (MODE bandingkan, intip, final), lalu `uji_stabilitas.py`, `compare_embedding.py`, `rinci_lintas_model.py`, `profil_klaster.py`.
12. Analisis/EDA (hanya membaca): `eda_korpus.py`, `check_single_source.py`, `cek_atribusi_penulis.py`, `cek_paper_dosen.py`, `cek_profil_garuda.py`, `evaluasi_terjemahan.py`.

## Kalau ada yang berubah, ulang dari mana

- Daftar jurnal (`jurnal_internal_petra.csv`) diubah: ulang dari langkah 8, lalu 9 dan 11. Teks tidak berubah, jadi translasi dan embedding tidak perlu diulang.
- Keputusan atribusi diubah: ulang langkah 9, lalu 11.
- Aturan tipe publikasi diubah: ulang dari langkah 7, lalu 8, 9, 11.
- Aturan cleaning diubah: ulang langkah 6 sampai 11 (embedding hanya menghitung teks yang berubah).
- Label bahasa atau translasi diubah: ulang langkah 5 sampai 11 (translate dan embedding memakai cache).
- Data publikasi bertambah atau aturan pencocokan penulis diperbaiki: ulang dari langkah 2. Semua tahap berikutnya memakai cache berbasis teks.

## Pengaman yang sudah ada

- `topic_modeling.py` berhenti kalau kolom `tipe_dikecualikan` atau `jurnal_mahasiswa` belum ada (langkah 7 atau 8 terlewat setelah `clean_text.py`), dan memberi peringatan kalau `atribusi_dikecualikan` belum ada (langkah 9 terlewat).
- `topic_modeling.py` berhenti kalau ada paper yang belum punya embedding (langkah 10 perlu diulang).
- Semua skrip penanda membuat backup sebelum menimpa file dan punya mode DRY_RUN.
- `mark_attribute.py` menyimpan `dosen_cocok_asli` dan `prodi_asli`, jadi aman dijalankan ulang.

## Hasil cek data (2 Okt 2026)

- Duplikat lintas sumber (`check_single_source.py`): 304 pasangan kandidat, tidak ada duplikat sejati (254 pasangan DOI berbeda, sisanya beda judul/venue). Merge aman.
- Atribusi penulis: homonim ditemukan pada Meilinda (Garuda, ~22 paper) dan Rudy Setiawan (Garuda, ~32 paper), Dewi Pertiwi (3 paper struktur beton di OpenAlex), plus 3 entri ganda Willyanto di OpenAlex. Total 59 salah atribusi + 3 duplikat, 62 paper dikecualikan. Roy Setiawan: paper Scopus di luar bidang tetap dihitung (tercatat berafiliasi Petra), dicatat sebagai keterbatasan.
- `cek_profil_garuda.py`: tidak ada dosen lain yang profil Garuda-nya tercampur. 91% paper terverifikasi afiliasinya lewat OpenAlex/Scopus.

## Kalau ada alias nama dosen baru (mis. Yulia -> Yulia Kendengis, Amelia -> Amelia Sugondo, 3 Okt 2026)

Dosen bernama 1 kata di Dosen.csv hanya cocok dengan penulis bernama 1 kata, jadi paper atas nama lengkapnya terlewat di semua sumber. Nama lengkap ini bisa terlihat dari profil Google Scholar dosen. Cara menambahkannya tanpa menggeser seluruh korpus:

1. Tambah baris di `data/dosen/dosen_alias.csv` (Nama, alias_publikasi, sumber).
2. OpenAlex: `tambah_openalex_alias.py` (sefolder dengan fetch_openalex.py). Hanya menambah paper yang melibatkan dosen alias-baru dan terbit sampai tanggal pengambilan data lama; paper lama hanya diperbarui kolom dosennya. Hasil: `data_publikasi_petra_<timestamp>_tambah_alias.csv`, otomatis dipakai merge. (Run 3 Okt: 4 paper baru, 8 diperbarui.)
3. Garuda: `retrieve_garuda_tambahan.py` (SCAN_ULANG_NAMA_1_KATA = False, MASTER_LAMA = master terbaru), lalu `filter_garuda_petra.py`, `verify_unknown_openalex.py`, `extract_garuda_petra.py`.
4. Scopus: review manual tidak diulang. `tambah_scopus_alias.py` mengubah baris Scopus BUANG menjadi PETRA hanya kalau DOI-nya sama dengan paper OpenAlex alias-baru (Scopus menulis nama sebagai "Kendengis Y.", jadi OpenAlex dipakai sebagai bukti), lalu `extract_scopus_petra.py`.
5. Ulang dari merge sampai topic modeling (langkah 2 sampai 11 di atas). Deteksi bahasa, translasi, tier, dan embedding memakai cache, jadi hanya paper baru yang diproses. (Merge 3 Okt: 2869 paper unik.) 