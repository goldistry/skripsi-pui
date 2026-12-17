# PIPELINE — Analisis Kandidat PUI UK Petra

Dokumen ini menjelaskan fungsi setiap skrip, urutan menjalankannya, cara menjalankannya, dan apa yang perlu disiapkan bila pipeline dijalankan ulang oleh orang lain atau dijalankan rutin setiap tahun.

- Disusun dari isi repo `goldistry/skripsi-pui`, commit `cf07aeb` (13 Des 2026).
- Dokumen ini menggantikan `app/pipeline.md` lama. File lama masih memakai nama skrip sebelum di-rename, misalnya `perbaiki_sinta_garuda.py`, `uji_stabilitas.py`, dan `profil_klaster.py`.

---

## 1. Gambaran besar (1 menit, untuk sidang)

```
 TAHAP 1-2   Kumpulkan & verifikasi        OpenAlex + Garuda + Scopus  ->  hanya paper dosen aktif Petra
 TAHAP 3     Gabung + tier jurnal          3 sumber -> 1 korpus (2.869 paper unik), tier Scopus/SINTA
 TAHAP 4     Bahasa & terjemahan           deteksi bahasa (Gemini) -> terjemahkan ke Inggris (Gemini)
 TAHAP 5     Bersihkan + tandai            buang boilerplate; tandai tipe, jurnal mahasiswa, salah atribusi, PkM
 TAHAP 6     Embedding                     SPECTER2 dan E5 (e5-base-v2, awalan "query: ")
 TAHAP 7     Pemilihan model (sekali)      5 model x 20 UMAP, penilaian buta, HDBSCAN vs K-Means
 TAHAP 8     Topik final                   E5 -> UMAP (nn15, 32 d) -> HDBSCAN (mcs15, ms5) -> 34 topik
 TAHAP 9     Data kriteria                 profil 85 PUI, 329 prioritas nasional, tren OpenAlex, sitasi Scholar
 TAHAP 10    Skor AHP + laporan            6 ukuran -> persentil -> bobot pakar -> peringkat + uji kekokohan
 TAHAP 11    Gambar & tabel buku           Bab 3, 4, 5, slide, lampiran
```

Prinsip yang dipakai di seluruh pipeline:

1. **Tandai, jangan hapus.** Paper yang tidak dipakai diberi kolom penanda (`tipe_dikecualikan`, `jurnal_mahasiswa`, `atribusi_dikecualikan`, `pkm`). Barisnya tetap ada di file.
2. **Aturan ditulis sebelum hasil dilihat.** File `aturan_*.txt` dan `KEPUTUSAN_10NOV2026.md` diberi tanggal.
3. **Semua langkah mahal memakai cache.** Panggilan Gemini, embedding, UMAP, dan lookup SINTA/Scopus disimpan, sehingga hanya data baru yang diproses ulang.
4. **Keputusan manual disimpan sebagai file CSV di `data/review/`.** Keputusan tidak diedit langsung di korpus, sehingga bisa diaudit dan diterapkan ulang.

---

## 2. Persiapan lingkungan

| Kebutuhan | Keterangan |
|---|---|
| Python | Versi yang dipakai belum tercatat di repo. `requirements_final.txt` memuat pandas 3.0.5, dan pandas 3 butuh Python 3.11 ke atas *(Medium confidence, cek dengan `python --version` di laptop)*. |
| Paket | `pip install -r requirements_final.txt`. File ini ber-encoding UTF-16 (hasil `pip freeze` di PowerShell). pip biasanya tetap bisa membacanya, tetapi lebih aman disimpan ulang sebagai UTF-8. Paket berikut **belum ada** di file itu: `kneed` (grid_embedding, kurva siku), `krippendorff` (opsional), `unbabel-comet` (hanya evaluasi terjemahan). |
| Data NLTK | `python -c "import nltk; nltk.download('wordnet')"` (dipakai lemmatisasi label topik). |
| fastText | `models/lid.176.ftz` sudah ada di repo (validasi bahasa). |
| Model Hugging Face | Terunduh otomatis saat pertama dipakai: `allenai/specter2_base` + adapter, `intfloat/e5-base-v2`, dan model pembanding. Butuh internet dan beberapa GB ruang disk. |
| File `.env` di root repo | `GEMINI_API_KEY` (boleh `GEMINI_API_KEY_1`, `_2`, dst. untuk rotasi), `SCOPUS_API_KEY`, `OPENALEX_API_KEY`, `SCRAPEDO_TOKEN`, `HF_TOKEN` (opsional). File ini **tidak** di-commit (`.gitignore`). |

**Cara menjalankan skrip.** Semua skrip mencari root proyek sendiri, yaitu folder yang berisi `data/dosen/Dosen.csv`. Karena itu skrip bisa dijalankan dari root repo, misalnya:

```powershell
python app/preprocessing/merge/merge_three_sources.py
python app/topic_modeling/topic_modeling.py model=e5q
```

Ada dua cara mengatur skrip:

- **Argumen** `kunci=nilai` atau kata mode, misalnya `model=specter2` atau `ambil`.
- **Konstanta di bagian atas file**, misalnya `MODE = "final"`, `DRY_RUN = False`, `APPLY = False`. Konstanta diubah dengan mengedit file sebelum dijalankan.

Legenda kolom "Jenis" di tabel berikut:

- **[UTAMA]** wajib dijalankan
- **[API]** butuh API key, kuota, atau biaya
- **[MANUAL]** butuh isian manusia
- **[CEK]** hanya membaca dan membuat laporan; korpus tidak diubah
- **[SEKALI]** sudah dijalankan untuk skripsi; tidak perlu diulang pada pemakaian rutin

---

## 3. Urutan menjalankan

### Tahap 1 — Pengumpulan data publikasi

| # | Skrip | Fungsi | Output | Jenis |
|---|---|---|---|---|
| 1.1 | `app/data_collection/final/fetch_openalex.py` | Ambil semua karya berafiliasi Petra dari OpenAlex, lalu langsung saring hanya yang penulisnya cocok dengan dosen aktif (`Dosen.csv` + `dosen_alias.csv`, lewat `utils/dosen_matcher.py`). | `data/publikasi/openalex/data_publikasi_petra_<waktu>.csv` | UTAMA, API |
| 1.2 | `app/data_collection/final/add_openalex_alias.py` | Hanya bila ada alias nama dosen baru. Menambah paper dosen alias tanpa menarik ulang seluruh data. | `..._plus_alias.csv` | opsional |
| 1.3 | `app/data_collection/garuda/retrieve_garudaData.py` | Scrape profil Garuda per dosen, termasuk tier SINTA historis jurnal. | `data/publikasi/garuda/MASTER_GARUDA_SINTA_FINAL_<waktu>.csv` | UTAMA, scraping |
| 1.4 | `app/data_collection/garuda/retrieve_garuda_tambahan.py` | Scrape tambahan untuk alias dan nama 1 kata saja; profil lama dilewati. | master Garuda baru | opsional |
| 1.5 | `app/data_collection/retrieve_scopusData.py` | Tarik publikasi Scopus berdasarkan AF-ID Petra. | `data/publikasi/scopus/scopus_master_pcu_<waktu>.csv` | UTAMA, API |
| 1.6 | (tidak ada di repo) | Membuat `scopus_enriched.csv`, yaitu data Scopus + daftar penulis lengkap dari OpenAlex (`penulis_openalex`). File hasilnya ada, tetapi **skrip pembuatnya tidak ditemukan** di repo. | `data/publikasi/scopus/scopus_enriched.csv` | perlu dicari |

### Tahap 2 — Verifikasi penulis per sumber

**Garuda.** Garuda dicari berdasarkan nama, jadi rawan homonim (nama sama, orang berbeda).

| # | Skrip | Fungsi | Output | Jenis |
|---|---|---|---|---|
| 2.1 | `app/preprocessing/cleaning_data/garuda/1_filter_garuda_petra.py` | Beri status PETRA / REVIEW_UNKNOWN / REVIEW_LAIN / BUANG berdasarkan kecocokan nama dan afiliasi profil Garuda. | `garuda_filtered_status.csv` | UTAMA |
| 2.2 | `.../garuda/2_verify_unknown_openalex.py` | Status yang belum PETRA dicek silang ke OpenAlex. Paper dikonfirmasi hanya jika penulis yang namanya cocok **sendiri** berafiliasi Petra. | `garuda_openalex_verified.csv` | UTAMA, API |
| 2.3 | `.../garuda/3_extract_garuda_petra.py` | Ambil yang berstatus akhir Petra. | `garuda_petra_only_2.csv` | UTAMA |
| – | `.../garuda/verify_garuda_analysis.py` | Rincian alasan BUANG + sampel untuk cek manual. | `data/review/...` | CEK |

**Scopus.** Scopus ditarik berdasarkan afiliasi, tetapi penulisnya belum tentu dosen yang masih aktif.

| # | Skrip | Fungsi | Output | Jenis |
|---|---|---|---|---|
| 2.4 | `.../cleaning_data/scopus/1_filter_scopus_petra.py` | Cocokkan penulis dengan dosen aktif. Status PETRA / REVIEW_NOAUTHOR / BUANG. | `scopus_filtered_status.csv` | UTAMA |
| 2.5 | Isi `data/review/scopus_review_manual_2.csv` | Cek manual baris REVIEW_NOAUTHOR (kolom `dosen_aktif_ada` y/n). | – | MANUAL |
| 2.6 | `.../scopus/2.5_apply_scopus_review.py` | Terapkan hasil review manual. | `scopus_final_status.csv` | UTAMA |
| 2.7 | `.../scopus/3_reclassify_scopus_final.py` | Terapkan aturan pencocokan nama versi baru (alias, nama 1 kata wajib berafiliasi Petra). | menimpa `scopus_final_status.csv` (+ backup) | UTAMA, API |
| 2.8 | `.../scopus/3.5_fill_manual_dosen_scopus.py` | Dijalankan **2 kali**: (1) membuat template `scopus_manual_dosen.csv`; (2) setelah template diisi, menerapkannya. Pembantu pengisian: `dosen_suggestion_from_garuda.py`. | menimpa `scopus_final_status.csv` | UTAMA, MANUAL |
| 2.9 | `.../scopus/add_scopus_alias.py` | Baris BUANG diubah menjadi PETRA bila DOI-nya sama dengan paper OpenAlex alias baru. | menimpa `scopus_final_status.csv` | opsional |
| 2.10 | `.../scopus/4_extract_scopus_petra.py` | Ambil yang berstatus akhir PETRA. | `scopus_petra_only.csv` | UTAMA |

### Tahap 3 — Penggabungan dan tier jurnal

| # | Skrip | Fungsi | Output | Jenis |
|---|---|---|---|---|
| 3.1 | `app/preprocessing/merge/merge_three_sources.py` | Gabung 3 sumber menjadi 1 baris per paper. Dedup bertingkat (DOI, lalu judul). DOI yang dipakai banyak judul berbeda dianggap DOI volume/prosiding lalu dikosongkan. Kolom `prodi` dihitung dari `Dosen.csv`. File input dicari otomatis (versi terbaru). | `data/publikasi/final/corpus_gabungan.csv`, `data/review/doi_tidak_valid.csv` | UTAMA |
| 3.2 | `app/preprocessing/merge/enrich_tier_corpus.py` | Tier seragam untuk semua sumber: kuartil Scopus dari CiteScore (ISSN + tahun) dan peringkat SINTA. Ada cache di `data/cache/`. | `corpus_gabungan_tier.csv` | UTAMA, API (`SCOPUS_API_KEY`) |
| 3.3 | `app/preprocessing/merge/fix_sinta_garuda.py` | Perbaiki tier SINTA warisan Garuda yang tertukar karena nama jurnal sama (kasus "Agora", "Jurnal Teknik Industri"). Memakai `data/review/koreksi_manual_sinta.csv`. `DRY_RUN = False` untuk menulis. **Abaikan** pesan di akhir yang menyuruh menjalankan `tandai_jurnal_internal.py`, karena tugasnya sudah digantikan langkah 5.3. | menimpa `corpus_gabungan_tier.csv` (+ backup) | UTAMA |
| – | `audit_sinta_lookup.py`, `check_scopus_tier.py`, `check_mix_issn.py`, `check_agora_detail.py`, `check_jti_agora.py`, `sample_check_garuda_sinta.py`, `retrieve_inst_garuda.py`, `debug_*.py`, `diagnose_sinta_lookup.py` | Audit dan penelusuran masalah tier. | `data/review/...` | CEK |

### Tahap 4 — Bahasa dan terjemahan

| # | Skrip | Fungsi | Output | Jenis |
|---|---|---|---|---|
| 4.1 | `app/preprocessing/translation/lang_detection.py` | Label bahasa judul dan abstrak (id / en / bilingual) dengan Gemini `gemini-3.5-flash-lite`. Abstrak yang dicurigai bilingual (disaring fastText) diproses satu per satu. Hasil lama dipakai ulang lewat hash teks. | `corpus_bahasa.csv` | UTAMA, API |
| 4.2 | `check_bilingual.py`, `check_label_language.py` | Validasi label Gemini dengan fastText. **Selalu `APPLY = False`.** Meng-APPLY mengubah kolom yang ikut dalam hash terjemahan, sehingga paper akan diterjemahkan ulang. | `data/review/cek_*.csv` | CEK |
| 4.3 | `app/preprocessing/translation/translate.py` | Terjemahkan judul dan abstrak ke Inggris (Gemini, temperature 0,1). Untuk abstrak bilingual, bagian Inggris buatan penulis diambil dan tidak diterjemahkan. Paper tanpa abstrak hanya diterjemahkan judulnya. Hanya paper yang teks atau label bahasanya berubah yang dikirim ulang. Cek baris "akan diproses: penuh N" sebelum API dipanggil. | `corpus_translated.csv` | UTAMA, API |
| – | `check_translate_result.py` | Cari terjemahan gagal atau judul yang masih berbahasa Indonesia. | layar | CEK |
| – | `evaluate_translation_result.py` | Evaluasi otomatis COMET-Kiwi + LaBSE (opsional, tidak dipakai di buku). | – | CEK |

### Tahap 5 — Pembersihan teks dan penanda

> **Penting:** `clean_text.py` **menulis ulang** `corpus_siap_topik.csv` sehingga semua kolom penanda hilang. Setiap kali `clean_text.py` dijalankan, langkah 5.2–5.5 harus dijalankan lagi. `topic_modeling.py` akan menolak jalan kalau penanda tipe atau jurnal belum ada.

| # | Skrip | Fungsi | Output | Jenis |
|---|---|---|---|---|
| 5.1 | `app/preprocessing/cleaning_data/clean_text.py` | Buang boilerplate dari teks Inggris: hak cipta penerbit, "Keywords:", label abstrak terstruktur, URL/DOI/email, sisa format Word/HTML. Menentukan `layak_topik_final`. | `corpus_siap_topik.csv` | UTAMA |
| 5.2 | `.../cleaning_data/mark_pubType.py` | Normalisasi tipe publikasi. Tandai yang bukan karya riset (erratum, peer-review, dll.) sebagai `tipe_dikecualikan`. | menimpa korpus (+ `.BAK_tipe.csv`) | UTAMA |
| 5.3 | `.../cleaning_data/mark_journal.py` | Tandai `jurnal_internal_petra` dan `jurnal_mahasiswa` dari `data/publikasi/garuda/jurnal_internal_petra.csv`. | menimpa korpus (+ `.BAK_jurnal.csv`) | UTAMA |
| 5.4 | `.../cleaning_data/mark_attribute.py` | Terapkan keputusan cek atribusi dari `data/review/keputusan_atribusi_2.csv` (sah / salah_atribusi / duplikat / ragu). Dosen yang salah dicoret, prodi dihitung ulang, paper tanpa dosen Petra ditandai `atribusi_dikecualikan`. | menimpa korpus (+ `.BAK_atribusi.csv`) | UTAMA |
| 5.5 | `.../cleaning_data/mark_pkm.py` | Terapkan keputusan PkM dari `data/review/pkm_final.csv`. | menimpa korpus (+ `.BAK_pkm.csv`) | UTAMA |

Bahan untuk mengisi keputusan manual di 5.4 dan 5.5 (hanya perlu bila ada paper baru):

- **Atribusi.** Jalankan `author_attribute_check.py`, `check_dosen_paper.py`, dan `check_garuda_profile.py`. Ketiganya [CEK], butuh `specter2.npy` dari langkah 6.1, dan menulis `data/review/cek_*.csv`. Isi kolom `keputusan`, lalu salin barisnya ke `keputusan_atribusi_2.csv`.
- **PkM.** Jalankan `app/analysis/check_pkm.py`, yang membuat `data/review/cek_pkm.csv`. File ini **ditimpa** setiap kali skrip dijalankan, jadi salin ke `pkm_final.csv` lalu isi kolom `keputusan_manual` di file salinan itu.
- **Pendukung lain:** `check_pubType.py` [CEK].

### Tahap 6 — Embedding

| # | Skrip | Fungsi | Output | Jenis |
|---|---|---|---|---|
| 6.1 | `app/topic_modeling/embed_specter2.py` | Embedding SPECTER2 (judul + [SEP] + abstrak; paper tanpa abstrak memakai judul saja). Ada cache per teks. | `data/embedding/specter2.npy` + `specter2_meta.csv` | UTAMA |
| 6.2 | (otomatis) | Embedding E5 dibuat otomatis oleh `grid_embedding.py` / `topic_modeling.py` lewat `compare_embedding.py`. | `data/embedding/banding/e5q.npy`, `e5q_tempel.npy` | otomatis |

Catatan: file `.npy` **tidak ikut di-commit** (`.gitignore`). Orang yang meng-clone repo harus menghitung ulang embedding.

### Tahap 7 — Pemilihan model [SEKALI]

Tahap ini menghasilkan keputusan "E5 + HDBSCAN" yang dibahas di Bab 3–4. Untuk pemakaian rutin, tahap ini **tidak perlu diulang**; cukup pakai konfigurasi final.

| # | Skrip | Fungsi |
|---|---|---|
| 7.1 | `app/topic_modeling/grid_embedding.py` | Hitung semua kombinasi: 6 model embedding × 20 setting UMAP × konfigurasi klaster. Semua disimpan di `data/topik/grid_embedding/`. |
| 7.2 | `app/topic_modeling/embedding_analysis.py` | Baca hasil grid dan ambil keputusan sesuai aturan. `MODE` = `seleksi` (utama), `kekokohan`, `sendiri` (membuat file penilaian buta), `validasi`, `tuning` (tahap B), `dimensi`, `rekap`. |
| 7.3 | `app/topic_modeling/llm_eval.py` | Penilai AI (Gemini) untuk file buta. `folder=tahapC` / `tahapE` / `tahapC_e5`. Penilai Claude dikerjakan lewat chat, hasilnya disimpan sebagai `penilai_claude/nilai_topik.csv`. |
| 7.4 | `app/topic_modeling/tahap_c.py` | Urutan perintah: `jalankan` → `validasi` → `cek` → `rekap`. Tambah `banding=embedding` untuk E5 vs SPECTER2 (folder `tahapE/`), atau `ruang=e5` untuk HDBSCAN vs K-Means di ruang E5 (folder `tahapC_e5/`). |

### Tahap 8 — Topik final

| # | Skrip | Fungsi | Output | Jenis |
|---|---|---|---|---|
| 8.1 | `python app/topic_modeling/topic_modeling.py model=e5q` | Model utama: E5 → UMAP (nn15, 32 d, cosine, seed 42) → HDBSCAN (mcs15, ms5) → outlier ditempel ke topik terdekat bila kemiripannya ≥ batas persentil-10 → label c-TF-IDF + lemmatisasi. Paper PkM dan paper tanpa abstrak tidak ikut membentuk topik, tetapi ditempel. Skrip mencetak `[cek] Sama dengan hasil uji sebelumnya` atau peringatan `BERBEDA` (acuan: 34 topik, outlier 15,6 %, batas 0,897). | `data/topik/dokumen_topik.csv`, `topik_info.csv`, `centroid_topik_e5q.npy`, `konfigurasi_final.json`, `peta_dokumen.html`, `model_bertopic/` | UTAMA |
| 8.2 | `python app/topic_modeling/topic_modeling.py model=specter2` | Model pembanding untuk uji kekokohan. | `data/topik/final_specter2/` | UTAMA |
| 8.3 | `python app/topic_modeling/topic_name.py` (lalu `embedding=specter2`) | Gemini mengusulkan nama dan deskripsi topik. **⚠ Saat ini error:** skrip masih `import nilai_ai`, padahal file itu sudah bernama `llm_eval.py` (lihat bagian 7). | `nama_topik.xlsx` + `.csv` | UTAMA, API |
| 8.4 | Isi `nama_final`, `campuran_final`, `catatan_peneliti` di `nama_topik.xlsx` | Verifikasi peneliti. Kolom peneliti tidak pernah ditimpa skrip. Pastikan `nama_topik.csv` juga memuat isian ini, karena skrip berikutnya membaca `.csv`. Menjalankan ulang `topic_name.py` akan menyimpan ulang `.csv` dari `.xlsx`. | – | MANUAL |
| 8.5 | `app/topic_modeling/topic_group.py` | Kelompokkan topik ke bidang (aglomeratif average linkage, k dipilih dari silhouette). | `bidang_topik.csv`, `bidang_ringkas.csv`, dendrogram | UTAMA |
| 8.6 | `app/topic_modeling/topic_pair.py` | Pasangkan topik E5 dengan SPECTER2 berdasarkan Jaccard anggota + algoritma Hungaria. | `pasangan_topik.csv` | UTAMA |
| 8.7 | `app/topic_modeling/focus_map.py` | Petakan topik ke 5 fokus riset PCU (Gemini). Hanya untuk penyajian; tidak masuk skor. **⚠ Error import sama** dengan 8.3. | `data/topik/peta_fokus/` | opsional, API |

### Tahap 9 — Data untuk kriteria

Tahap ini tidak bergantung pada hasil topik, jadi bisa dijalankan sebelum atau sesudah Tahap 8. Pengecualiannya `research_trend.py hitung`, yang butuh `dokumen_topik.csv`.

| # | Skrip | Fungsi | Output | Jenis |
|---|---|---|---|---|
| 9.1 | `app/criteria/national_priority.py cek` / `banding` | Cek PDF Panduan Penelitian 2026 dan bandingkan tabel prioritas dengan hasil OCR. Data 329 topik sudah ada. | `data/prioritas_nasional/prioritas_nasional.csv` | SEKALI |
| 9.2 | `app/criteria/translate_priority.py` | Terjemahkan bidang, tema, dan topik prioritas ke Inggris dengan fungsi yang sama dengan `translate.py`. | menimpa `prioritas_nasional.csv` setelah semua sukses | API |
| 9.3 | `app/criteria/build_pui_profile.py` (`MODE` = `ambil` / `gemini` / `semua`) | Susun profil bidang fokus 85 PUI-PT dengan Gemini dari sumber yang disimpan manual di `data/pui/sumber_pdf/`. File PDF **tidak di-commit** (`.gitignore`). Jejak teks yang dikirim ke Gemini ada di `sumber_teks/`. | `data/pui/profil_gemini.csv` | API, MANUAL |
| 9.4 | `app/criteria/embed_reference.py` | Embedding profil PUI dan prioritas nasional dengan SPECTER2 dan E5 sekaligus. Koreksi nama PUI lewat `data/pui/koreksi_nama_en.csv`. | `data/pui/embedding/`, `data/prioritas_nasional/embedding/` | UTAMA |
| 9.5 | `app/criteria/research_trend.py uji` → `ambil` (→ `hitung` opsional) | Kriteria tren: cari tiap paper di OpenAlex, ambil `primary_topic`, lalu hitung jumlah publikasi global per topik OpenAlex 2021–2025. Yang wajib hanya `ambil`. `score_topics.py` menghitung tren per topik sendiri dari ketiga file cache ini, jadi `hitung` hanya untuk laporan terpisah. | `data/tren_riset/paper_topik_openalex.csv`, `hitung_topik_openalex.csv`, `total_publikasi.csv` | UTAMA, API (`OPENALEX_API_KEY`) |
| 9.6 | `app/preprocessing/citation/retrieve_scholar_citation.py` (tahap `org` → `profil` → `cocok`) | Sitasi Google Scholar lewat profil dosen. Halaman disimpan di `data/sitasi/html_cache/`, jadi menjalankan ulang tidak memakai kredit lagi. | `data/sitasi/sitasi_scholar.csv` | UTAMA, API (`SCRAPEDO_TOKEN`, berbayar) |

### Tahap 10 — Skor AHP dan laporan

| # | Skrip | Fungsi | Output | Jenis |
|---|---|---|---|---|
| 10.1 | `python app/criteria/score_topics.py` | Hitung 6 ukuran per topik (keunikan, tren, prioritas, SDM, angka kredit, sitasi), ubah ke persentil, beri bobot AHP (matriks pakar `MATRIKS_PAKAR`), lalu hitung peringkat, kuadran, Monte Carlo 10.000×, dan 13 skenario sensitivitas. | `data/topik/skor_topik.csv`, `skor_sensitivitas.csv`, `skor_montecarlo.csv`, `rekomendasi.txt` | UTAMA |
| 10.2 | `python app/criteria/score_topics.py model=specter2` | Skor model pembanding. | `data/topik/final_specter2/skor_topik.csv` | UTAMA |
| 10.3 | `python app/criteria/score_topics.py banding` | Kekokohan lintas embedding (Spearman, status KOKOH / TIDAK KOKOH / tidak dapat dibandingkan). Butuh 10.1, 10.2, dan 8.6. | `data/topik/kekokohan.csv` | UTAMA |
| 10.4 | `python app/criteria/recommendation_report.py` | Laporan rekomendasi per topik (Word) + profil semua topik + gambar kuadran, Monte Carlo, dan komponen skor. | `recommendation_report.docx`, `profil_topik.csv`, `gambar_*.png` | UTAMA |
| 10.5 | `app/analysis/check_publication_quality.py` | Mutu tempat terbit per topik (porsi Q1–Q2, Scopus, jurnal internal). | `data/review/bab5/mutu_publikasi_per_topik.csv` | CEK |
| 10.6 | `app/topic_modeling/count_scenarios.py` | Skenario sensitivitas angka kredit (subbab 4.7). Opsi `bobot_ak=0.15`. Butuh 10.5. | layar / CSV | CEK |

### Tahap 11 — Gambar dan tabel buku [CEK]

| Skrip | Isi |
|---|---|
| `app/analysis/eda_corpus.py` | EDA korpus: prodi, dosen (Gini), bahasa, tahun, tier. |
| `app/analysis/image_bab3.py` | Gambar Bab 3. |
| `app/analysis/image_bab4.py` | Gambar 4.1–4.4. **Catatan:** `PERINGKAT_SKENARIO` ditulis manual di kode, jadi harus diperbarui kalau skor berubah. |
| `app/analysis/image_bab5.py` | Gambar 5.1. |
| `app/analysis/image_slides.py` | Grafik slide sidang (bahasa Inggris). |
| `app/analysis/lampiran6.py` | Mengisi Lampiran 6a/6b. Butuh `tabel_bab4_buku.xlsx`, yang tidak ada di repo. |
| `specter2_euclidean_pair.py`, `search_biggest_topic.py`, `check_unprocessed_title.py`, `check_single_source.py` | Pemeriksaan pendukung angka di buku. |

---

## 4. Skrip lama: jangan dijalankan

Klasifikasi di bawah dibuat dari isi kode (docstring dan file input/output), belum dicocokkan dengan riwayat run di laptop.

| Skrip | Alasan |
|---|---|
| `app/topic_modeling/cluster_profiling.py` | Versi SPECTER2 bulan Oktober. **Menimpa `data/topik/profil_topik.csv`**, padahal file itu juga ditulis oleh `recommendation_report.py` versi final. |
| `stability_test.py`, `compare_embedding.py` (dijalankan langsung), `accross_model_details.py`, `embedding_test.py` | Uji kekokohan dan uji embedding versi SPECTER2 (Okt). Untuk model final, uji seed ada di `tahap_c.py` dan kekokohan lintas model ada di `topic_pair.py` + `score_topics.py banding`. `compare_embedding.py` tetap dipakai sebagai **pustaka** oleh skrip lain. |
| `app/criteria/add_mutu_scenario.py` | Patch sekali pakai yang sudah diterapkan ke `score_topics.py` (v1.6). Menjalankannya lagi akan mengedit kode. |
| `app/preprocessing/merge/mark_internal_journal.py` | Digantikan oleh `mark_journal.py`. |
| `app/preprocessing/translation/clustering.py` | Eksperimen awal klasifikasi fakultas. Berisi API key tertulis langsung di kode. |
| `data_collection/`: `merge_local.py`, `merge_pub_scopusSinta.py`, `retrieve_scopusindex.py`, `scrape_sinta.py`, `patch_scopus_api.py`, `patch_garuda_abstract.py`, `enrich_citation_openalex.py`, `check_afid.py`, `check_dist_tipepub.py`, `check_garuda_jurnal.py`, `scopus_overide_by_crossref.py`, `try_crossref_abstract.py`, `verify_patch_abstract_scopus.py` | Jalur data lama (Agustus–September), sebelum `merge_three_sources.py`. |
| `data_collection/final/`: `compare_sources.py`, `check_beda_tier.py`, `enrich_scopus.py`, `enrich_sinta.py` | Perbandingan sumber dan enrichment versi lama. `check_scope_data.py` adalah analisis cakupan [CEK]. |
| `cleaning_data/`: `merge_scopus_garuda.py`, `apply_merge_dedup.py`, `find_merge_duplicates_fuzzy.py`, `extract_openalex_petra.py`, `compare_citation.py`, `doi_duplicate_check.py`, `scopus/clean_corpus.py`, `scopus/clean_scopus_abstract.py` | Jalur dedup dan pembersihan lama. `search_alias_in_data.py` hanya untuk penelusuran alias. |
| `draft/archive/` | Arsip; tidak dipakai. |

---

## 5. Kalau ada yang berubah, ulang dari mana

| Yang berubah | Ulang |
|---|---|
| Data publikasi baru / aturan pencocokan nama | Dari Tahap 1–2, lalu semua tahap setelahnya. Bahasa, terjemahan, tier, dan embedding memakai cache, jadi hanya paper baru yang diproses. |
| Daftar jurnal internal/mahasiswa | 5.3 → 5.4 → 5.5 → Tahap 8 dan seterusnya. Teks tidak berubah, jadi tidak perlu terjemahan atau embedding ulang. |
| Keputusan atribusi | 5.4 → 5.5 → Tahap 8 dan seterusnya. |
| Keputusan PkM | 5.5 → Tahap 8 dan seterusnya (paper pembentuk topik berubah). |
| Aturan cleaning | 5.1 sampai Tahap 10 (embedding hanya menghitung teks yang berubah). |
| Label bahasa / terjemahan | 4.3 sampai Tahap 10. |
| Setelan label topik (lemmatisasi, stopword) | Cukup 8.1. Klaster tidak berubah, hanya label dan koherensi. |
| Bobot AHP (pakar baru) | Ubah `MATRIKS_PAKAR` di `score_topics.py` → Tahap 10–11. |

---

## 6. Apakah pipeline ini bisa dijalankan orang lain?

Jawabannya bertingkat. *(High confidence, berdasarkan pemeriksaan isi repo.)*

| Tingkat | Bisa? | Syarat dan catatan |
|---|---|---|
| **A. Memeriksa hasil** (membuka korpus, topik, skor) | **Ya** | Semua CSV hasil sudah ada di repo: `corpus_*.csv`, `dokumen_topik.csv`, `skor_topik.csv`, file keputusan manual di `data/review/`, dan aturan bertanggal. |
| **B. Mengulang dari korpus yang sudah ada** (Tahap 6, 8, 10) | **Sebagian** | (1) Embedding dan cache UMAP (`*.npy`) **tidak ada di repo**, jadi harus dihitung ulang. Butuh unduhan model; di CPU lambat tetapi bisa. (2) UMAP di komputer atau versi pustaka lain **bisa memberi hasil sedikit berbeda** *(Medium confidence: UMAP dengan seed tetap konsisten di mesin dan versi yang sama, tetapi tidak dijamin lintas platform)*. Skrip akan memberi peringatan `BERBEDA`. Kalau itu terjadi, nomor topik dan nama topik yang sudah diisi manual tidak lagi cocok. (3) Data tren, sitasi, dan profil PUI sudah tersimpan sebagai CSV, jadi Tahap 10 tidak memanggil API berbayar. Embedding PUI dan prioritas nasional (`.npy`) juga tidak ada di repo, jadi `embed_reference.py` harus dijalankan dulu. (4) `topic_name.py` error karena import (lihat bagian 7). |
| **C. Mengulang dari nol** (Tahap 1–11) | **Belum tanpa bantuan** | Butuh: API key Gemini, **Scopus** (biasanya lewat langganan institusi), OpenAlex, dan Scrape.do (berbayar); PDF sumber PUI (tidak di-commit); skrip pembuat `scopus_enriched.csv` (tidak ada di repo); dan pengisian ulang keputusan manual untuk paper baru. Gemini tidak deterministik dan modelnya bisa dihentikan penyedianya, jadi label bahasa, terjemahan, dan nama topik baru bisa sedikit berbeda. |

**Untuk Bab 6, saran 6.2.2 butir 4.** Kalimat "Cache translasi dan embedding … sudah tersedia" benar untuk folder proyek di laptop Anda. Untuk orang yang hanya meng-clone repo, kondisinya berbeda: cache terjemahan tersedia (berupa `corpus_bahasa.csv` / `corpus_translated.csv`), tetapi cache embedding **tidak** tersedia. Kalau pipeline diserahkan ke LPPM, sertakan folder `data/embedding/` dan `data/topik/grid_embedding/_cache/` di luar Git, misalnya lewat Google Drive.

### Pemakaian rutin (misalnya setiap tahun)

Pipeline ini **bisa dipakai ulang**, tetapi belum bisa "sekali klik". Pekerjaan per tahun kira-kira:

1. **Perbarui `data/dosen/Dosen.csv`** dengan dosen aktif tahun itu, plus `dosen_alias.csv`.
2. **Tarik data baru** (Tahap 1–2). Scraper Garuda dan Google Scholar paling rawan rusak kalau tampilan situsnya berubah.
3. **Keputusan manual hanya untuk paper baru:** review Scopus NOAUTHOR, atribusi (5.4), dan PkM (5.5). Keputusan lama tetap berlaku karena dicocokkan lewat `paper_id`.
4. **Ubah rentang tahun.** `TAHUN = range(2021, 2026)` ada di `score_topics.py` dan `research_trend.py`; rentang tahun pengambilan data ada di skrip Tahap 1.
5. **Jalankan Tahap 3–6 dan 8–10.** Tahap 7 tidak perlu diulang kecuali ingin memilih model lagi.
6. **Perbarui acuan `CEK_MODEL`** di `topic_modeling.py`. Dengan data baru, jumlah topik pasti berbeda dari 34, jadi peringatan `BERBEDA` adalah hal yang wajar.
7. **Isi ulang `nama_final`** untuk topik baru. Nomor topik tidak stabil antar-tahun, jadi gunakan `topic_pair.py` atau Jaccard untuk mencocokkan topik tahun lalu dengan tahun ini.
8. **Bobot AHP** boleh tetap, atau minta pakar menilai ulang.
9. **Gambar buku** (`image_bab4.py`, dll.) tidak perlu dijalankan untuk laporan tahunan. `recommendation_report.py` sudah membuat laporan dan gambar utamanya.

Perkiraan biaya: komponen berbayar terbesar adalah Gemini (hanya untuk paper baru) dan Scrape.do. Sisanya bisa dijalankan di laptop. Biaya pastinya tergantung harga saat itu dan perlu dicek ulang (*this needs verification*).

---

## 7. Daftar perbaikan sebelum repo diserahkan atau dipakai ulang

Urut dari yang paling mendesak.

1. **🔴 API key tertulis langsung di kode, dan repo ini publik.**
   - Key Gemini ada di `app/preprocessing/translation/clustering.py` dan `draft/archive/translate_copy.py`.
   - Key Scopus/Elsevier ada di `retrieve_scopusData.py`, `retrieve_scopusindex.py`, `patch_scopus_api.py`, `check_afid.py`, `final/enrich_scopus.py`, dan `draft/archive/try_retrieve_scopusData.py`.
   - Langkahnya:
     - **Cabut lalu buat ulang kedua key** (Google AI Studio dan dev.elsevier.com).
     - Ganti di kode menjadi `os.environ.get(...)` seperti di `enrich_tier_corpus.py`.
   - Menghapus key dari commit terbaru **tidak** menghapusnya dari riwayat Git. Karena itu mencabut key adalah langkah yang wajib.
2. **🟠 Import rusak setelah rename:** `topic_name.py` (baris 40) dan `focus_map.py` (baris 41) memakai `import nilai_ai as ai`. Ganti menjadi `import llm_eval as ai`.
3. **🟠 Nama file alias tidak konsisten.** `add_openalex_alias.py` menulis `*_plus_alias.csv`, tetapi `add_scopus_alias.py` mencari `*_plusalias.csv`, dan `add_openalex_alias.py` sendiri hanya mengecualikan `plusalias` saat mencari file lama. Akibatnya, pada run berikutnya Scopus alias tidak ketemu dan file `_plus_alias` bisa terbaca sebagai data lama. Samakan menjadi satu pola.
4. **🟠 `scopus_enriched.csv` tidak punya skrip pembuat di repo.** Cari skripnya di laptop lalu commit.
5. **🟡 Dua skrip menulis `profil_topik.csv`.** Pindahkan `cluster_profiling.py` ke arsip, atau ganti nama file outputnya.
6. **🟡 `README.md` masih README scraper Google Scholar lama.** Ganti dengan ringkasan proyek + tautan ke `PIPELINE.md`.
7. **🟡 `requirements_final.txt`.** Simpan ulang sebagai UTF-8, tambahkan `kneed`, dan catat versi Python yang dipakai.
8. **🟡 Docstring dan pesan error masih memakai nama lama**, misalnya "jalankan `tandai_tipe_publikasi.py`" (sekarang `mark_pubType.py`) atau `analisis_embedding.py` (sekarang `embedding_analysis.py`). Tidak membuat error, tetapi membingungkan pembaca baru. Pemetaan nama lama → baru ada di Lampiran.
9. **🟡 OpenAlex.** Komentar di `research_trend.py` menyebut OpenAlex mewajibkan API key sejak 13 Feb 2026, sedangkan `fetch_openalex.py` dan `2_verify_unknown_openalex.py` masih memakai `mailto`. Pengambilan 28 Sep 2026 berhasil, jadi cara ini mungkin masih jalan dengan batas kuota. Perlu dicek saat run berikutnya (*this needs verification*).

---

## 8. Contekan sidang

**"Bisa direproduksi?"**
Proses dan keputusannya bisa direproduksi. Setiap keputusan manual tersimpan sebagai CSV, aturan ditulis bertanggal sebelum hasil dilihat, dan langkah mahal memakai cache. Angka yang **persis sama** hanya terjamin di lingkungan yang sama (cache embedding/UMAP dan versi pustaka yang sama), karena UMAP dan Gemini bisa sedikit berbeda antar-lingkungan. Untuk itu sudah ada pengaman: skrip memeriksa jumlah topik, persen outlier, dan batas tempel terhadap acuan.

**"Apa yang masih manual?"**
Ada lima:

- review penulis Scopus tanpa nama;
- keputusan atribusi (homonim);
- keputusan PkM;
- verifikasi nama topik;
- penyimpanan sumber PDF PUI.

Semuanya berupa isian kolom di file CSV/XLSX, bukan edit langsung di data.

**"Kenapa skripnya banyak?"**
Tiap tahap dibuat terpisah supaya bisa diulang sendiri dan punya backup sendiri. Contohnya penanda tipe, jurnal, atribusi, dan PkM dipisah, sehingga mengubah daftar jurnal tidak memaksa terjemahan atau embedding diulang. Skrip [CEK] adalah alat audit, bukan bagian alur utama.

**"Bisa dijalankan rutin?"**
Bisa. Paper lama tidak diproses ulang (ada cache dan keputusan manual tersimpan), jadi kerja tahunan berpusat pada paper baru. Yang perlu disiapkan: API key, `Dosen.csv` terbaru, review manual paper baru, dan verifikasi nama topik.

**"Model final apa?"**
- Embedding: E5 (`e5-base-v2`, awalan "query: ").
- UMAP: n_neighbors 15, 32 dimensi.
- Klaster: HDBSCAN (min_cluster_size 15, min_samples 5).
- Hasil: 34 topik; outlier 15,6 % sebelum ditempel.
- SPECTER2 hanya pembanding kekokohan.

---

## Lampiran — nama skrip lama → baru

| Lama (di buku/catatan) | Baru (di repo) |
|---|---|
| `perbaiki_sinta_garuda.py` | `preprocessing/merge/fix_sinta_garuda.py` |
| `tandai_jurnal_internal.py` | `preprocessing/merge/mark_internal_journal.py` (tidak dipakai) |
| `cek_bilingual.py` | `preprocessing/translation/check_bilingual.py` |
| `tandai_tipe_publikasi.py` | `preprocessing/cleaning_data/mark_pubType.py` |
| `tandai_jurnal.py` | `preprocessing/cleaning_data/mark_journal.py` |
| `tandai_atribusi.py` (masih disebut di pesan `check_garuda_profile.py`) | `preprocessing/cleaning_data/mark_attribute.py` |
| `cek_atribusi_penulis.py` | `preprocessing/cleaning_data/author_attribute_check.py` |
| `cek_paper_dosen.py` | `preprocessing/cleaning_data/check_dosen_paper.py` |
| `cek_profil_garuda.py` | `preprocessing/cleaning_data/check_garuda_profile.py` |
| `cek_pkm.py` | `analysis/check_pkm.py` |
| `eda_korpus.py` | `analysis/eda_corpus.py` |
| `evaluasi_terjemahan.py` | `preprocessing/translation/evaluate_translation_result.py` |
| `tambah_openalex_alias.py` | `data_collection/final/add_openalex_alias.py` |
| `tambah_scopus_alias.py` | `preprocessing/cleaning_data/scopus/add_scopus_alias.py` |
| `analisis_embedding.py` | `topic_modeling/embedding_analysis.py` |
| `nilai_ai.py` | `topic_modeling/llm_eval.py` |
| `uji_stabilitas.py` | `topic_modeling/stability_test.py` |
| `rinci_lintas_model.py` | `topic_modeling/accross_model_details.py` |
| `profil_klaster.py` | `topic_modeling/cluster_profiling.py` |
| `tren_riset.py` | `criteria/research_trend.py` |
| `susun_profil_pui.py` | `criteria/build_pui_profile.py` |
| `tambah_skenario_mutu.py` | `criteria/add_mutu_scenario.py` |
| `cek_mutu_publikasi.py` | `analysis/check_publication_quality.py` |
| `isi_lampiran6.py` | `analysis/lampiran6.py` |