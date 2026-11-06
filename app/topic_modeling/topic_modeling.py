"""
app/topic_modeling/topic_modeling.py

Tahap 2: topic modeling ala BERTopic dengan embedding SPECTER2 yang sudah dihitung (embed_specter2.py):
    SPECTER2 (768d) -> UMAP (5d, cosine) -> KLASTERING -> c-TF-IDF (lemmatisasi) -> MMR (label kata kunci per topik)

LABEL TOPIK (hanya memengaruhi kata kunci, BUKAN isi klaster; klaster dibentuk dari embedding SPECTER2):
  - Lemmatisasi WordNet (NLTK): students -> student, studies -> study, supaya bentuk jamak/tunggal tidak dobel.
    Stopword dibuang SEBELUM lemmatisasi (kalau tidak, 'has' -> 'ha', 'was' -> 'wa' ikut lolos).
    Kata berakhiran -ics (economics, statistics) dan beberapa kata di LEMMA_KECUALI tidak diubah
    (WordNet mengubah 'media' -> 'medium', 'statistics' -> 'statistic', dst.).
  - c-TF-IDF mengambil 30 kandidat kata per topik, lalu MMR memilih 10 kata yang relevan tapi tidak saling
    mirip. Kemiripan antar kata dihitung dengan embedding kata dari MODEL_KATA_MMR (bukan SPECTER2, karena
    SPECTER2 dilatih utk judul+abstrak, bukan kata lepas).
  - Koherensi (c_v, c_npmi) dihitung pada teks yang dilemmatisasi + dibuang stopword dengan cara yang SAMA.
  - PENTING (perbaikan): update_topics() BERTopic mengembalikan ctfidf_model ke bawaan dan MENGHAPUS
    representation_model kalau tidak dioper ulang. Karena itu label setelah penempelan outlier selalu
    diperbarui lewat perbarui_label(), yang mengoper vectorizer, ctfidf (reduce_frequent_words) dan MMR.

Dua mode:
  MODE = "bandingkan" : UMAP dihitung SEKALI, lalu dicoba banyak konfigurasi HDBSCAN dan K-Means pada
                        ruang yang sama (perbandingan adil). Tiap konfigurasi dinilai dengan:
                          - jumlah topik, % outlier (HDBSCAN), ukuran topik terbesar
                          - koherensi topik c_v dan c_npmi (gensim)  -> kata kunci topik saling nyambung?
                          - topic diversity (proporsi kata unik di top-10 semua topik) -> topik tidak tumpang tindih?
                          - silhouette (di ruang UMAP, tanpa outlier) -> klaster terpisah jelas?
                        Hasil: data/topik/perbandingan_klaster.csv
  MODE = "final"      : jalankan konfigurasi terpilih (FINAL) lalu simpan hasil lengkap:
                          - data/topik/dokumen_topik.csv   (topik tiap paper, termasuk paper tanpa abstrak)
                          - data/topik/topik_info.csv      (kata kunci c-TF-IDF, jumlah paper, contoh judul)
                          - data/topik/centroid_topik_specter2.npy (+ _ids.csv) -> dipakai saringan keunikan
                          - data/topik/peta_dokumen.html, data/topik/barchart_topik.html
                          - data/topik/model_bertopic/  (model tersimpan)

Paper dengan tipe_dikecualikan=True (erratum, peer-review, dst.; dari tandai_tipe_publikasi.py) dan paper di jurnal
mahasiswa (jurnal_mahasiswa=True; dari tandai_jurnal.py, keputusan pembimbing) diabaikan total:
tidak membentuk topik, tidak ditempel, topik kosong.
Paper TANPA abstrak / abstrak rusak (layak_topik_final=False) TIDAK ikut membentuk topik; setelah topik jadi,
mereka ditempelkan ke topik terdekat lewat embedding judul (cosine ke centroid topik) supaya tetap terhitung
di Kriteria 1. Outlier HDBSCAN diperlakukan sama (opsional, REASSIGN_OUTLIER).

Butuh: pip install bertopic umap-learn hdbscan gensim scikit-learn pandas numpy plotly nltk sentence-transformers
      + data WordNet: python -c "import nltk; nltk.download('wordnet')"   (sekali saja)
"""

import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

MODE = "intip"               # "bandingkan" -> "intip" (lihat isi topik kandidat) -> isi FINAL -> "final"
SEED = 42

UMAP_PARAMS = dict(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED)
HDBSCAN_GRID = [dict(min_cluster_size=m, min_samples=s) for m in (10, 15, 20, 30, 40) for s in (None, 5)]
# 'leaf' memilih klaster di ujung pohon HDBSCAN -> topik lebih kecil & merata (tidak ada 1 topik raksasa)
HDBSCAN_GRID += [dict(min_cluster_size=m, min_samples=None, seleksi="leaf") for m in (15, 20, 30)]
KMEANS_GRID = [10, 15, 20, 25, 30, 35, 40]

# MODE "intip": tampilkan ISI topik (ukuran, kata kunci, contoh judul, komposisi prodi) utk beberapa kandidat
INTIP = [
    {"metode": "hdbscan", "min_cluster_size": 20, "min_samples": 5},
    {"metode": "hdbscan", "min_cluster_size": 20, "min_samples": None},
    {"metode": "hdbscan", "min_cluster_size": 30, "min_samples": None},
    {"metode": "hdbscan", "min_cluster_size": 30, "min_samples": None, "seleksi": "leaf"},
]

# Diisi setelah melihat perbandingan_klaster.csv
FINAL = {"metode": "hdbscan", "min_cluster_size": 20, "min_samples": 5}   # dipilih 2 Okt 2026 (bandingkan + intip)
# contoh lain: {"metode": "kmeans", "k": 20}   |   {"metode": "hdbscan", "min_cluster_size": 20, "min_samples": None}
# Paper di jurnal tugas akhir mahasiswa (kolom jurnal_mahasiswa dari tandai_jurnal.py).
# Keputusan pembimbing (2 Okt 2026): jurnal mahasiswa TIDAK dipakai (tidak melalui peer review) -> dikecualikan
# total seperti tipe publikasi yang dikecualikan: tidak membentuk topik, tidak ditempel, tidak dihitung di skor.
# Barisnya TETAP ada di file (topik_via = 'dikecualikan (jurnal mahasiswa)').
MAHASISWA_DIKECUALIKAN = True
# Artikel Pengabdian kepada Masyarakat (kolom 'pkm' dari mark_pkm.py). True = PkM TIDAK ikut membentuk topik
# (membentuk klaster berdasarkan gaya 'laporan kegiatan', bukan bidang riset), lalu DITEMPEL ke topik riset terdekat
# dengan batas yang sama seperti outlier. Barisnya tetap ada; dihitung/tidak di K1 diatur di profil_klaster.py.
PKM_TIDAK_MEMBENTUK_TOPIK = True
REASSIGN_OUTLIER = True       # outlier HDBSCAN ditempel ke topik terdekat (supaya ikut terhitung di skor)
# Batas cosine utk menempel OUTLIER. "auto" = persentil ke-PERSENTIL_AUTO dari kemiripan ANGGOTA ASLI ke centroid
# topiknya sendiri -> outlier hanya ditempel kalau sedekat anggota 'biasa'; sisanya tetap -1 (tidak bertopik).
# Angka (mis. 0.0) = batas tetap; 0.0 berarti semua outlier ditempel.
MIN_SIM_TEMPEL = "auto"
PERSENTIL_AUTO = 10

TOP_N_WORDS = 10
# Kata umum di abstrak ilmiah / nama tempat-institusi: dibuang dari LABEL topik saja (tidak memengaruhi klaster,
# karena klaster dibentuk dari embedding SPECTER2, bukan dari kata).
STOPWORDS_TAMBAHAN = [
    "study", "studies", "research", "paper", "article", "result", "results", "method", "methods", "methodology",
    "using", "used", "use", "based", "approach", "aim", "aims", "purpose", "objective", "objectives", "finding",
    "findings", "show", "shows", "showed", "shown", "conclusion", "conclude", "concluded", "proposed", "propose",
    "analysis", "analyze", "analyzed", "data", "information", "significant", "significantly", "effect", "effects",
    "also", "however", "therefore", "thus", "one", "two", "three", "first", "second", "new", "different",
    "various", "within", "among", "well", "may", "can", "could", "would", "will", "found", "obtained", "carried",
    "conducted", "performed", "indonesia", "indonesian", "surabaya", "east", "java", "petra", "christian",
    "university", "universitas", "et", "al", "etc", "i.e", "e.g",
]

# ── Lemmatisasi label ──
LEMMATISASI = True
# Kata yang TIDAK dilemmatisasi karena WordNet mengubah maknanya (media -> medium, species -> specie, dst.).
# Kata berakhiran -ics (economics, physics, statistics, ethics, graphics, logistics) otomatis tidak diubah.
LEMMA_KECUALI = {"media", "multimedia", "species", "sales", "goods", "humanities", "customs", "means"}

# ── MMR (Maximal Marginal Relevance) utk keberagaman kata kunci label ──
MMR_AKTIF = False            # diuji 4 Okt 2026: C_v turun rata-rata 0,19, NPMI jadi negatif, diversity naik <= 0,05
MMR_DIVERSITY = 0.3          # 0 = murni relevansi (sama dgn c-TF-IDF), 1 = murni keberagaman. Tulis nilainya di Bab 3.
MODEL_KATA_MMR = "sentence-transformers/all-mpnet-base-v2"   # sudah terunduh utk compare_embedding.py


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
EMB_NPY = BASE_DIR / "data" / "embedding" / "specter2.npy"
META_CSV = BASE_DIR / "data" / "embedding" / "specter2_meta.csv"
OUT_DIR = BASE_DIR / "data" / "topik"


def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
def muat_data():
    df = pd.read_csv(CORPUS_CSV, dtype=str, keep_default_na=False)
    E = np.load(EMB_NPY)
    meta = pd.read_csv(META_CSV, dtype=str, keep_default_na=False)
    if len(meta) != len(E):
        raise SystemExit("Jumlah baris embedding dan meta tidak sama -> jalankan ulang embed_specter2.py")
    idx = {pid: i for i, pid in enumerate(meta["paper_id"])}
    hilang = [p for p in df["paper_id"] if p not in idx]
    if hilang:
        raise SystemExit(f"{len(hilang)} paper belum punya embedding -> jalankan ulang embed_specter2.py")
    E = E[[idx[p] for p in df["paper_id"]]]
    df["jenis_teks"] = [meta.at[idx[p], "jenis_teks"] for p in df["paper_id"]]
    if "tipe_dikecualikan" not in df.columns:
        raise SystemExit("Kolom tipe_dikecualikan belum ada -> jalankan tandai_tipe_publikasi.py (DRY_RUN=False) "
                         "setelah clean_text.py.")
    if "jurnal_mahasiswa" not in df.columns:
        raise SystemExit("Kolom jurnal_mahasiswa belum ada -> jalankan tandai_jurnal.py (DRY_RUN=False) "
                         "setelah mark_pubType.py.")
    df["_kecuali_tipe"] = df["tipe_dikecualikan"].apply(is_true)
    df["_mhs"] = df["jurnal_mahasiswa"].apply(is_true) & MAHASISWA_DIKECUALIKAN
    # salah atribusi (tanpa dosen Petra tersisa) / duplikat, dari tandai_atribusi.py
    if "atribusi_dikecualikan" in df.columns:
        df["_atr"] = df["atribusi_dikecualikan"].apply(is_true)
    else:
        df["_atr"] = False
        print("[i] Kolom atribusi_dikecualikan belum ada (tandai_atribusi.py belum dijalankan).")
    df["_kecuali"] = df["_kecuali_tipe"] | df["_mhs"] | df["_atr"]
    if "pkm" in df.columns:
        df["_pkm"] = df["pkm"].apply(is_true)
    else:
        df["_pkm"] = False
        if PKM_TIDAK_MEMBENTUK_TOPIK:
            print("[!] Kolom pkm belum ada (mark_pkm.py belum dijalankan) -> PkM ikut membentuk topik.")
    df["_abs_layak"] = df["layak_topik_final"].apply(is_true)
    df["_pkm_lepas"] = df["_pkm"] & ~df["_kecuali"] & PKM_TIDAK_MEMBENTUK_TOPIK   # PkM yang ditempel belakangan
    layak = (df["_abs_layak"] & ~df["_kecuali"] & ~df["_pkm_lepas"]).to_numpy()
    docs = df.loc[layak, "teks_topik"].tolist()
    print(f"Paper: {len(df)} | pembentuk topik: {int(layak.sum())} | "
          f"ditempel via judul: {int((~df['_abs_layak'] & ~df['_kecuali']).sum())} | "
          f"PkM ditempel belakangan: {int((df['_pkm_lepas'] & df['_abs_layak']).sum())} | dikecualikan: tipe "
          f"{int(df['_kecuali_tipe'].sum())}, jurnal mahasiswa {int((df['_mhs'] & ~df['_kecuali_tipe']).sum())}, "
          f"atribusi/duplikat {int((df['_atr'] & ~df['_kecuali_tipe'] & ~df['_mhs']).sum())}")
    return df, E, layak, docs


def umap_reduce(E: np.ndarray, n_components: int, nama: str) -> np.ndarray:
    """UMAP di-cache supaya tiap konfigurasi klaster memakai ruang yang PERSIS sama."""
    from umap import UMAP
    params = dict(UMAP_PARAMS, n_components=n_components)
    kunci = f"umap_{nama}_{params['n_neighbors']}_{params['n_components']}_{params['min_dist']}_{len(E)}.npy"
    path = BASE_DIR / "data" / "embedding" / kunci
    if path.exists():
        return np.load(path)
    t0 = time.time()
    R = UMAP(**params).fit_transform(E)
    np.save(path, R)
    print(f"UMAP {n_components}d selesai ({time.time() - t0:.0f} dtk) -> {path.name}")
    return R


POLA_TOKEN = r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b"


def pastikan_wordnet():
    """Cek data WordNet; kalau belum ada, coba unduh sekali."""
    import nltk
    try:
        nltk.data.find("corpora/wordnet.zip")
        return
    except LookupError:
        pass
    try:
        nltk.data.find("corpora/wordnet")
        return
    except LookupError:
        pass
    print("[i] Data WordNet belum ada -> mengunduh (sekali saja)...")
    if not nltk.download("wordnet", quiet=True):
        raise SystemExit("Gagal mengunduh WordNet. Jalankan manual: python -c \"import nltk; nltk.download('wordnet')\"")


class TokenLemma:
    """Tokenizer utk CountVectorizer: ambil token -> buang stopword -> lemmatisasi -> buang stopword lagi.
    Didefinisikan sbg class (bukan lambda) supaya bisa di-pickle. Hasil lemma di-cache per kata (cepat)."""

    def __init__(self, stop: set, lemmatisasi: bool = True):
        self.stop = set(stop)
        self.lemmatisasi = lemmatisasi
        self.pola = re.compile(POLA_TOKEN)
        self._lem = None
        self._cache = {}

    def _lemma(self, w: str) -> str:
        if not self.lemmatisasi or w in LEMMA_KECUALI or w.endswith("ics") or "-" in w:
            return w
        hasil = self._cache.get(w)
        if hasil is None:
            if self._lem is None:
                from nltk.stem import WordNetLemmatizer
                self._lem = WordNetLemmatizer()
            hasil = self._lem.lemmatize(w)          # pos default = kata benda (noun)
            if len(hasil) < 3:                      # jaga2: jangan sampai jadi token 1-2 huruf
                hasil = w
            self._cache[w] = hasil
        return hasil

    def __call__(self, teks: str):
        out = []
        for w in self.pola.findall(teks.lower()):
            if w in self.stop:
                continue
            l = self._lemma(w)
            if l not in self.stop:
                out.append(l)
        return out

    def __getstate__(self):                          # lemmatizer NLTK tidak perlu ikut disimpan
        d = self.__dict__.copy()
        d["_lem"] = None
        return d


class AnalyzerLemma:
    """Analyzer utk CountVectorizer: unigram + bigram dari token TokenLemma (bigram kata kembar dibuang)."""

    def __init__(self, stop: set, lemmatisasi: bool = True):
        self.token = TokenLemma(stop, lemmatisasi)

    def __call__(self, teks: str):
        t = self.token(teks)
        return t + [f"{a} {b}" for a, b in zip(t, t[1:]) if a != b]


def buat_vectorizer():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    stop = set(ENGLISH_STOP_WORDS) | set(STOPWORDS_TAMBAHAN)
    if LEMMATISASI:
        pastikan_wordnet()
    # PENTING: di BERTopic, vectorizer ini dijalankan pada 'dokumen per TOPIK' (semua abstrak satu topik digabung),
    # jadi min_df/max_df dihitung dalam satuan TOPIK, bukan paper -> biarkan longgar (min_df=1, tanpa max_df);
    # kata terlalu umum sudah ditangani stopword + reduce_frequent_words di c-TF-IDF.
    # Analyzer kustom: token -> stopword -> lemmatisasi -> unigram + bigram. Bigram dibentuk dari token SETELAH
    # stopword dibuang (sama dgn perilaku stop_words bawaan sklearn). Bigram kata kembar ('student student',
    # bisa muncul dari 'students student' setelah lemmatisasi) dibuang.
    return CountVectorizer(analyzer=AnalyzerLemma(stop, LEMMATISASI), min_df=1)


def buat_ctfidf():
    from bertopic.vectorizers import ClassTfidfTransformer
    return ClassTfidfTransformer(reduce_frequent_words=True)


_EMBED_KATA = None


def embedder_kata():
    """Embedding kata utk MMR. Dimuat sekali, hasil per kata di-cache (dipakai ulang di 20 konfigurasi)."""
    global _EMBED_KATA
    if _EMBED_KATA is None:
        from bertopic.backend import BaseEmbedder
        from sentence_transformers import SentenceTransformer

        class EmbedKataCache(BaseEmbedder):
            def __init__(self, nama):
                super().__init__()
                self.model = SentenceTransformer(nama)
                self.cache = {}

            def embed(self, documents, verbose=False):
                docs = list(documents)
                baru = [d for d in dict.fromkeys(docs) if d not in self.cache]
                if baru:
                    V = self.model.encode(baru, batch_size=64, show_progress_bar=False,
                                          normalize_embeddings=True)
                    self.cache.update(zip(baru, V))
                return np.vstack([self.cache[d] for d in docs])

        t0 = time.time()
        _EMBED_KATA = EmbedKataCache(MODEL_KATA_MMR)
        print(f"Model embedding kata utk MMR dimuat: {MODEL_KATA_MMR} ({time.time() - t0:.0f} dtk)")
    return _EMBED_KATA


def buat_representasi():
    if not MMR_AKTIF:
        return None
    from bertopic.representation import MaximalMarginalRelevance
    return MaximalMarginalRelevance(diversity=MMR_DIVERSITY, top_n_words=TOP_N_WORDS)


def _cek_peringatan_mmr(daftar):
    """BERTopic hanya MEMPERINGATKAN (tidak error) kalau MMR dilewati -> jadikan error supaya tidak lolos diam2."""
    for w in daftar:
        if "MaximalMarginalRelevance" in str(w.message):
            raise SystemExit(f"MMR tidak berjalan: {w.message}")


def buat_klaster(cfg: dict):
    if cfg["metode"] == "hdbscan":
        from hdbscan import HDBSCAN
        return HDBSCAN(min_cluster_size=cfg["min_cluster_size"], min_samples=cfg.get("min_samples"),
                       metric="euclidean", cluster_selection_method=cfg.get("seleksi", "eom"),
                       prediction_data=True)
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=cfg["k"], n_init=10, random_state=SEED)


def jalankan_bertopic(docs, R5, cfg):
    """Klaster dibentuk dari R5 (UMAP dari SPECTER2). embedding_model di sini HANYA dipakai MMR utk embedding
    kata label; dokumen tidak di-embed ulang karena embeddings=R5 sudah diberikan."""
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    tm = BERTopic(embedding_model=embedder_kata() if MMR_AKTIF else None,
                  umap_model=BaseDimensionalityReduction(),
                  hdbscan_model=buat_klaster(cfg), vectorizer_model=buat_vectorizer(),
                  ctfidf_model=buat_ctfidf(), representation_model=buat_representasi(),
                  top_n_words=TOP_N_WORDS, calculate_probabilities=False, verbose=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        topics, _ = tm.fit_transform(docs, embeddings=R5)
    _cek_peringatan_mmr(w)
    return tm, np.array(topics)


def perbarui_label(tm, docs, topics):
    """Hitung ulang label setelah anggota topik berubah. Semua komponen dioper ulang, karena update_topics()
    BERTopic mengganti ctfidf_model dgn bawaan & menghapus representation_model kalau tidak dioper."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tm.update_topics(docs, topics=list(map(int, topics)), top_n_words=TOP_N_WORDS,
                         vectorizer_model=buat_vectorizer(), ctfidf_model=buat_ctfidf(),
                         representation_model=buat_representasi())
    _cek_peringatan_mmr(w)


def kata_ctfidf_murni(tm, t: int, n: int = TOP_N_WORDS):
    """Kata teratas c-TF-IDF SEBELUM MMR (dibaca langsung dari matriks c-TF-IDF) -> utk perbandingan di laporan."""
    kata = tm.vectorizer_model.get_feature_names_out()
    baris = t + tm._outliers
    v = tm.c_tf_idf_[baris].toarray().ravel()
    idx = v.argsort()[::-1][:n]
    return [kata[i] for i in idx if v[i] > 0]


# ─────────────────────────────────────────────
# METRIK
# ─────────────────────────────────────────────
class Penilai:
    """Koherensi (gensim) memakai tokenisasi yang SAMA dengan vectorizer c-TF-IDF
    (stopword dibuang + lemmatisasi), jadi kata label dan teks pembanding sejalan."""

    def __init__(self, docs):
        from gensim.corpora import Dictionary
        self.analyzer = buat_vectorizer().build_analyzer()
        self.texts = [self.analyzer(d) for d in docs]
        self.dictionary = Dictionary(self.texts)

    def koherensi(self, tm, topics) -> dict:
        from gensim.models.coherencemodel import CoherenceModel
        kata = []
        for t in sorted(set(topics) - {-1}):
            w = [x for x, _ in (tm.get_topic(t) or [])][:TOP_N_WORDS]
            w = [x for x in w if x in self.dictionary.token2id]
            if len(w) >= 3:
                kata.append(w)
        if len(kata) < 2:
            return {"c_v": np.nan, "c_npmi": np.nan, "diversity": np.nan}
        hasil = {}
        for ukuran in ("c_v", "c_npmi"):
            cm = CoherenceModel(topics=kata, texts=self.texts, dictionary=self.dictionary, coherence=ukuran,
                                processes=1)
            hasil[ukuran] = round(cm.get_coherence(), 4)
        semua = [x for w in kata for x in w]
        hasil["diversity"] = round(len(set(semua)) / len(semua), 4)
        return hasil


def metrik(tm, topics, R5, penilai) -> dict:
    from sklearn.metrics import silhouette_score
    ada = topics != -1
    n_topik = len(set(topics[ada]))
    ukuran = pd.Series(topics[ada]).value_counts()
    sil = silhouette_score(R5[ada], topics[ada]) if n_topik >= 2 else np.nan
    m = {"n_topik": n_topik, "outlier_pct": round(100 * (1 - ada.mean()), 1),
         "topik_terbesar_pct": round(100 * ukuran.max() / len(topics), 1) if len(ukuran) else np.nan,
         "ukuran_median": int(ukuran.median()) if len(ukuran) else 0,
         "silhouette": round(float(sil), 4)}
    m.update(penilai.koherensi(tm, topics))
    m.update(label_dobel(tm, topics))
    return m


_LEM_CEK = None


def label_dobel(tm, topics) -> dict:
    """Hitung label yang berisi kata kembar beda bentuk (student & students, strategy & strategies).
    Selalu memakai WordNet, TERLEPAS dari setelan LEMMATISASI, supaya run dgn & tanpa lemmatisasi bisa dibandingkan.
      topik_label_dobel = jumlah topik yg labelnya punya >= 1 pasangan kembar
      slot_dobel        = total slot kata (dari 10 per topik) yg terbuang utk bentuk lain kata yg sama"""
    global _LEM_CEK
    if _LEM_CEK is None:
        pastikan_wordnet()
        from nltk.stem import WordNetLemmatizer
        _LEM_CEK = WordNetLemmatizer()

    def norm(term):
        return " ".join(w if (w in LEMMA_KECUALI or w.endswith("ics")) else _LEM_CEK.lemmatize(w)
                        for w in term.split())

    n_topik, slot = 0, 0
    for t in sorted(set(topics) - {-1}):
        kata = [x for x, _ in (tm.get_topic(t) or [])][:TOP_N_WORDS]
        bentuk = [norm(k) for k in kata]
        kembar = len(bentuk) - len(set(bentuk))
        if kembar:
            n_topik += 1
            slot += kembar
    return {"topik_label_dobel": n_topik, "slot_dobel": slot}


# ─────────────────────────────────────────────
# MODE: BANDINGKAN
# ─────────────────────────────────────────────
def nama_cfg(cfg: dict) -> str:
    if cfg["metode"] == "hdbscan":
        sel = "-leaf" if cfg.get("seleksi") == "leaf" else ""
        return f"HDBSCAN{sel} mcs={cfg['min_cluster_size']} ms={cfg.get('min_samples')}"
    return f"KMeans k={cfg['k']}"


def bandingkan():
    df, E, layak, docs = muat_data()
    R5 = umap_reduce(E[layak], 5, "dok")
    penilai = Penilai(docs)
    configs = [dict(metode="hdbscan", **g) for g in HDBSCAN_GRID] + [dict(metode="kmeans", k=k) for k in KMEANS_GRID]
    rows = []
    for n, cfg in enumerate(configs, 1):
        t0 = time.time()
        tm, topics = jalankan_bertopic(docs, R5, cfg)
        m = metrik(tm, topics, R5, penilai)
        label = nama_cfg(cfg)
        rows.append({"konfigurasi": label, **{k: v for k, v in cfg.items()}, **m,
                     "detik": round(time.time() - t0, 1)})
        print(f"[{n:2d}/{len(configs)}] {label:32s} topik={m['n_topik']:3d} outlier={m['outlier_pct']:5.1f}% "
              f"c_v={m['c_v']} npmi={m['c_npmi']} div={m['diversity']} sil={m['silhouette']} "
              f"label_dobel={m['topik_label_dobel']} topik/{m['slot_dobel']} slot")
    tab = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "perbandingan_klaster.csv"
    tab.to_csv(out, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 90)
    print("RINGKASAN (urut c_v). Pertimbangkan bersama: outlier kecil, diversity >= 0.7, jumlah topik yg masuk akal")
    print("=" * 90)
    kol = ["konfigurasi", "n_topik", "outlier_pct", "topik_terbesar_pct", "c_v", "c_npmi", "diversity", "silhouette",
           "topik_label_dobel", "slot_dobel"]
    print(tab.sort_values("c_v", ascending=False)[kol].to_string(index=False))
    kandidat = tab[(tab["diversity"] >= 0.7) & (tab["outlier_pct"] <= 30) & (tab["topik_terbesar_pct"] <= 20)]
    if len(kandidat):
        print("\nKandidat yang lolos syarat dasar (diversity>=0.7, outlier<=30%, topik terbesar<=20%):")
        for metode in ("hdbscan", "kmeans"):
            k = kandidat[kandidat["metode"] == metode].sort_values("c_v", ascending=False).head(3)
            if len(k):
                print(k[kol].to_string(index=False))
    print(f"\nTabel lengkap: {out}\nIsi FINAL di bagian atas skrip, lalu set MODE = \"final\".")


# ─────────────────────────────────────────────
# MODE: INTIP (lihat isi topik sebelum memilih)
# ─────────────────────────────────────────────
def intip():
    df, E, layak, docs = muat_data()
    R5 = umap_reduce(E[layak], 5, "dok")
    penilai = Penilai(docs)
    sub = df[layak].reset_index(drop=True)
    En = E[layak] / np.linalg.norm(E[layak], axis=1, keepdims=True)
    kol_prodi = next((c for c in ("prodi", "prodi_dosen", "program_studi") if c in sub.columns), None)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for cfg in INTIP:
        label = nama_cfg(cfg)
        tm, topics = jalankan_bertopic(docs, R5, cfg)
        m = metrik(tm, topics, R5, penilai)
        print("\n" + "#" * 100 + f"\n{label} | {m}\n" + "#" * 100)
        ukuran = pd.Series(topics).value_counts()
        rows = []
        for t in ukuran.index:
            idx = np.where(topics == t)[0]
            kata = ", ".join(w for w, _ in (tm.get_topic(int(t)) or [])[:8]) if t != -1 else "(outlier)"
            prodi = ""
            if kol_prodi:
                vc = sub.loc[idx, kol_prodi].str.split(r"[;|]").explode().str.strip()
                vc = vc[vc != ""].value_counts()
                prodi = "; ".join(f"{p} {100 * n / len(idx):.0f}%" for p, n in vc.head(3).items())
            if t != -1:   # 3 judul terdekat ke centroid topik (ruang SPECTER2), bukan 3 baris pertama
                Ei = En[idx]
                c = Ei.mean(axis=0)
                c = c / np.linalg.norm(c)
                idx_contoh = idx[np.argsort(-(Ei @ c))[:3]]
            else:
                idx_contoh = idx[:3]
            contoh = " | ".join(sub.loc[idx_contoh, "title_en"].str[:60])
            rows.append({"topik": int(t), "jumlah": len(idx), "pct": round(100 * len(idx) / len(topics), 1),
                         "kata_kunci": kata, "prodi_teratas": prodi, "contoh_judul": contoh})
            print(f"  T{int(t):>3} n={len(idx):4d} ({100 * len(idx) / len(topics):4.1f}%) | {kata[:85]}"
                  + (f"\n        prodi: {prodi[:95]}" if prodi else ""))
        nama_file = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
        pd.DataFrame(rows).to_csv(OUT_DIR / f"intip_{nama_file}.csv", index=False, encoding="utf-8-sig")
    print(f"\nRincian per konfigurasi (dgn contoh judul): {OUT_DIR}\\intip_*.csv")


# ─────────────────────────────────────────────
# MODE: FINAL
# ─────────────────────────────────────────────
def centroid(E: np.ndarray, labels: np.ndarray):
    ids = sorted(set(labels) - {-1})
    C = np.vstack([E[labels == t].mean(axis=0) for t in ids])
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    return ids, C


def tempel(E_query: np.ndarray, ids, C):
    Q = E_query / np.linalg.norm(E_query, axis=1, keepdims=True)
    S = Q @ C.T
    j = S.argmax(axis=1)
    return np.array(ids)[j], S[np.arange(len(j)), j]


def final():
    df, E, layak, docs = muat_data()
    R5 = umap_reduce(E[layak], 5, "dok")
    tm, topics = jalankan_bertopic(docs, R5, FINAL)
    penilai = Penilai(docs)
    m_awal = metrik(tm, topics, R5, penilai)
    print(f"Konfigurasi {FINAL}: {m_awal}")

    E_layak = E[layak]
    topik_awal = topics.copy()
    via = np.where(topics == -1, "outlier", "klaster").astype(object)
    sim = np.full(len(topics), np.nan)

    # centroid di ruang SPECTER2 penuh (bukan UMAP) -> dipakai juga utk saringan keunikan
    ids, C = centroid(E_layak, topics)
    batas = MIN_SIM_TEMPEL
    if batas == "auto":
        # batas = persentil ke-PERSENTIL_AUTO kemiripan ANGGOTA ASLI ke centroid topiknya (dipakai outlier & PkM)
        En = E_layak / np.linalg.norm(E_layak, axis=1, keepdims=True)
        pos = {t: j for j, t in enumerate(ids)}
        anggota = np.where(topics != -1)[0]
        s_anggota = np.einsum("ij,ij->i", En[anggota], C[[pos[t] for t in topics[anggota]]])
        batas = float(np.percentile(s_anggota, PERSENTIL_AUTO))
        print(f"Kemiripan anggota ke centroid topiknya: median {np.median(s_anggota):.3f}, "
              f"persentil {PERSENTIL_AUTO} = {batas:.3f} -> dipakai sbg batas tempel outlier & PkM")
    if REASSIGN_OUTLIER and (topics == -1).any():
        o = topics == -1
        t_baru, s_baru = tempel(E_layak[o], ids, C)
        print(f"Kemiripan outlier ke topik terdekat: median {np.median(s_baru):.3f}")
        ok = s_baru >= batas
        tt = topics[o]
        tt[ok] = t_baru[ok]
        topics[o] = tt
        sim[o] = s_baru
        via[o] = np.where(ok, "outlier->terdekat", "outlier")
        print(f"Outlier ditempel ke topik terdekat: {int(ok.sum())}/{int(o.sum())} | "
              f"tetap tanpa topik: {int((~ok).sum())} ({100 * (~ok).sum() / len(topics):.1f}% korpus)")
        perbarui_label(tm, docs, topics)
        ids, C = centroid(E_layak, topics)
    m_akhir = metrik(tm, topics, R5, penilai)
    print(f"Metrik setelah penempelan outlier (label diperbarui): {m_akhir}")

    # paper tanpa abstrak -> topik terdekat via embedding judul
    df["topik_awal"] = ""
    df["topik"] = ""
    df["topik_via"] = ""
    df["sim_ke_topik"] = ""
    li = np.where(layak)[0]
    df.loc[df.index[li], "topik_awal"] = topik_awal.astype(str)
    df.loc[df.index[li], "topik"] = topics.astype(str)
    df.loc[df.index[li], "topik_via"] = via
    df.loc[df.index[li], "sim_ke_topik"] = np.round(sim, 4).astype(str)
    tempel_judul = (~df["_abs_layak"] & ~df["_kecuali"]).to_numpy()      # tanpa abstrak layak (termasuk PkM)
    tempel_pkm = (df["_abs_layak"] & df["_pkm_lepas"]).to_numpy()          # PkM berabstrak, tidak membentuk topik
    df.loc[df["_atr"], "topik_via"] = "dikecualikan (atribusi/duplikat)"
    df.loc[df["_mhs"] & ~df["_kecuali_tipe"], "topik_via"] = "dikecualikan (jurnal mahasiswa)"
    df.loc[df["_kecuali_tipe"], "topik_via"] = "dikecualikan (tipe publikasi)"
    if tempel_judul.any():
        ni = np.where(tempel_judul)[0]
        t_j, s_j = tempel(E[tempel_judul], ids, C)
        df.loc[df.index[ni], "topik"] = t_j.astype(str)
        df.loc[df.index[ni], "topik_via"] = ["judul->terdekat" + (" (judul non-EN)" if j == "judul_asli" else "")
                                             for j in df.loc[df.index[ni], "jenis_teks"]]
        df.loc[df.index[ni], "sim_ke_topik"] = np.round(s_j, 4).astype(str)
    if tempel_pkm.any():
        npk = np.where(tempel_pkm)[0]
        t_p, s_p = tempel(E[tempel_pkm], ids, C)
        ok_p = s_p >= batas
        df.loc[df.index[npk], "topik"] = np.where(ok_p, t_p.astype(str), "-1")
        df.loc[df.index[npk], "topik_via"] = np.where(ok_p, "pkm->terdekat", "pkm (di bawah batas)")
        df.loc[df.index[npk], "sim_ke_topik"] = np.round(s_p, 4).astype(str)
        print(f"PkM (berabstrak) ditempel ke topik riset terdekat: {int(ok_p.sum())}/{len(npk)} | "
              f"di bawah batas (tanpa topik): {int((~ok_p).sum())}")
    df["sim_ke_topik"] = df["sim_ke_topik"].replace("nan", "")

    # ── simpan ──
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kol = [c for c in ["paper_id", "judul", "title_en", "tahun", "sumber", "jurnal", "prodi", "dosen_cocok",
                       "tipe_norm", "tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan", "pkm", "layak_topik_final", "jenis_teks", "topik_awal", "topik", "topik_via", "sim_ke_topik",
                       "sinta_tier_historis", "scopus_tier_akhir", "jurnal_internal_petra"] if c in df.columns]
    df[kol].to_csv(OUT_DIR / "dokumen_topik.csv", index=False, encoding="utf-8-sig")

    info = tm.get_topic_info()
    # contoh judul = 3 paper pembentuk topik yang PALING DEKAT ke centroid topiknya (cosine, ruang SPECTER2 768 d)
    En = E_layak / np.linalg.norm(E_layak, axis=1, keepdims=True)
    pos = {t: j for j, t in enumerate(ids)}
    judul_layak = df.loc[layak, "title_en"].tolist()
    judul_by_topik = {}
    for t in ids:
        anggota = np.where(topics == t)[0]
        s_ang = En[anggota] @ C[pos[t]]
        judul_by_topik[str(t)] = [judul_layak[i] for i in anggota[np.argsort(-s_ang)[:3]]]
    rows = []
    for _, r in info.iterrows():
        t = int(r["Topic"])
        kata = tm.get_topic(t) or []
        rows.append({"topik": t, "jumlah_pembentuk": int(r["Count"]),
                     "jumlah_total": int((df["topik"] == str(t)).sum()),
                     "kata_kunci": ", ".join(w for w, _ in kata[:TOP_N_WORDS]),
                     "kata_ctfidf_tanpa_mmr": ", ".join(kata_ctfidf_murni(tm, t)),
                     "bobot_ctfidf": json.dumps({w: round(float(s), 4) for w, s in kata[:TOP_N_WORDS]}),
                     "contoh_judul": " | ".join(judul_by_topik.get(str(t), []))})
    pd.DataFrame(rows).to_csv(OUT_DIR / "topik_info.csv", index=False, encoding="utf-8-sig")
    np.save(OUT_DIR / "centroid_topik_specter2.npy", C)
    pd.DataFrame({"topik": ids}).to_csv(OUT_DIR / "centroid_topik_specter2_ids.csv", index=False)
    with open(OUT_DIR / "konfigurasi_final.json", "w", encoding="utf-8") as f:
        json.dump({"FINAL": FINAL, "UMAP": UMAP_PARAMS, "REASSIGN_OUTLIER": REASSIGN_OUTLIER,
                   "MIN_SIM_TEMPEL": MIN_SIM_TEMPEL, "MAHASISWA_DIKECUALIKAN": MAHASISWA_DIKECUALIKAN,
                   "PKM_TIDAK_MEMBENTUK_TOPIK": PKM_TIDAK_MEMBENTUK_TOPIK,
                   "batas_tempel_dipakai": batas, "metrik_awal": m_awal,
                   "metrik_setelah_tempel": m_akhir,
                   "LABEL": {"lemmatisasi": LEMMATISASI, "lemma_kecuali": sorted(LEMMA_KECUALI),
                             "mmr": MMR_AKTIF, "mmr_diversity": MMR_DIVERSITY, "model_kata_mmr": MODEL_KATA_MMR,
                             "top_n_words": TOP_N_WORDS, "ngram": [1, 2], "reduce_frequent_words": True}},
                  f, indent=2, default=str)

    # visualisasi
    try:
        R2 = umap_reduce(E_layak, 2, "dok2d")
        judul = df.loc[layak, "title_en"].tolist()
        tm.visualize_documents(judul, reduced_embeddings=R2, hide_annotations=False).write_html(
            OUT_DIR / "peta_dokumen.html")
        tm.visualize_barchart(top_n_topics=min(30, len(ids)), n_words=8).write_html(OUT_DIR / "barchart_topik.html")
    except Exception as e:   # noqa: BLE001
        print(f"[!] Visualisasi gagal: {str(e)[:150]}")
    try:
        tm.save(OUT_DIR / "model_bertopic", serialization="safetensors", save_ctfidf=True, save_embedding_model=False)
    except Exception as e:   # noqa: BLE001
        # tokenizer lemmatisasi kustom bisa membuat simpan-config gagal; hasil CSV tetap lengkap, model hanya cadangan
        print(f"[!] Simpan model gagal (tidak memengaruhi CSV hasil): {str(e)[:150]}")

    print("\n" + "=" * 70)
    print(f"Topik: {len(ids)} | paper per jalur:")
    print(df["topik_via"].replace("", "(tanpa topik)").value_counts().to_string())
    print(f"\nOutput di {OUT_DIR}: dokumen_topik.csv, topik_info.csv, centroid_topik_specter2.npy, "
          "peta_dokumen.html, barchart_topik.html")


if __name__ == "__main__":
    np.random.seed(SEED)
    if MODE == "bandingkan":
        bandingkan()
    elif MODE == "intip":
        intip()
    elif MODE == "final":
        final()
    else:
        raise SystemExit('MODE harus "bandingkan", "intip", atau "final"')