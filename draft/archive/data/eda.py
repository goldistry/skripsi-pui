import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
from pathlib import Path

# ── 1. Directories & Setup ────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "publikasi"
EDA_DIR = BASE_DIR / "data" / "eda_visuals"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# Ganti dengan nama file final hasil patching Anda
FILE_INPUT = DATA_DIR / "data_publikasi_FINAL_PATCHED_terbaru.csv"

# Mengatur gaya visual grafik agar elegan (standar publikasi akademik)
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'figure.max_open_warning': 0}) # Mencegah warning memori

# ── 2. Utility: Explode Authors ───────────────────────────────────────────────
def get_exploded_authors(df: pd.DataFrame) -> pd.DataFrame:
    """Memecah kolom 'penulis' yang berisi banyak nama menjadi baris individu."""
    # Hapus baris yang penulisnya kosong
    df_authors = df.dropna(subset=['penulis']).copy()
    # Pisahkan nama berdasarkan titik koma
    df_authors['penulis_tunggal'] = df_authors['penulis'].apply(lambda x: [author.strip() for author in str(x).split(';')])
    # Explode: 1 paper dengan 3 penulis akan menjadi 3 baris terpisah
    return df_authors.explode('penulis_tunggal')

# ── 3. Module A: Data Integrity Check ─────────────────────────────────────────
def plot_missing_values(df: pd.DataFrame):
    """Visualisasi persentase data yang kosong (Missing Values)."""
    missing_pct = (df.isnull().sum() / len(df)) * 100
    missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=False)
    
    if not missing_pct.empty:
        plt.figure(figsize=(10, 6))
        sns.barplot(x=missing_pct.values, y=missing_pct.index, color="salmon")
        plt.title("Persentase Kekosongan Data (Missing Values)", fontsize=14, pad=15)
        plt.xlabel("Persentase (%)")
        plt.tight_layout()
        plt.savefig(EDA_DIR / "01_missing_values.png", dpi=300)
        plt.close()

def plot_language_distribution(df: pd.DataFrame):
    """Visualisasi proporsi bahasa hasil deteksi Gemini."""
    plt.figure(figsize=(12, 5))
    
    # Subplot 1: Bahasa Judul
    plt.subplot(1, 2, 1)
    title_langs = df['bahasa_judul_asli'].value_counts()
    plt.pie(title_langs, labels=title_langs.index, autopct='%1.1f%%', startangle=90, colors=sns.color_palette("pastel"))
    plt.title("Distribusi Bahasa Judul")
    
    # Subplot 2: Bahasa Abstrak
    plt.subplot(1, 2, 2)
    abs_langs = df['bahasa_abstrak_asli'].value_counts()
    plt.pie(abs_langs, labels=abs_langs.index, autopct='%1.1f%%', startangle=90, colors=sns.color_palette("pastel"))
    plt.title("Distribusi Bahasa Abstrak")
    
    plt.tight_layout()
    plt.savefig(EDA_DIR / "02_language_distribution.png", dpi=300)
    plt.close()

# ── 4. Module B: HR Performance & Productivity ────────────────────────────────
def plot_publication_trend(df: pd.DataFrame):
    """Melihat tren jumlah publikasi dari tahun ke tahun berdasarkan tipenya."""
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='tahun', hue='tipe_publikasi', order=sorted(df['tahun'].dropna().unique()))
    plt.title("Tren Publikasi PCU (2021-2026)", fontsize=14, pad=15)
    plt.xlabel("Tahun Publikasi")
    plt.ylabel("Jumlah Dokumen")
    plt.legend(title="Tipe Publikasi")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "03_publication_trend.png", dpi=300)
    plt.close()

def plot_tier_distribution(df: pd.DataFrame):
    """Melihat sebaran kualitas jurnal (Scopus Q-Tier dan SINTA Tier)."""
    plt.figure(figsize=(14, 6))
    
    # Subplot 1: Scopus Quartile
    plt.subplot(1, 2, 1)
    q_order = ['Q1', 'Q2', 'Q3', 'Q4', 'Unranked']
    sns.countplot(data=df, y='scopus_rata_rata_q', order=[q for q in q_order if q in df['scopus_rata_rata_q'].unique()], palette="viridis")
    plt.title("Distribusi Scopus Quartile")
    plt.xlabel("Jumlah Paper")
    plt.ylabel("Quartile")
    
    # Subplot 2: SINTA Tier
    plt.subplot(1, 2, 2)
    sinta_order = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'Unranked']
    sns.countplot(data=df, y='sinta_tier_historis', order=[s for s in sinta_order if s in df['sinta_tier_historis'].unique()], palette="magma")
    plt.title("Distribusi SINTA Tier")
    plt.xlabel("Jumlah Paper")
    plt.ylabel("SINTA")
    
    plt.tight_layout()
    plt.savefig(EDA_DIR / "04_tier_distribution.png", dpi=300)
    plt.close()

def plot_top_authors(df: pd.DataFrame):
    """Mencari 15 dosen paling produktif di dalam dataset."""
    df_exploded = get_exploded_authors(df)
    top_authors = df_exploded['penulis_tunggal'].value_counts().head(15)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x=top_authors.values, y=top_authors.index, palette="mako")
    plt.title("Top 15 Penulis Paling Produktif", fontsize=14, pad=15)
    plt.xlabel("Total Keterlibatan Publikasi")
    plt.ylabel("Nama Penulis")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "05_top_authors.png", dpi=300)
    plt.close()

# ── 5. Module C: NLP Pre-Processing Evaluation ────────────────────────────────
def plot_abstract_length(df: pd.DataFrame):
    """Melihat sebaran jumlah kata dalam abstrak untuk validasi Topic Mapping."""
    df_nlp = df.dropna(subset=['abstract']).copy()
    # Hitung jumlah kata dengan memisahkan spasi
    df_nlp['word_count'] = df_nlp['abstract'].apply(lambda x: len(str(x).split()))
    
    plt.figure(figsize=(10, 6))
    sns.histplot(df_nlp['word_count'], bins=50, kde=True, color="teal")
    plt.title("Distribusi Panjang Kata Abstrak", fontsize=14, pad=15)
    plt.xlabel("Jumlah Kata")
    plt.ylabel("Frekuensi")
    
    # Menambahkan garis rata-rata (mean)
    mean_len = df_nlp['word_count'].mean()
    plt.axvline(mean_len, color='red', linestyle='dashed', linewidth=2, label=f'Rata-rata: {mean_len:.0f} kata')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(EDA_DIR / "06_abstract_length.png", dpi=300)
    plt.close()

def plot_top_words_english(df: pd.DataFrame):
    """Mengekstrak 20 kata benda/teknis paling sering muncul di abstrak bahasa Inggris."""
    # Hanya ambil paper yang sudah dideteksi 'en' oleh Gemini
    df_en = df[df['bahasa_abstrak_asli'] == 'en'].dropna(subset=['abstract'])
    
    all_text = " ".join(df_en['abstract'].astype(str)).lower()
    # Hapus simbol dan angka, hanya sisakan alfabet
    clean_text = re.sub(r'[^a-z\s]', '', all_text)
    words = clean_text.split()
    
    # Daftar stop words sederhana (kata sambung yang tidak punya makna riset)
    stopwords = set(["the", "and", "of", "to", "in", "a", "is", "for", "that", "this", "with", "on", "as", "are", "by", "an", "we", "study", "research", "paper", "results", "from", "at", "be", "it", "which", "can", "has", "have", "was", "were"])
    filtered_words = [w for w in words if w not in stopwords and len(w) > 3]
    
    word_counts = Counter(filtered_words).most_common(20)
    words_df = pd.DataFrame(word_counts, columns=['Kata', 'Frekuensi'])
    
    plt.figure(figsize=(12, 8))
    sns.barplot(data=words_df, x='Frekuensi', y='Kata', palette="rocket")
    plt.title("20 Kata Paling Sering Muncul (Abstrak Bahasa Inggris)", fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "07_top_english_words.png", dpi=300)
    plt.close()

# ── 6. Main Execution ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"[*] Membaca data master dari:\n{FILE_INPUT}")
    
    if not FILE_INPUT.exists():
        print("[!] ERROR: File tidak ditemukan. Sesuaikan nama file di baris 15.")
        exit()
        
    df = pd.read_csv(FILE_INPUT)
    print(f"[*] Total dokumen yang dianalisis: {len(df)}")
    
    print("\n[1/3] Menjalankan Data Integrity Check...")
    plot_missing_values(df)
    plot_language_distribution(df)
    
    print("[2/3] Menjalankan HR Performance Analysis...")
    plot_publication_trend(df)
    plot_tier_distribution(df)
    plot_top_authors(df)
    
    print("[3/3] Menjalankan NLP Pre-EDA...")
    plot_abstract_length(df)
    plot_top_words_english(df)
    
    print(f"\n[✓] EDA SELESAI! Semua grafik telah disimpan di folder:\n{EDA_DIR}")