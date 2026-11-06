"""
SPECTER2 Cross-Language Test — Apakah Translasi Merusak Embedding?
===================================================================
PERTANYAAN YANG DIJAWAB:
  Paper Indo yang ditranslate Gemini — apakah mendarat di cluster topik
  yang BENAR (bercampur dengan paper Inggris se-topik), atau malah
  berkumpul sendiri terpisah karena "artefak bahasa"?

  ✓ TRANSLASI OKE     : paper Indo-translated bisnis tetangganya paper
     bisnis (EN maupun ID). Bahasa BUKAN sumbu pemisah. → translasi valid,
     seluruh pipeline translasi+validasi worth dilanjutkan.

  ✗ ARTEFAK BAHASA    : semua paper Indo-translated saling berkumpul
     terlepas topik, terpisah dari paper Inggris. → embedding membedakan
     asal-bahasa, bukan topik. Masalah serius untuk peta topik.

DATA: paper Petra ASLI (bukan sintetis).
  - {EN} = sudah Inggris, langsung embed.
  - {ID} = Indo asli, ditranslate Gemini saat runtime via translate.py.

CARA PAKAI:
  Letakkan file ini SE-FOLDER dengan translate.py & smoke_test.py:
    (folder app/preprocessing/translation/ — sama dengan translate.py)
  Lalu jalankan:  python specter2_crosslang_test.py
  Butuh: translate.py (untuk Gemini) + adapters/transformers/torch (SPECTER2).
"""

import numpy as np
from numpy.linalg import norm

# Import fungsi translasi yang SUDAH ADA (jangan duplikasi logika)
from translate import translate_title_and_abstract

LOAD_METHOD = "adapter"
TOP_K = 3

# ══════════════════════════════════════════════════════════════════════════════
# DATA — paper Petra asli
# ══════════════════════════════════════════════════════════════════════════════
PAPERS = [
    {
        "bucket": "biz_survey", "lang": "EN", "needs_translate": False,
        "title": "Factors Affecting Customer Satisfaction and Loyalty in Online Food Delivery Service during the COVID-19 Pandemic: Its Relation with Open Innovation",
        "abstract": "Online food delivery service (OFDS) has been widely utilized during the new normal of the COVID-19 pandemic, especially in a developing country such as Indonesia. The purpose of this study was to determine factors influencing customer satisfaction and loyalty in OFDS during the new normal of the COVID-19 pandemic in Indonesia by utilizing the extended theory of planned behavior (TPB) approach. A total of 253 respondents voluntarily participated and answered 65 questions. Structural equation modeling (SEM) indicated that hedonic motivation (HM) was found to have the highest effect on customer satisfaction, followed by price (P), information quality (IQ), and promotion (PRO). Interestingly, this study found out that usability factors, such as navigational design (ND) and perceived ease of use (PEOU) were not significant to customer satisfaction and loyalty in OFDS during the new normal of COVID-19. This study can be the theoretical foundation that could be very beneficial for OFDS investors, IT engineers, and even academicians. Finally, this study can be applied and extended to determine factors influencing customer satisfaction and loyalty in OFDS during the new normal of COVID-19 in other countries.",
    },
    {
        "bucket": "biz_survey", "lang": "EN", "needs_translate": False,
        "title": "Supply Chain Integration Enables Resilience, Flexibility, and Innovation to Improve Business Performance in COVID-19 Era",
        "abstract": "The COVID-19 pandemic has brought about a sudden change from normal conditions to disruption conditions, and industrial sectors have experienced eroded growth. In particular, the manufacturing industry experienced a slowdown due to the sudden disruption in supply and demand. This situation stimulates the manufacturing industry to recover from this current challenging disruption. This study investigates the impact of supply chain integration on business performance through supply chain resilience, supply chain flexibility, and innovation system in Indonesia’s manufacturing companies. Data collection has obtained as many as 470 questionnaires considered valid for further analysis. Data analysis used the partial least square (PLS) technique using smartPLS software version 3.0. The results show that supply chain integration affects innovation system, supply chain flexibility, and supply chain resilience because of its ability to share complete product information and share production planning. Innovation systems and supply chain flexibility enhance supply chain resilience through the ability to deal with sudden changes in customer demand and production problems. Supply chain integration improves business performance through innovation, supply chain flexibility, and supply chain resilience in the COVID-19 era. This research could be the best practice for managers in restoring manufacturing performance quickly. This study also contributes to the current research in supply chain management.",
    },
    {
        "bucket": "biz_survey", "lang": "EN", "needs_translate": False,
        "title": "Impact of Internal Integration, Supply Chain Partnership, Supply Chain Agility, and Supply Chain Resilience on Sustainable Advantage",
        "abstract": "The global order has suddenly changed due to the COVID-19 pandemic. Many countries, including Indonesia, have applied lockdown policies to stop the spread of COVID-19. Lockdown policies have disrupted the supply of raw materials and the demand for finished goods. The manufacturing industry is one of the sectors that has suffered most in this situation, and they have struggled to reconfigure their internal and external supply chain network and partnership. This study examined the impact of internal integration, supply chain partnership, supply chain agility, and supply chain resilience on sustainable advantage. The participants of this study were from manufacturing companies in Indonesia. For data collection, a questionnaire was used, with a five-point Likert scale to obtain the respondents’ opinions. Using Google Form link, the questionnaire was distributed via email and the WhatsApp social media application to the predetermined set of manufacturing companies. Respondents filled out 672 questionnaires, and 456 respondents (corresponding to 67.86%) filled it out correctly and were considered valid for further analysis. Partial least squares (PLS) regression was used to analyze the data using the SmartPLS software version 3.3. The results supported all nine hypotheses proposed. Internal integration through interdepartmental data sharing affects supply chain (SC) partnerships, SC agility, and SC resilience. Moreover, SC partnerships, through the on-time delivery of materials and by coping with changing demand, improve SC agility, SC resilience, and sustainable advantages. SC agility, in keeping the production process running normally and regulating the production capacity, affects SC resilience and sustainable advantage. SC resilience improves sustainable advantage by providing timely product delivery and reliable sales volumes in pandemic conditions. These results provide insights for managers into enhancing the sustainable advantage by improving supply chain agility, supply chain resilience, and supply chain partnerships. This study could contribute and extend the acceptance of previous studies in the context of the manufacturing industry.",
    },
    {
        "bucket": "material", "lang": "EN", "needs_translate": False,
        "title": "Biobased PLA/sugarcane bagasse fiber composites: Effect of fiber characteristics and interfacial adhesion on properties",
        "abstract": "PLA/sugarcane bagasse fiber composites were prepared by injection molding from two fractions of fibers with different fiber characteristics, which were determined before and after processing. Interfacial adhesion was modified by a maleated PLA coupling agent. The mechanical properties of the composites were characterized by tensile and impact testing, while local deformation processes by acoustic emission testing and microscopy. The results showed that considerable attrition takes place during melt processing in both the length and diameter of the fibers. The originally different batches of short and long fibers have similar dimensions after processing. Interfacial adhesion between PLA and bagasse is inherently good, thus coupling does not improve properties. Shear yielding and fiber fracture consume sufficiently energy to increase the impact resistance. Sugarcane bagasse fibers considerably increase the stiffness of PLA, result in almost constant tensile strength and increase impact resistance yielding a material with reasonable combination of properties for structural applications.",
    },
    {
        "bucket": "biz_survey", "lang": "ID", "needs_translate": True,
        "title": "PENGARUH KUALITAS PRODUK DAN KUALITAS LAYANAN TERHADAP KEPUASAN KONSUMEN DAN MINAT BELI ULANG DI WIZZ DRIVE THRU GELATO SURABAYA",
        "abstract": "Tujuan dari penelitian adalah menganalisis pengaruh kualitas produk dan kualitas layanan terhadap kepuasan konsumen dan minat beli ulang di Wizz Drive Thru Gelato Surabaya. Metode penelitian kuantitatif dengan lima-skala Likert sebagai metode pengukurannya. Populasi dalam penelitian adalah seluruh konsumen yang telah berkunjung dan membeli di Wizz Gelato dengan jumlah sampel 120 responden, dimana pengambilan sampel menggunakan purposive sampling. Alat analisis menggunakan SmartPLS. Hasil penelitian menunjukkan bahwa kualitas produk berpengaruh positif namun tidak signifikan; kualitas layanan berpengaruh positif signifikan terhadap kepuasan konsumen; kepuasan konsumen berpengaruh positif signifikan terhadap minat beli ulang. Kualitas produk berpengaruh positif dan tidak signifikan terhadap minat beli ulang dengan kepuasan konsumen sebagai variabel mediasi. Terakhir, kualitas layanan berpengaruh positif dan signifikan terhadap minat beli ulang dengan kepuasan konsumen sebagai variabel mediasi.",
    },
    {
        "bucket": "biz_survey", "lang": "ID", "needs_translate": True,
        "title": "PENDAMPINGAN PEMANFAATAN TEKNOLOGI DIGITAL SEBAGAI STRATEGI PEMASARAN UMKM NURUL ISMIATI",
        "abstract": "Usaha mikro, Kecil, dan Menengah (UMKM) merupakan pilar utama perekonomian Indonesia, di era digital saat ini, pemanfaatan teknologi digital menjadi faktor penting dalam meningkatkan daya saing dan memperluas jangkauan pasar. UMKM di Dusun Tegal Sari, Sidoarjo menerima bimbingan dalam bentuk pelatihan dan pendampingan terkait pemanfaatan platform digital, termasuk media sosial, pasar online, dan situs web, dengan tujuan untuk meningkatkan kapasitas mereka dalam mempromosikan produk mereka. Tujuan dari kegiatan ini adalah untuk meningkatkan kemampuan promosi UMKM melalui penyediaan bimbingan dan pelatihan dalam pemanfaatan platform e-commerce dan situs web sebagai media pemasaran dan penjualan. Metode yang digunakan meliputi pelatihan pemasaran digital, pelatihan pemanfaatan instagram sebagai platform media sosial, pembuatan akun e-commerce, dan pelatihan pemanfaatan situs web, dengan penerapan strategi ini, UMKM di Dusun Tegal Sari, Sidoarjo dapat mengalami pertumbuhan dan perluasan basis konsumen, serta mampu meningkatkan jangkauan pasar dan daya saing di era digital.",
    },
    {
        "bucket": "biz_survey", "lang": "ID", "needs_translate": True,
        "title": "PkM Melalui Pemanfaatan Mesin Kompos Organik di Kampung Herbal untuk Optimalisasi Kinerja Hasil Proses Perajangan Bahan Sampah Organik",
        "abstract": "Kelurahan Nginden Jangkungan merupakan salah satu bagian dari Kelurahan di Wilayah Kecamatan Sukolilo Kota Surabaya yang berada pada provinsi Jawa Timur dimana Kelurahan ini terkenal dengan sebutan Kampung Herbal. Di Kampung Herbal ini, penduduk setempat memanfaatkan tanah aset pemerintah kota yang dulu merupakan rawa dengan membudidayakan tanaman herbal. Permasalahan yang ditemukan adalah banyaknya sampah penduduk dan ranting kayu dan dedaunan di lingkungan sekitar yang belum termanfaatkan secara menyeluruh dengan optimal yang dapat menyebabkan lingkungan sekitar menjadi tercemar berupa bau yang tidak sedap, banjir, dan bahkan mendatangkan berbagai penyakit. Selain itu, kebutuhan akan pupuk organik untuk budidaya tanaman yang berada di kampung herbal membutuhkan biaya operasional yang tidak sedikit untuk pemenuhan kecukupan nutrisi tanaman yang ada di Kampung Herbal tersebut. Solusi permasalahan yang dapat dilakukan untuk mengatasi hal tersebut adalah perlunya pengadaan mesin kompos organik untuk mengendalikan sampah supaya tidak tercemar dan perlunya pengadaan pupuk organik sendiri mendukung budidaya tanaman yang digunakan untuk proses pembimbitan dan pemenuhan nutrisi bagi tanamanan herbal tersebut dengan biaya yang murah dan terjangkau termasuk menciptakan Ruang Terbuka Hijau (RTH). Adapun metode pelaksanaan dilakukan dengan beberapa tahapan antara lain melakukan diskusi dan tanya jawab, melakukan peninjauan lapangan, melakukan sosialisasi dan pendampingan cara pembuatan pupuk kompos organik, melakukan proses perajangan, serta melakukan proses komposting secara kimiawi. Pada akhir tahapan ditunjukkan kinerja optimal mesin kompos yang telah berhasil melakukan proses perajangan mandiri secara sempurna dalam ukuran paling kecil berkisar 63% dari target awalnya 60% sebagai bahan dasar untuk proses komposting guna menghasilkan pupuk kompos organik yang berkualitas.",
    },
    {
        "bucket": "biz_survey", "lang": "ID", "needs_translate": True,
        "title": "TINGKAT KEPUASAN KONTRAKTOR TERHADAP KINERJA KONSULTAN MANAJEMEN KONSTRUKSI DI SURABAYA",
        "abstract": "Kinerja konsultan manajemen konstruksi merupakan faktor yang menentukan proses konstruksi akan memenuhi target dari owner. Penelitian bertujuan untuk mencari tingkat kepentingan kinerja konsultan manajemen konstruksi, tingkat penerapan kinerja konsultan manajemen konstruksi, indikator kinerja konsultan manajemen konstruksi yang perlu untuk ditingkatkan penerapannya serta tingkat kepuasan kontraktor terhadap kinerja konsultan manajemen konstruksi. Data diolah dengan nilai mean, importance performance analysis, dan customer satisfaction index. Hasil dari pengolahan data, ditemukan bahwa kinerja konsultan manajemen konstruksi dinilai penting dan telah diterapkan dengan baik menurut kontraktor. Indikator yang perlu untuk ditingkatkan penerapannya yaitu kemampuan menganalisa situasi dengan akurat, mengontrol biaya agar efisien dan sesuai dengan kontrak, serta membantu mengurangi komplain dari owner dan partisipan proyek. Kontraktor di Surabaya puas terhadap kinerja dari konsultan manajemen konstruksi secara keseluruhan.",
    },
    {
        "bucket": "material", "lang": "ID", "needs_translate": True,
        "title": "APLIKASI VALUE ENGINEERING PADA PEMILIHAN ELEMEN FASAD",
        "abstract": "Perkembangan tampak bangunan konstruksi khususnya pada pemilihan material fasad menjadi hal yang tidak dapat diremehkan untuk mencegah kecacatan dalam sistem fasad yang terintegrasi pada bangunan. Penerapan Rekayasa Nilai pada elemen fasad secara sistematis dapat memberikan alternatif terbaik dalam pemilihan material fasad. Penerapan Rekayasa Nilai akan dilaksanakan bangunan Showroom yang memiliki sistem fasad dan pada elemen fasad tersebut akan diterapkan rencana kerja Rekayasa Analisa yaitu tahap informasi, tahap kreatif, tahap analisa, dan tahap rekomendasi. Elemen yang telah melewati rencana kerja Rekayasa Nilai selanjutnya akan dianalisa lebih detail secara keuntungan dan kerugian nya untuk mendapatkan hasil yang optimal. Dengan penerapan Rekayasa Nilai pada pemilihan elemen fasad pada bangunan Showroom Adiputro didapatkan Alternatif pengganti pada bagian Kaca Showroom adalah Laminated Glass sedangkan untuk alternatif pengganti double skin façade showroom adalah Aluminium Luxalon Miniwave.",
    },
    {
        "bucket": "material", "lang": "ID", "needs_translate": True,
        "title": "Analisis Kenyamanan Desain Interior di Supermarket Studi Kasus : Ranch Market dan The Gourmet",
        "abstract": "Dalam desain interior, kenyamanan sama pentingnya dengan keindahan desain. Tanpa kenyamanan, pengguna hanya dapat menikmati desain sejauh mata berjalan tetapi tidak dapat digunakan oleh pengguna karenanya nilai desain terdegradasi karena desain interior tergantung pada kenyamanan, kualitas, dan estetika. Tanpa kenyamanan dalam desain interior, estetikanya tidak bisa dinikmati. Dengan demikian, kenyamanan dalam desain interior harus hadir pada elemen kunci di interior agar desain dapat ditangkap oleh orang yang melihatnya. Angka yang paling tinggi pada pengguna adalah interior ritel. Desain toko ritel telah mengambil dunia interior dengan sungguh-sungguh, karena ritel selain dari produk yang dijualnya, desain interior sangat mengambil kesuksesan toko ritel. Seiring dengan meningkatnya kebutuhan, toko-toko telah naik untuk memberikan tuntutan tinggi dalam kebutuhan sehari-hari. Sebagian besar kebutuhan sehari-hari adalah produk makanan, kebersihan, dan kebutuhan lainnya yang banyak ditemukan di Supermarket yang berada di banyak lokasi pedesaan di Surabaya. Di Surabaya saja, toko ritel adalah jantung dan jiwa terhadap kesehatan keuangan dan interaksi sosialnya di masyarakat lebih lanjut, Supermarket telah tumbuh dalam desain interiornya juga merupakan barang dagangan visual yang dikandungnya. Pada akun itu, penelitian ini berfokus pada analisis lebih lanjut ke dalam kenyamanan yang sesuai dalam desain interior yang menunjukkan apakah objek yang kami teliti, mengambil kenyamanan desain interior karena rencana desain toko. Metode yang digunakan pada penilitian ini adalah metode observasi langsung objek dan analisa. Dalam analisa penilitian, ditemukan bahwa objek yang diteliti masih cukup memenuhi standar kenyamanan interior, meskipun masih ada kekurangan dalam desain yang bisa lebih dikembangkan lagi.",
    },
    {
        "bucket": "material", "lang": "ID", "needs_translate": True,
        "title": "Eksplorasi Teknik Pengelolaan Limbah Masker Bekas Menjadi Material Produk Interior",
        "abstract": "Virus Covid-19 saat ini mewabah ke seluruh dunia yang menjadi fenomena pandemic di abad 21 ini. Virus ini mudah menular lewat interaksi antar manusia dan menyerang sistem pernafasan. Untuk mencegah penularan tersebut pemakaian masker medis sangat disarankan bagi setiap orang untuk menyaring partikel virus sehingga tidak terhirup ke dalam sistem pernafasan. Penggunaan masker medis secara massal ini menyebabkan terjadinya penumpukan limbah masker bekas yang sangat banyak dan belum bisa dikelola dengan baik. Penelitian ini bertujuan untuk menemukan teknik mengolah limbah masker dengan bantuan teknik mix media, daur ulang, dan teknik pemanasan. Metode penelitian yang digunakan adalah kualitatif dan eksperimen. Hasil Penelitian ini menemukan teknik terbaik untuk mengolah limbah masker. Teknik terbaik yang dihasilkan adalah teknik heating dalam mengolah limbah masker secara maksimal.",
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# SPECTER2 (cara load yang sudah terbukti jalan di mesinmu)
# ══════════════════════════════════════════════════════════════════════════════
def load_specter2_adapter():
    from transformers import AutoTokenizer
    from adapters import AutoAdapterModel
    tokenizer = AutoTokenizer.from_pretrained("allenai/specter2_base")
    model = AutoAdapterModel.from_pretrained("allenai/specter2_base")
    adapter_name = model.load_adapter("allenai/specter2", load_as="specter2")
    model.set_active_adapters(adapter_name)
    model.eval()
    print("Active adapters:", model.active_adapters)
    return tokenizer, model


def embed_adapter(tokenizer, model, texts):
    import torch
    inputs = tokenizer(texts, padding=True, truncation=True,
                       return_tensors="pt", return_token_type_ids=False,
                       max_length=512)
    with torch.no_grad():
        output = model(**inputs)
    return output.last_hidden_state[:, 0, :].cpu().numpy()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Translate paper Indo (pakai fungsi dari translate.py)
# ══════════════════════════════════════════════════════════════════════════════
def prepare_texts(papers):
    """Untuk tiap paper: kalau ID → translate dulu. Return list teks final
       (title + [SEP] nanti di-handle) + simpan hasil translasi untuk inspeksi."""
    import time
    prepared = []
    for i, p in enumerate(papers, 1):
        if p["needs_translate"]:
            print(f"  [{i}] translate ID→EN: {p['title'][:50]}...")
            res = translate_title_and_abstract(p["title"], p["abstract"])
            title_en, abs_en = res["title"], res["abstract"]
            p["title_en"], p["abstract_en"] = title_en, abs_en  # simpan utk cek manual
            time.sleep(2)
        else:
            title_en, abs_en = p["title"], p["abstract"]
        prepared.append((title_en, abs_en))
    return prepared


# ══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIK
# ══════════════════════════════════════════════════════════════════════════════
def report(papers, emb):
    normed = emb / norm(emb, axis=1, keepdims=True)
    sim = normed @ normed.T
    n = len(papers)

    def lbl(p): return f"{p['bucket']}/{p['lang']}"

    print("\n" + "=" * 70)
    print("NEAREST NEIGHBORS — fokus: apakah ID-translated dekat EN se-topik?")
    print("=" * 70)
    same_bucket_top1 = 0
    lang_top1 = 0  # tetangga #1 sama BAHASA (gejala artefak bahasa)
    for i in range(n):
        order = [j for j in np.argsort(-sim[i]) if j != i][:TOP_K]
        print(f"  {lbl(papers[i])}  | {papers[i].get('title_en', papers[i]['title'])[:48]}")
        for rank, j in enumerate(order, 1):
            mark = ""
            if papers[j]['bucket'] == papers[i]['bucket']: mark += " ✓topik"
            if papers[j]['lang']   == papers[i]['lang']:   mark += " ·bahasa"
            print(f"        {rank}. {sim[i][j]:.3f}  {lbl(papers[j])}{mark}")
        if papers[order[0]]['bucket'] == papers[i]['bucket']: same_bucket_top1 += 1
        if papers[order[0]]['lang']   == papers[i]['lang']:   lang_top1 += 1
        print()

    print("=" * 70)
    print("VERDICT")
    print("=" * 70)
    print(f"  Tetangga #1 se-TOPIK  : {same_bucket_top1}/{n}  (tinggi = bagus)")
    print(f"  Tetangga #1 se-BAHASA : {lang_top1}/{n}  (tinggi = WASPADA artefak bahasa)")
    print()
    print("""  Baca begini:
   - se-TOPIK tinggi & se-BAHASA rendah  → translasi OKE, bahasa tak memisah.
   - se-BAHASA tinggi (apalagi > se-topik) → ADA artefak bahasa, paper Indo
     berkumpul karena gaya translasi, bukan topik. Selidiki lebih lanjut.
   - Khusus cek paper bertanda /ID di bucket biz_survey: tetangga terdekatnya
     harus ada yang /EN biz_survey. Kalau semua tetangganya /ID → mencurigakan.""")
    print()
    print("CATATAN: sampel kecil (biz_survey punya cukup pasangan EN+ID; material")
    print("hanya 1 EN jadi kurang konklusif). Untuk klaim kuat, perbanyak pasangan.")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("STEP 1: Translate paper Indo via Gemini (translate.py)\n")
    prepared = prepare_texts(PAPERS)

    print("\nSTEP 2: Load SPECTER2 + embed\n")
    tok, mdl = load_specter2_adapter()
    texts = [t + tok.sep_token + a for (t, a) in prepared]
    emb = embed_adapter(tok, mdl, texts)
    print("Embedding shape:", emb.shape)

    report(PAPERS, emb)

    # Simpan hasil translasi Indo untuk kamu cek kualitasnya manual
    print("\n" + "=" * 70)
    print("HASIL TRANSLASI (cek manual kualitas istilah teknis):")
    print("=" * 70)
    for p in PAPERS:
        if p.get("needs_translate") and "title_en" in p:
            print(f"\n  [ID→EN] {p['title_en']}")