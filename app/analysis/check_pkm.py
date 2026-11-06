"""
app/analysis/cek_pkm.py   (HANYA MEMBACA + menulis laporan; korpus TIDAK diubah)

Tujuan: menandai paper yang kemungkinan besar artikel PENGABDIAN KEPADA MASYARAKAT (PkM),
lalu menghitung porsinya per topik. PUI menilai keunggulan RISET, jadi topik yang didominasi
artikel PkM perlu diketahui sebelum skor K1 dihitung.

Prinsip: TANDAI, JANGAN BUANG. Skrip ini hanya membuat laporan + kolom kosong untuk keputusan manual.

Sinyal yang dicek (dicatat semua, supaya bisa ditinjau):
  J  = nama jurnal mengandung kata khas jurnal pengabdian (pengabdian, abdimas, community service, ...)
  T  = judul mengandung kata khas kegiatan PkM (pelatihan, pendampingan, training for, assistance in, ...)
  t  = judul mengandung kata yang LEMAH (sosialisasi, empowering, village/desa, workshop, ...): sendirian tidak cukup
  A  = abstrak mengandung frasa khas laporan PkM (community service, pengabdian kepada masyarakat,
       this activity / the program was carried out, mitra/partner UMKM, ...)
Status:
  kuat    : J, atau (T kuat dan A)
  mungkin : hanya T kuat, hanya A yang kuat ("community service"/"pengabdian"), atau (t lemah dan A)
  tidak   : selain itu
Status 'mungkin' WAJIB dicek manual sebelum dipakai untuk keputusan apa pun.

Input :
  data/publikasi/final/corpus_siap_topik.csv   (judul, abstrak, jurnal)
  data/topik/dokumen_topik.csv                 (topik tiap paper; hasil topic_modeling.py MODE "final")
  data/topik/topik_info.csv                    (kata kunci topik; opsional)
  data/review/jurnal_pkm_manual.csv            (OPSIONAL: kolom 'jurnal' -> jurnal yang kamu pastikan jurnal PkM;
                                                cocok tanpa peduli huruf besar/tanda baca)
Output:
  data/review/cek_pkm.csv            1 baris = 1 paper yang bertanda (kuat/mungkin) + kolom keputusan_manual kosong
  data/review/cek_pkm_per_topik.csv  porsi PkM per topik
  data/review/cek_pkm_jurnal.csv     jurnal yang paling sering bertanda (bahan daftar jurnal PkM manual)

Jalankan dari folder app\:  python analysis/cek_pkm.py
"""

import re
from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
DOKTOPIK_CSV = BASE_DIR / "data" / "topik" / "dokumen_topik.csv"
TOPIKINFO_CSV = BASE_DIR / "data" / "topik" / "topik_info.csv"
KONFIG_JSON = BASE_DIR / "data" / "topik" / "konfigurasi_final.json"
MANUAL_JURNAL_CSV = BASE_DIR / "data" / "review" / "jurnal_pkm_manual.csv"
OUT_DIR = BASE_DIR / "data" / "review"

# ── Pola sinyal (huruf kecil; boleh ditambah setelah melihat hasil) ──
POLA_JURNAL = re.compile(
    r"pengabdian|abdimas|\babdi\b|community (service|engagement|empowerment|development)|"
    r"pemberdayaan|\bpkm\b|\bppm\b|service learning|dedication|devotion|"
    r"jurnal (aplikasi|penerapan) ipteks|ipteks bagi masyarakat|\bibm\b"
)
# Judul dibagi dua (revisi 6 Okt 2026, setelah cek manual hasil run pertama):
#   KUAT  = kata yang hampir selalu berarti kegiatan PkM
#   LEMAH = kata yang juga sering muncul di judul riset biasa ("financial socialization", "empowering leadership",
#           "tourism village", "automotive workshop") -> sendirian TIDAK menandai apa-apa, hanya menguatkan sinyal abstrak
POLA_JUDUL = re.compile(
    r"pelatihan|pendampingan|penyuluhan|pemberdayaan|pengabdian|"
    r"community service|community empowerment|empowerment of|"
    r"empower\w*\s+(\w+\s+){0,3}(community|communities|msmes?|umkm|smes?|women|villagers?|youth)|"
    r"\btraining (for|of|on|in)\b|\bassistance (in|for|to|with)\b|\bmentoring\b|\bcoaching\b"
)
POLA_JUDUL_LEMAH = re.compile(
    r"sosialisasi|socializ|socialis|\bempowering\b|\bworkshop\b|\bcounsel+ing\b|"
    r"\b(desa|dusun|kampung|kelurahan|village|hamlet)\b|"
    r"\bfor (the )?(community|residents|villagers|teachers of|students of|msme|umkm|smes?)\b"
)
# jurnal yang namanya memuat 'penelitian DAN pengabdian' memuat dua jenis artikel -> bukan sinyal J
POLA_JURNAL_CAMPUR = re.compile(r"penelitian dan pengabdian|research and (community )?service")
POLA_ABSTRAK_KUAT = re.compile(
    r"community service|pengabdian (kepada|pada) masyarakat|kegiatan pengabdian|"
    r"community engagement (program|activity)|\bpkm\b|\babdimas\b"
)
POLA_ABSTRAK = re.compile(
    r"this (community service|activity|program(me)?) (aims|aimed|was|is)|"
    r"the (activity|program(me)?) was (carried out|conducted|held|implemented)|"
    r"(socialization|socialisation|training|workshop|mentoring) (was|were) (carried out|conducted|held|given)|"
    r"\b(partner|mitra) (umkm|msmes?|smes?|school|village|community)|"
    r"kegiatan ini|pelatihan ini|sosialisasi ini|mitra (pkm|kegiatan)"
)
# Catatan: kata 'village/desa' sengaja TIDAK dipakai di pola abstrak, karena riset yang lokasinya
# di desa (mis. survei air bersih) akan ikut tertandai 'kuat'. Di judul, kata itu hanya memberi status 'mungkin'.


def teks(r, *kolom) -> str:
    return " ".join(str(r.get(k, "") or "") for k in kolom).lower()


def norm_jurnal(j: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(j).lower()).strip()


def nilai_sinyal(r, jurnal_manual: set):
    sin = []
    jur = str(r.get("jurnal", "") or "").strip()
    jl = jur.lower()
    ada_j = norm_jurnal(jur) in jurnal_manual or (POLA_JURNAL.search(jl) is not None and not POLA_JURNAL_CAMPUR.search(jl))
    if ada_j:
        sin.append("J")
    judul = teks(r, "judul", "title_en")
    m_t = POLA_JUDUL.search(judul)
    m_tl = None if m_t else POLA_JUDUL_LEMAH.search(judul)
    if m_t:
        sin.append(f"T:{m_t.group(0)}")
    elif m_tl:
        sin.append(f"t:{m_tl.group(0)}")
    abstrak = teks(r, "abstract_en_bersih", "abstract")
    m_ak = POLA_ABSTRAK_KUAT.search(abstrak)
    m_a = m_ak or POLA_ABSTRAK.search(abstrak)
    if m_a:
        sin.append(("A!:" if m_ak else "A:") + m_a.group(0))
    ada_a = m_a is not None
    # kuat    : J, atau judul KUAT + abstrak
    # mungkin : judul KUAT saja, abstrak kuat saja, atau judul LEMAH + abstrak
    if ada_j or (m_t and ada_a):
        status = "kuat"
    elif m_t or m_ak or (m_tl and ada_a):
        status = "mungkin"
    else:
        status = "tidak"
    cuplikan = ""
    if m_a:
        st = max(0, m_a.start() - 80)
        cuplikan = abstrak[st:m_a.end() + 80].replace("\n", " ")
    return status, " | ".join(sin), cuplikan


def kategori_indeks(q: str, s: str) -> str:
    """Sama persis dengan profil_klaster.py (bahan K1)."""
    q, s = str(q).upper(), str(s).upper()
    if re.search(r"Q[12]\b", q):
        return "q1q2"
    if re.search(r"Q[34]\b", q):
        return "q3q4"
    if re.search(r"S[1-6]\b", s):
        return "sinta"
    return "tidak_terindeks"


def main():
    df = pd.read_csv(CORPUS_CSV, dtype=str, keep_default_na=False)
    jurnal_manual = set()
    if MANUAL_JURNAL_CSV.exists():
        # sep=None: koma atau titik koma (Excel berbahasa Indonesia menyimpan CSV dengan ';')
        jm = pd.read_csv(MANUAL_JURNAL_CSV, dtype=str, keep_default_na=False, sep=None, engine="python",
                         encoding="utf-8-sig")
        jm.columns = [c.strip().lower() for c in jm.columns]
        if "jurnal" not in jm.columns:
            raise SystemExit(f"{MANUAL_JURNAL_CSV} tidak punya kolom 'jurnal' (kolom yang terbaca: {list(jm.columns)})")
        jurnal_manual = {norm_jurnal(j) for j in jm["jurnal"] if j.strip()}
        print(f"[i] Daftar jurnal PkM manual dipakai: {len(jurnal_manual)} jurnal")
    else:
        print(f"[!] {MANUAL_JURNAL_CSV} TIDAK DITEMUKAN -> jurnal PkM tambahan tidak dipakai")

    df["_indeks"] = [kategori_indeks(q, t) for q, t in zip(df.get("scopus_tier_akhir", pd.Series("", index=df.index)),
                                                            df.get("sinta_tier_historis", pd.Series("", index=df.index)))]
    hasil = df.apply(lambda r: nilai_sinyal(r, jurnal_manual), axis=1, result_type="expand")
    df["pkm_status"], df["pkm_sinyal"], df["pkm_cuplikan"] = hasil[0], hasil[1], hasil[2]

    # ── gabung dengan topik (kalau topic_modeling MODE final sudah dijalankan) ──
    ada_topik = DOKTOPIK_CSV.exists()
    if ada_topik:
        dt = pd.read_csv(DOKTOPIK_CSV, dtype=str, keep_default_na=False)[["paper_id", "topik", "topik_via"]]
        df = df.merge(dt, on="paper_id", how="left")
        if KONFIG_JSON.exists():
            import json
            with open(KONFIG_JSON, encoding="utf-8") as f:
                print(f"[i] dokumen_topik.csv dari konfigurasi: {json.load(f).get('FINAL')}")
        print("[!] Pastikan dokumen_topik.csv berasal dari run MODE 'final' TERBARU (nomor topik bisa bergeser).")
    else:
        df["topik"], df["topik_via"] = "", ""
        print("[!] dokumen_topik.csv belum ada -> jalankan topic_modeling.py MODE 'final' dulu untuk porsi per topik."
              " Sekarang hanya ringkasan korpus.")

    # paper yang dikecualikan (tipe, jurnal mahasiswa, atribusi) tidak dihitung
    dikecualikan = df["topik_via"].str.startswith("dikecualikan")
    if not ada_topik:
        for k in ("tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan"):
            if k in df.columns:
                dikecualikan |= df[k].str.lower().eq("true")
    analisis = df[~dikecualikan].copy()

    # ── ringkasan korpus ──
    print("\n" + "=" * 80 + "\nRINGKASAN KORPUS ANALISIS (tanpa paper yang dikecualikan)\n" + "=" * 80)
    print(f"Paper: {len(analisis)}")
    print(analisis["pkm_status"].value_counts().to_string())
    print("\nIndeks jurnal paper PkM 'kuat' (bahan K1):")
    print(analisis.loc[analisis["pkm_status"] == "kuat", "_indeks"].value_counts().to_string())
    kol_prodi = "prodi" if "prodi" in analisis.columns else None
    if kol_prodi:
        bert = analisis[analisis["pkm_status"] != "tidak"]
        pr = bert[kol_prodi].str.split(r"[;|]").explode().str.strip()
        print("\nProdi dengan paper bertanda terbanyak (kuat + mungkin):")
        print(pr[pr != ""].value_counts().head(10).to_string())

    # ── per topik ──
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if ada_topik:
        bertopik = analisis[analisis["topik"].ne("") & analisis["topik"].ne("-1")]
        g = bertopik.groupby("topik")
        pt = pd.DataFrame({
            "jumlah": g.size(),
            "n_kuat": g["pkm_status"].apply(lambda s: int((s == "kuat").sum())),
            "n_mungkin": g["pkm_status"].apply(lambda s: int((s == "mungkin").sum())),
        }).reset_index()
        # dampak ke bahan K1: paper terindeks (SINTA S1-S6 / Scopus) yang berstatus PkM kuat
        terindeks = bertopik["_indeks"] != "tidak_terindeks"
        pkm_kuat = bertopik["pkm_status"] == "kuat"
        pt = pt.merge(pd.DataFrame({
            "n_terindeks": terindeks.groupby(bertopik["topik"]).sum(),
            "n_terindeks_pkm_kuat": (terindeks & pkm_kuat).groupby(bertopik["topik"]).sum(),
        }).reset_index(), on="topik", how="left")
        pt["pct_kuat"] = (100 * pt["n_kuat"] / pt["jumlah"]).round(1)
        pt["pct_kuat_mungkin"] = (100 * (pt["n_kuat"] + pt["n_mungkin"]) / pt["jumlah"]).round(1)
        if TOPIKINFO_CSV.exists():
            ti = pd.read_csv(TOPIKINFO_CSV, dtype=str, keep_default_na=False)[["topik", "kata_kunci"]]
            pt = pt.merge(ti, on="topik", how="left")
            pt["kata_kunci"] = pt["kata_kunci"].str.split(", ").str[:6].str.join(", ")
        pt = pt.sort_values("pct_kuat_mungkin", ascending=False)
        pt.to_csv(OUT_DIR / "cek_pkm_per_topik.csv", index=False, encoding="utf-8-sig")
        print("\n" + "=" * 80 + "\nPORSI PkM PER TOPIK (urut % kuat+mungkin)\n" + "=" * 80)
        pd.set_option("display.width", 200)
        kol = ["topik", "jumlah", "n_kuat", "n_mungkin", "pct_kuat", "pct_kuat_mungkin", "n_terindeks",
               "n_terindeks_pkm_kuat"] + \
              (["kata_kunci"] if "kata_kunci" in pt.columns else [])
        print(pt[kol].to_string(index=False))
        print(f"\nTopik dengan porsi PkM 'kuat' >= 30%: {int((pt['pct_kuat'] >= 30).sum())} dari {len(pt)}")

    # ── jurnal yang paling sering bertanda ──
    jt = analisis[analisis["pkm_status"] != "tidak"].groupby("jurnal").agg(
        n=("paper_id", "size"),
        n_kuat=("pkm_status", lambda s: int((s == "kuat").sum())),
        sinyal_J=("pkm_sinyal", lambda s: int(s.str.contains(r"(?:^|\| )J(?:$| )", regex=True).sum())),
    ).sort_values("n", ascending=False).reset_index()
    jt.to_csv(OUT_DIR / "cek_pkm_jurnal.csv", index=False, encoding="utf-8-sig")
    print("\nJurnal dengan paper bertanda terbanyak (cek: apakah ini jurnal PkM?):")
    print(jt.head(15).to_string(index=False))

    # ── daftar paper untuk ditinjau manual ──
    kol_out = [c for c in ["paper_id", "pkm_status", "pkm_sinyal", "judul", "title_en", "jurnal", "tahun",
                           "prodi", "topik", "topik_via", "pkm_cuplikan"] if c in analisis.columns]
    tinjau = analisis[analisis["pkm_status"] != "tidak"][kol_out].copy()
    tinjau["keputusan_manual"] = ""     # isi: pkm / riset / ragu
    tinjau = tinjau.sort_values(["pkm_status", "topik"])
    tinjau.to_csv(OUT_DIR / "cek_pkm.csv", index=False, encoding="utf-8-sig")
    print(f"\nOutput:\n  {OUT_DIR / 'cek_pkm.csv'}  ({len(tinjau)} paper bertanda, kolom keputusan_manual kosong)"
          f"\n  {OUT_DIR / 'cek_pkm_per_topik.csv'}\n  {OUT_DIR / 'cek_pkm_jurnal.csv'}")
    print("\nCatatan: pola kata bisa salah tangkap (mis. riset tentang 'training' karyawan atau 'village' sebagai lokasi"
          " studi). Cek sampel status 'kuat' dan semua 'mungkin' sebelum mengambil keputusan.")


if __name__ == "__main__":
    main()