"""
app/analysis/eda_korpus.py   (HANYA MEMBACA, tidak mengubah apa pun)

EDA korpus sesuai proposal 7.3.4 (distribusi per dosen, tier, bahasa, temporal) + hal yang memengaruhi
bias topik & skor. SATU skrip untuk semua EDA korpus (menggantikan distribusi_publikasi_prodi.py).

Bagian:
  0. PRODI        : jumlah paper per unit/prodi (hitung penuh & pecahan), porsi paper vs porsi dosen
                    (rasio_representasi: > 1.5 over-represented, < 0.5 under-represented), indeks
                    (Scopus Q1-Q2 > Q3-Q4 > SINTA > tidak terindeks), jurnal internal, konferensi; + per tahun
  1. Per DOSEN    : sebaran jumlah paper/dosen, dosen tanpa paper, konsentrasi (Gini, top-10),
                    dosen yang mendominasi prodinya (1 dosen = > 40% paper prodi)
  2. BAHASA       : bahasa asli judul/abstrak (id/en/bilingual) per sumber & per prodi
  3. PANJANG TEKS : jumlah kata abstrak bersih (yang dipakai embedding), abstrak pendek
  4. SITASI       : berapa paper bersitasi 0 / kosong, per sumber (relevan utk keputusan Kriteria 1)
  4b. SITASI SCHOLAR: cakupan & sebaran sitasi Google Scholar (data/sitasi/sitasi_scholar.csv, kalau ada),
                    per sumber, per tahun, dan pembanding dgn sitasi OpenAlex/Scopus
  5. SUMBER       : asal data per prodi (prodi yang sangat bergantung pada 1 sumber -> bias cakupan)
  6. KOLABORASI   : paper lintas prodi (multidisiplin) & pasangan prodi yang paling sering bekerja sama
  7. TIDAK TERINDEKS: jurnal tidak terindeks terbanyak (deteksi SINTA yang gagal ditemukan)

Output CSV di data/review/eda/
"""

import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ABSTRAK_PENDEK = 50          # kata; di bawah ini dianggap pendek (embedding kurang informatif)
DOMINAN = 0.40               # 1 dosen menyumbang > 40% paper prodinya -> topik prodi itu rawan = 1 orang


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
DOSEN = BASE_DIR / "data" / "dosen" / "Dosen.csv"
OUT_DIR = BASE_DIR / "data" / "review" / "eda"
OUT_PRODI = OUT_DIR / "eda_distribusi_prodi.csv"
OUT_TAHUN = OUT_DIR / "eda_distribusi_tahun.csv"
F_SITASI_SCHOLAR = BASE_DIR / "data" / "sitasi" / "sitasi_scholar.csv"   # opsional (retrieve_scholar_citation.py)


def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


def norm_unit(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def pisah(s) -> list:
    return [norm_unit(x) for x in re.split(r"[;|]", str(s)) if x.strip()]


def norm_nama(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def singkat(u: str) -> str:
    return re.sub(r"^Program (Studi )?", "", str(u))


def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return float("nan")
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def judul(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)


KATEGORI = ["scopus_q1q2", "scopus_q3q4", "sinta", "tidak_terindeks"]


def kategori_indeks(r) -> str:
    q = str(r.get("scopus_tier_akhir", "")).upper()
    s = str(r.get("sinta_tier_historis", "")).upper()
    if re.search(r"Q[12]\b", q):
        return "scopus_q1q2"
    if re.search(r"Q[34]\b", q):
        return "scopus_q3q4"
    if re.search(r"S[1-6]\b", s) or re.search(r"SINTA\s*[1-6]", s):
        return "sinta"
    return "tidak_terindeks"


def bagian_prodi(df: pd.DataFrame, dosen: pd.DataFrame):
    """0. Distribusi per unit/prodi (jumlah paper, porsi vs porsi dosen, indeks) + per tahun."""
    df = df.copy()
    df["indeks"] = df.apply(kategori_indeks, axis=1)
    df["layak"] = df["layak_topik_final"].map(is_true)
    df["internal"] = df["jurnal_internal_petra"].map(is_true) if "jurnal_internal_petra" in df.columns else False
    tipe_kol = "tipe_norm" if "tipe_norm" in df.columns else "tipe_publikasi"
    df["konferensi"] = df[tipe_kol].str.lower().str.contains("conference")
    df["daftar_prodi"] = df["prodi"].map(pisah)
    df.loc[df["daftar_prodi"].map(len) == 0, "daftar_prodi"] = [["(prodi kosong)"]] * int((df["daftar_prodi"].map(len) == 0).sum())
    df["bobot"] = 1 / df["daftar_prodi"].map(len)

    # ── ringkasan korpus ──
    print("\n--- Kategori indeks (seluruh korpus)")
    vc = df["indeks"].value_counts().reindex(KATEGORI, fill_value=0)
    for k, v in vc.items():
        print(f"  {k:16s} {v:5d}  ({100 * v / len(df):.1f}%)")
    q = df["scopus_tier_akhir"].str.upper().str.contains(r"Q[1-4]\b", regex=True)
    s = df["sinta_tier_historis"].str.upper().str.contains(r"S[1-6]\b", regex=True)
    print(f"  (terindeks Scopus DAN SINTA sekaligus: {int((q & s).sum())} -> dihitung di Scopus)")
    print(f"  paper multi-prodi: {int((df['daftar_prodi'].map(len) > 1).sum())}")

    # ── per prodi ──
    ex = df.explode("daftar_prodi").rename(columns={"daftar_prodi": "unit"})
    g = ex.groupby("unit")
    tab = pd.DataFrame({
        "n_paper_penuh": g.size(),
        "n_paper_pecahan": g["bobot"].sum().round(1),
        "n_layak_topik": g["layak"].sum(),
        "n_konferensi": g["konferensi"].sum(),
        "n_sinta_internal_petra": ex[ex["indeks"] == "sinta"].groupby("unit")["internal"].sum(),
    })
    for k in KATEGORI:
        tab[k] = ex[ex["indeks"] == k].groupby("unit").size()
    tab = tab.fillna(0)

    # dosen per unit + dosen yang punya >= 1 paper di korpus
    dosen["nn"] = dosen["Nama"].map(norm_nama)
    tab = tab.join(dosen.groupby("Unit").size().rename("n_dosen"), how="outer").fillna(0)
    if "dosen_cocok" in df.columns:
        punya = {norm_nama(n) for x in df["dosen_cocok"] for n in pisah(x)}
        dosen["punya_paper"] = dosen["nn"].isin(punya)
        tab = tab.join(dosen.groupby("Unit")["punya_paper"].sum().rename("n_dosen_berpublikasi"), how="left")
        tidak_ketemu = len(punya - set(dosen["nn"]))
        if tidak_ketemu:
            print(f"  [i] {tidak_ketemu} nama di dosen_cocok tidak persis sama dgn Dosen.csv "
                  "(beda ejaan/alias) -> n_dosen_berpublikasi bisa sedikit kurang")
    tab = tab.fillna(0)
    for c in tab.columns:
        tab[c] = tab[c].astype(float).round(1)
        if (tab[c] % 1 == 0).all():
            tab[c] = tab[c].astype(int)

    total_paper, total_dosen = len(df), max(int(tab["n_dosen"].sum()), 1)
    tab["pct_korpus"] = (100 * tab["n_paper_pecahan"] / total_paper).round(1)
    tab["pct_dosen"] = (100 * tab["n_dosen"] / total_dosen).round(1)
    # rasio representasi: > 1 = porsi paper lebih besar dari porsi dosen (over-represented)
    tab["rasio_representasi"] = np.where(tab["pct_dosen"] > 0, (tab["pct_korpus"] / tab["pct_dosen"]).round(2), np.nan)
    tab["paper_per_dosen"] = np.where(tab["n_dosen"] > 0, (tab["n_paper_pecahan"] / tab["n_dosen"]).round(2), np.nan)
    tab["pct_terindeks"] = np.where(tab["n_paper_penuh"] > 0,
                                    (100 * (1 - tab["tidak_terindeks"] / tab["n_paper_penuh"])).round(1), np.nan)
    tab["pct_layak_topik"] = np.where(tab["n_paper_penuh"] > 0,
                                      (100 * tab["n_layak_topik"] / tab["n_paper_penuh"]).round(1), np.nan)
    tab = tab.sort_values("n_paper_pecahan", ascending=False)
    tab.index.name = "unit"

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    singkat = tab.rename(index=lambda u: re.sub(r"^Program (Studi )?", "", u))
    print("\n--- Per unit/prodi (urut jumlah paper, hitung pecahan)")
    print(singkat[["n_dosen", "n_dosen_berpublikasi", "n_paper_penuh", "n_paper_pecahan", "pct_korpus", "pct_dosen",
                   "rasio_representasi", "paper_per_dosen"]].to_string()
          if "n_dosen_berpublikasi" in tab.columns else
          singkat[["n_dosen", "n_paper_penuh", "n_paper_pecahan", "pct_korpus", "pct_dosen", "rasio_representasi",
                   "paper_per_dosen"]].to_string())
    print("\n--- Per unit/prodi: indeks (hitung penuh)")
    print(singkat[KATEGORI + ["pct_terindeks", "n_sinta_internal_petra", "n_konferensi", "n_layak_topik",
                              "pct_layak_topik"]].to_string())

    # ── sinyal bias ──
    print("\n--- Sinyal bias")
    top5 = tab["n_paper_pecahan"].head(5)
    print(f"  5 unit terbesar menyumbang {100 * top5.sum() / total_paper:.1f}% paper: "
          + ", ".join(re.sub(r"^Program (Studi )?", "", u) for u in top5.index))
    over = tab[(tab["rasio_representasi"] >= 1.5) & (tab["n_dosen"] >= 3)]
    under = tab[(tab["rasio_representasi"] <= 0.5) & (tab["n_dosen"] >= 3)]
    print(f"  over-represented (porsi paper >= 1.5x porsi dosen): "
          + (", ".join(f"{re.sub(r'^Program (Studi )?', '', u)} ({r:.2f})" for u, r in over["rasio_representasi"].items()) or "-"))
    print(f"  under-represented (porsi paper <= 0.5x porsi dosen): "
          + (", ".join(f"{re.sub(r'^Program (Studi )?', '', u)} ({r:.2f})" for u, r in under["rasio_representasi"].items()) or "-"))
    if "n_dosen_berpublikasi" in tab.columns:
        nol = tab[(tab["n_dosen"] >= 3) & (tab["n_dosen_berpublikasi"] / tab["n_dosen"].clip(lower=1) < 0.5)]
        if len(nol):
            print("  unit dgn < 50% dosen punya paper di korpus (cek: memang jarang publish, atau tidak tertangkap?):")
            for u, r in nol.iterrows():
                print(f"    {re.sub(r'^Program (Studi )?', '', u)}: {r['n_dosen_berpublikasi']}/{r['n_dosen']} dosen")

    # ── per tahun ──
    df["tahun_bersih"] = df["tahun"].str.extract(r"(\d{4})")[0] if "tahun" in df.columns else ""
    th = pd.crosstab(df["tahun_bersih"], df["indeks"]).reindex(columns=KATEGORI, fill_value=0)
    th["total"] = th.sum(axis=1)
    print("\n--- Per tahun")
    print(th.to_string())

    OUT_PRODI.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_PRODI, encoding="utf-8-sig")
    th.to_csv(OUT_TAHUN, encoding="utf-8-sig")
    print(f"Output: {OUT_PRODI.name}, {OUT_TAHUN.name}")



def bagian_sitasi_scholar(df: pd.DataFrame, kol_sit):
    """Sitasi Google Scholar (data/sitasi/sitasi_scholar.csv, 1 baris per paper korpus yang cocok).
    Paper yang tidak tercocokkan = TIDAK TERSEDIA (bukan nol): dosennya tak punya profil, atau paper tak ada
    di profilnya."""
    judul("4b. SITASI GOOGLE SCHOLAR")
    if not F_SITASI_SCHOLAR.exists():
        print(f"(belum ada {F_SITASI_SCHOLAR.name} -> jalankan retrieve_scholar_citation.py tahap 'cocok' dulu)")
        return
    gs = pd.read_csv(F_SITASI_SCHOLAR, dtype=str, keep_default_na=False)[["paper_id", "gs_kutipan", "tanggal_ambil"]]
    gs = gs.drop_duplicates("paper_id")
    d = df[["paper_id", "sumber", "tahun"] + ([kol_sit] if kol_sit else [])].merge(gs, on="paper_id", how="left")
    g = pd.to_numeric(d["gs_kutipan"], errors="coerce")
    ada = g.notna()
    tgl = d.loc[ada, "tanggal_ambil"]
    print(f"Tanggal pengambilan: {tgl.min()} s.d. {tgl.max()}" if ada.any() else "")
    print(f"Tercocokkan ke Scholar: {int(ada.sum())} dari {len(d)} paper dianalisis ({100 * ada.mean():.1f}%)")
    if not ada.any():
        return
    print(f"Nol: {int((g == 0).sum())} | > 0: {int((g > 0).sum())} | median (>0): {g[g > 0].median():.0f} "
          f"| maks: {g.max():.0f}")

    # cakupan per sumber: paper hanya-Garuda sebelumnya TIDAK punya data sitasi sama sekali
    sumber = d["sumber"].str.strip().str.lower()
    t = d.assign(_g=g, _ada=ada).groupby(sumber).agg(
        n=("paper_id", "size"), tercocok=("_ada", "sum"), nol=("_g", lambda s: int((s == 0).sum())),
        median=("_g", "median"))
    t["pct_tercocok"] = (100 * t["tercocok"] / t["n"]).round(1)
    print("\nPer sumber:")
    print(t.to_string())
    t.to_csv(OUT_DIR / "eda_sitasi_scholar.csv", encoding="utf-8-sig")

    # per tahun terbit: paper baru wajar sitasinya sedikit -> jangan dibandingkan mentah antar tahun
    th = d["tahun"].str[:4]
    pt = d.assign(_g=g).loc[ada].groupby(th[ada])["_g"].agg(n="size", median="median", rata2="mean").round(1)
    print("\nPer tahun terbit (hanya yang tercocok):")
    print(pt.to_string())

    # pembanding OpenAlex/Scopus pada paper yang punya keduanya (paper hanya-Garuda tidak punya angka OpenAlex)
    if kol_sit:
        oa = pd.to_numeric(d[kol_sit], errors="coerce").mask(sumber == "garuda")
        b = ada & oa.notna()
        if int(b.sum()) > 10:
            print(f"\nPembanding {kol_sit} ({int(b.sum())} paper punya keduanya): "
                  f"nol {int((oa[b] == 0).sum())} vs Scholar nol {int((g[b] == 0).sum())} | "
                  f"Spearman {oa[b].corr(g[b], method='spearman'):.2f} | Scholar > {kol_sit} pada "
                  f"{100 * (g[b] > oa[b]).mean():.0f}% paper | sama {100 * (g[b] == oa[b]).mean():.0f}%")
        baru = ada & (sumber == "garuda")
        print(f"Paper hanya-Garuda yang kini punya angka sitasi (dari Scholar): {int(baru.sum())} dari "
              f"{int((sumber == 'garuda').sum())}")


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    dosen = pd.read_csv(DOSEN, dtype=str, keep_default_na=False)
    dosen["Unit"] = dosen["Unit"].map(norm_unit)      # mis. 'Program Studi Arsitektur ' (spasi) -> sama dgn korpus
    if "tipe_dikecualikan" in df.columns:
        df = df[~df["tipe_dikecualikan"].map(is_true)].copy()
    if "jurnal_mahasiswa" in df.columns:     # keputusan pembimbing: jurnal mahasiswa tidak dipakai
        n_mhs = int(df["jurnal_mahasiswa"].map(is_true).sum())
        df = df[~df["jurnal_mahasiswa"].map(is_true)].copy()
        print(f"[i] {n_mhs} paper jurnal mahasiswa tidak dianalisis")
    if "atribusi_dikecualikan" in df.columns:     # salah atribusi / duplikat (tandai_atribusi.py)
        n_atr = int(df["atribusi_dikecualikan"].map(is_true).sum())
        df = df[~df["atribusi_dikecualikan"].map(is_true)].copy()
        print(f"[i] {n_atr} paper salah atribusi/duplikat tidak dianalisis")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    print(f"Paper dianalisis: {len(df)} (tanpa tipe dikecualikan & jurnal mahasiswa) | dosen di Dosen.csv: {len(dosen)}")
    judul("0. DISTRIBUSI PER UNIT/PRODI, INDEKS, DAN TAHUN")
    bagian_prodi(df, dosen)

    df["daftar_prodi"] = df["prodi"].map(pisah)
    df["daftar_dosen"] = df["dosen_cocok"].map(pisah) if "dosen_cocok" in df.columns else [[]] * len(df)

    # ── 1. PER DOSEN ──
    judul("1. PER DOSEN")
    unit_of = dict(zip(dosen["Nama"].map(norm_nama), dosen["Unit"]))
    cnt = Counter(norm_nama(n) for ds in df["daftar_dosen"] for n in ds)
    per = pd.DataFrame({"nama": dosen["Nama"], "unit": dosen["Unit"]})
    per["n_paper"] = per["nama"].map(lambda n: cnt.get(norm_nama(n), 0))
    tak_dikenal = [n for n in cnt if n not in unit_of]
    if tak_dikenal:
        print(f"[i] {len(tak_dikenal)} nama di dosen_cocok tidak persis sama dgn Dosen.csv (alias/ejaan), "
              f"mis.: {', '.join(tak_dikenal[:5])}")
    n = per["n_paper"]
    print(f"Dosen tanpa paper di korpus: {int((n == 0).sum())} dari {len(per)} ({100 * (n == 0).mean():.1f}%)")
    print(f"Paper per dosen (yang punya paper): median {n[n > 0].median():.0f} | rata2 {n[n > 0].mean():.1f} | "
          f"maks {n.max()} | persentil 90: {np.percentile(n[n > 0], 90):.0f}")
    print(f"Gini (0 = merata, 1 = terpusat di sedikit dosen): {gini(n):.3f}")
    top = per.sort_values("n_paper", ascending=False).head(10)
    tot_kredit = n.sum()
    print(f"10 dosen terproduktif menyumbang {100 * top['n_paper'].sum() / max(tot_kredit, 1):.1f}% kredit kepenulisan:")
    for _, r in top.iterrows():
        print(f"  {r['n_paper']:4d}  {r['nama'][:35]:35s} {singkat(r['unit'])}")
    print("Sebaran jumlah paper per dosen:")
    print(pd.cut(n, [-1, 0, 2, 5, 10, 20, 50, 10_000], labels=["0", "1-2", "3-5", "6-10", "11-20", "21-50", ">50"])
          .value_counts().sort_index().to_string())
    # dominasi dalam prodi
    dom = []
    for u, g in per.groupby("unit"):
        tot = g["n_paper"].sum()
        if tot >= 10:
            r = g.sort_values("n_paper", ascending=False).iloc[0]
            if r["n_paper"] / tot > DOMINAN:
                dom.append((singkat(u), r["nama"], r["n_paper"], tot))
    print(f"\nProdi yang > {int(DOMINAN * 100)}% kredit papernya dari SATU dosen (topiknya rawan = topik 1 orang):")
    for u, nm, a, t in dom:
        print(f"  {u}: {nm} {a}/{t} ({100 * a / t:.0f}%)")
    if not dom:
        print("  -")
    per.sort_values("n_paper", ascending=False).to_csv(OUT_DIR / "eda_per_dosen.csv", index=False, encoding="utf-8-sig")

    # ── 2. BAHASA ──
    judul("2. BAHASA ASLI (sebelum translasi)")
    if "bahasa_abstrak_asli" in df.columns:
        def kat_bahasa(r):
            if not str(r.get("abstract", "")).strip():
                return "tanpa_abstrak"
            if is_true(r.get("bilingual_duplicate_abstrak", "")) or str(r.get("category_bahasa", "")) == "Bilingual":
                return "bilingual"
            b = str(r["bahasa_abstrak_asli"]).strip().lower()
            return b if b in ("id", "en") else (f"lain:{b}" if b else "tidak_diketahui")
        df["bahasa_abs"] = df.apply(kat_bahasa, axis=1)
        print("Bahasa abstrak:")
        print(df["bahasa_abs"].value_counts().to_string())
        if "bahasa_judul_asli" in df.columns:
            print("\nBahasa judul:")
            print(df["bahasa_judul_asli"].replace("", "(kosong)").value_counts().head(8).to_string())
        if "sumber" in df.columns:
            print("\nBahasa abstrak x sumber:")
            print(pd.crosstab(df["sumber"], df["bahasa_abs"]).to_string())
        ex = df.explode("daftar_prodi").reset_index(drop=True)
        tb = pd.crosstab(ex["daftar_prodi"].map(singkat), ex["bahasa_abs"])
        tb["pct_id"] = (100 * tb.get("id", 0) / tb.sum(axis=1)).round(0)
        print("\nProdi dgn porsi abstrak bahasa Indonesia tertinggi (paling bergantung pada translasi):")
        print(tb.sort_values("pct_id", ascending=False).head(10).to_string())
        tb.to_csv(OUT_DIR / "eda_bahasa_per_prodi.csv", encoding="utf-8-sig")
    else:
        print("(kolom bahasa_abstrak_asli tidak ada)")

    # ── 3. PANJANG TEKS ──
    judul("3. PANJANG ABSTRAK BERSIH (input embedding)")
    kol_abs = "abstract_en_bersih" if "abstract_en_bersih" in df.columns else "abstract"
    layak = df["layak_topik_final"].map(is_true)
    kata = df.loc[layak, kol_abs].str.split().str.len()
    print(f"Paper pembentuk topik: {int(layak.sum())}")
    print("Jumlah kata: " + " | ".join(f"p{p}={np.percentile(kata, p):.0f}" for p in (5, 25, 50, 75, 95))
          + f" | maks {kata.max()}")
    print(f"Abstrak < {ABSTRAK_PENDEK} kata: {int((kata < ABSTRAK_PENDEK).sum())}")
    # SPECTER2 memotong di 512 token (~ 350-400 kata Inggris, perkiraan kasar)
    print(f"Abstrak > 350 kata (kemungkinan terpotong di batas 512 token SPECTER2): {int((kata > 350).sum())}")

    # ── 4. SITASI ──
    judul("4. SITASI")
    kol_sit = next((c for c in df.columns if re.search(r"kutip|cited|sitasi|citation", c, re.I)), None)
    if kol_sit:
        sit = pd.to_numeric(df[kol_sit], errors="coerce")
        if "sumber" in df.columns:
            hanya_g = df["sumber"].str.strip().str.lower() == "garuda"
            sit = sit.mask(hanya_g)      # Garuda tidak punya data sitasi -> 0 di sini artinya TIDAK TERSEDIA
            print(f"[i] {int(hanya_g.sum())} paper hanya-Garuda: sitasinya TIDAK TERSEDIA (Garuda tidak menyediakan "
                  "data sitasi), bukan nol -> dihitung sbg kosong")
        print(f"Kolom: {kol_sit}")
        print(f"Kosong: {int(sit.isna().sum())} | nol: {int((sit == 0).sum())} | > 0: {int((sit > 0).sum())} "
              f"| median (>0): {sit[sit > 0].median():.0f} | maks: {sit.max():.0f}")
        if "sumber" in df.columns:
            t = df.assign(_s=sit).groupby("sumber")["_s"].agg(
                n="size", kosong=lambda s: int(s.isna().sum()), nol=lambda s: int((s == 0).sum()),
                median=lambda s: s.median())
            print("\nPer sumber:")
            print(t.to_string())
    else:
        print("(kolom sitasi tidak ditemukan)")

    # ── 4b. SITASI GOOGLE SCHOLAR (dari retrieve_scholar_citation.py tahap 'cocok') ──
    bagian_sitasi_scholar(df, kol_sit)

    # ── 5. SUMBER PER PRODI ──
    judul("5. ASAL DATA PER PRODI")
    if "sumber" in df.columns:
        ex = df.explode("daftar_prodi").reset_index(drop=True)
        ex["di_openalex"] = ex["sumber"].str.contains("openalex")
        ex["di_garuda"] = ex["sumber"].str.contains("garuda")
        ex["di_scopus"] = ex["sumber"].str.contains("scopus")
        ex["hanya_garuda"] = ex["sumber"] == "garuda"
        sp = ex.groupby(ex["daftar_prodi"].map(singkat))[["di_openalex", "di_garuda", "di_scopus", "hanya_garuda"]] \
            .mean().mul(100).round(0)
        sp["n"] = ex.groupby(ex["daftar_prodi"].map(singkat)).size()
        sp = sp.sort_values("hanya_garuda", ascending=False)
        print("% paper per prodi yang ada di tiap sumber (urut % 'hanya Garuda'):")
        print(sp.to_string())
        sp.to_csv(OUT_DIR / "eda_sumber_per_prodi.csv", encoding="utf-8-sig")

    # ── 6. KOLABORASI LINTAS PRODI ──
    judul("6. KOLABORASI LINTAS PRODI")
    nprodi = df["daftar_prodi"].map(len)
    print(f"Paper 1 prodi: {int((nprodi == 1).sum())} | 2 prodi: {int((nprodi == 2).sum())} | "
          f">= 3 prodi: {int((nprodi >= 3).sum())} | prodi kosong: {int((nprodi == 0).sum())}")
    pas = Counter()
    for ps in df["daftar_prodi"]:
        for a, b in combinations(sorted(set(ps)), 2):
            pas[(singkat(a), singkat(b))] += 1
    print("15 pasangan prodi yang paling sering menulis bersama:")
    for (a, b), c in pas.most_common(15):
        print(f"  {c:4d}  {a} + {b}")
    pd.DataFrame([{"prodi_a": a, "prodi_b": b, "n_paper": c} for (a, b), c in pas.most_common()]) \
        .to_csv(OUT_DIR / "eda_kolaborasi_prodi.csv", index=False, encoding="utf-8-sig")

    # ── 7. JURNAL TIDAK TERINDEKS ──
    judul("7. JURNAL TIDAK TERINDEKS TERBANYAK (cek: memang tidak terakreditasi, atau SINTA-nya gagal ditemukan?)")
    df["indeks"] = df.apply(kategori_indeks, axis=1)
    kol_j = next((c for c in ("jurnal", "nama_jurnal", "venue", "sumber_publikasi") if c in df.columns), None)
    tipe_kol = "tipe_norm" if "tipe_norm" in df.columns else "tipe_publikasi"
    if kol_j:
        tt = df[(df["indeks"] == "tidak_terindeks") & ~df[tipe_kol].str.lower().str.contains("conference")]
        kol_issn = [c for c in df.columns if "issn" in c.lower()]
        print(f"Paper tidak terindeks (non-konferensi): {len(tt)}")
        g = tt.groupby(tt[kol_j].map(norm_unit).replace("", "(nama jurnal kosong)"))
        top = g.size().sort_values(ascending=False).head(30).rename("n").to_frame()
        if kol_issn:
            top["ada_issn"] = g.apply(lambda x: bool((x[kol_issn].astype(str).apply(lambda r: "".join(r), axis=1)
                                                       .str.strip() != "").any()))
        if "sinta_ragu" in df.columns:
            top["ditandai_ragu"] = g["sinta_ragu"].apply(lambda x: int(x.map(is_true).sum()))
        print(top.to_string())
        ex = tt.explode("daftar_prodi")
        print("\nPer prodi (3 prodi dgn paper tidak terindeks terbanyak), 5 jurnal teratas:")
        for u in ex["daftar_prodi"].value_counts().head(3).index:
            vc = ex[ex["daftar_prodi"] == u][kol_j].map(norm_unit).value_counts().head(5)
            print(f"  {singkat(u)}: " + "; ".join(f"{j[:45]} ({n})" for j, n in vc.items()))
        top.to_csv(OUT_DIR / "eda_jurnal_tidak_terindeks.csv", encoding="utf-8-sig")
    else:
        print("(kolom nama jurnal tidak ditemukan)")

    print(f"\nCSV: {OUT_DIR}")


class Tee:
    """Cetak ke terminal SEKALIGUS simpan ke data/review/eda/eda_ringkasan.txt (gampang dilampirkan)."""
    def __init__(self, *aliran):
        self.aliran = aliran

    def write(self, x):
        for a in self.aliran:
            a.write(x)

    def flush(self):
        for a in self.aliran:
            a.flush()


if __name__ == "__main__":
    import sys
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "eda_ringkasan.txt", "w", encoding="utf-8") as f:
        asli = sys.stdout
        sys.stdout = Tee(asli, f)
        try:
            main()
        finally:
            sys.stdout = asli
    print(f"Ringkasan teks: {OUT_DIR / 'eda_ringkasan.txt'}")