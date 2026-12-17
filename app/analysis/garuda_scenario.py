"""
app/analysis/skenario_garuda.py

SKENARIO SENSITIVITAS 14: + paper Garuda yang terverifikasi manual (cek_manual = ya).
Pertanyaan: kalau paper Garuda yang tadinya tersaring ikut dihitung, apakah 5 besar berubah?

Cara (TIDAK mengubah file hasil apa pun; semua dihitung di memori):
  1. Ambil paper berlabel 'ya' dari data/review/cek_manual_garuda.csv, lengkapi dari garuda_openalex_verified.csv.
  2. Judul & abstrak -> bahasa Inggris dengan Gemini (model & prompt sistem sama dengan translate.py), lalu
     dibersihkan dengan clean_text.bersihkan (aturan yang sama dengan korpus). Hasil terjemahan di-cache.
  3. Embedding E5 (compare_embedding.teks_model + hitung_embedding, sama dengan korpus), di-cache.
  4. DITEMPEL ke centroid topik final (centroid_topik_e5q.npy) bila cosine >= batas tempel (P10 = 0,897),
     sama dengan cara outlier & PkM ditempel. Di bawah batas -> tanpa topik (-1). Topik TIDAK dibentuk ulang.
  5. Skor dihitung dua kali dengan fungsi score_topics.py yang sama: (a) data asli, (b) data asli + paper tambahan.
     (a) dicek harus sama dengan skor_topik.csv. Lalu dibandingkan: peringkat, 5 besar, Monte Carlo.

Atribut paper tambahan (dicatat per paper di output supaya bisa dicek):
  tipe_norm     : 'conference-paper' bila nama jurnal mengandung Prosiding/Seminar/Conference/Proceeding, selain itu 'article'
  jurnal        : kolom jurnal_benar di file cek bila diisi, selain itu jurnal dari Garuda
  tier SINTA    : dari korpus (jurnal yang sama, tahun yang sama; kalau tidak ada: tahun terdekat), selain itu dari Garuda
  jurnal internal Petra: nama jurnal ada di daftar jurnal internal korpus, atau tautan berdomain petra.ac.id
  PkM           : kolom pkm_manual di file cek (ya/tidak) bila diisi, selain itu aturan kata kunci (KATA_PKM)
  sitasi        : tidak ada (paper tambahan tidak punya data Scholar) -> tidak ikut rata-rata sitasi
  tren          : tidak punya topik OpenAlex -> tidak menambah bobot tren

Output: data/review/skenario_garuda/
  paper_tambahan.csv   1 baris per paper: topik tujuan, kemiripan, ditempel/tidak, PkM, tier, KUM  <- CEK MANUAL
  banding_peringkat.csv peringkat & skor per topik, utama vs + Garuda
  ringkasan.txt
Cache : data/review/skenario_garuda/terjemahan.csv, e5q.npy (+ e5q_hash.csv)

Cara RUN: python app/analysis/skenario_garuda.py
Butuh GEMINI_API_KEY di .env (hanya untuk paper yang belum ada di cache terjemahan).
"""

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
for sub in ("topic_modeling", "criteria", "preprocessing/translation", "preprocessing/cleaning_data"):
    sys.path.insert(0, str(APP / sub))
import topic_modeling as tm_mod  # noqa: E402
import score_topics as st  # noqa: E402
import compare_embedding as ce  # noqa: E402

MODEL = "e5q"
BATAS_CADANGAN = 0.897
KATA_PKM = re.compile(r"pengabdian|abdimas|abdika|service learning|community service|kepada masyarakat|"
                      r"^\s*(pendampingan|penyuluhan|pelatihan|sosialisasi|edukasi|pemberdayaan|pembangunan)\b",
                      re.I)
KATA_PROSIDING = re.compile(r"prosiding|proceeding|seminar|conference|konferensi", re.I)

BASE = tm_mod.BASE_DIR
F_CEK = BASE / "data" / "review" / "cek_manual_garuda.csv"
F_VERIF = BASE / "data" / "publikasi" / "garuda" / "garuda_openalex_verified.csv"
F_KORPUS = BASE / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
OUT = BASE / "data" / "review" / "skenario_garuda"
F_TERJ = OUT / "terjemahan.csv"
F_EMB, F_EMB_HASH = OUT / f"{MODEL}.npy", OUT / f"{MODEL}_hash.csv"

PROMPT_ABSTRAK = ("The following is an academic abstract. If it is ALREADY entirely in English, return it exactly "
                  "unchanged. If it contains an English version together with another language, return ONLY the "
                  "English version, verbatim. Otherwise translate it into English. Return only the abstract text."
                  "\n\nABSTRACT:\n{teks}\n\nENGLISH ABSTRACT:")


def baca(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def kunci(judul, tahun):
    return re.sub(r"[^a-z0-9]", "", str(judul).lower())[:120] + "|" + str(tahun).strip()[:4]


def norm_jurnal(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


# 1. PAPER TAMBAHAN
def muat_paper() -> pd.DataFrame:
    cek = baca(F_CEK)
    cek = cek[cek["cek_manual"].str.strip().str.lower() == "ya"].copy()
    g = baca(F_VERIF)
    g["_k"] = g["penulis_id"] + "|" + [kunci(j, t) for j, t in zip(g["judul"], g["tahun"])]
    cek["_k"] = cek["penulis_id"] + "|" + [kunci(j, t) for j, t in zip(cek["judul"], cek["tahun"])]
    ambil = ["_k", "abstract", "sinta_tier_historis", "issn_all", "penerbit"]
    p = cek.merge(g[ambil].drop_duplicates("_k"), on="_k", how="left")
    hilang = p["abstract"].isna().sum()
    if hilang:
        print(f"[!] {hilang} paper 'ya' tidak ditemukan di {F_VERIF.name} (judul/tahun berubah?) -> dilewati")
        p = p[p["abstract"].notna()]
    # paper yang sama bisa muncul dari 2 profil -> satu saja
    p["_kj"] = [kunci(j, t) for j, t in zip(p["judul"], p["tahun"])]
    p = p.drop_duplicates("_kj").reset_index(drop=True)
    p["paper_id"] = ["GRDX_" + md5(k)[:12] for k in p["_kj"]]
    print(f"Paper tambahan (cek_manual = ya): {len(p)}")
    return p


# 2. TERJEMAHAN + PEMBERSIHAN
def terjemahkan(p: pd.DataFrame) -> pd.DataFrame:
    cache = baca(F_TERJ).set_index("_h") if F_TERJ.exists() else pd.DataFrame(columns=["title_en", "abstract_en"])
    p["_h"] = [md5(f"{j}\n{a}") for j, a in zip(p["judul"], p["abstract"])]
    perlu = [i for i in p.index if p.at[i, "_h"] not in cache.index]
    if perlu:
        import translate as tr   # baru diimpor kalau perlu (butuh google-genai + GEMINI_API_KEY)
        pool = tr.KeyPool()
        print(f"Terjemahan Gemini: {len(perlu)} paper baru (cache {len(cache)})")
        baris = []
        for n, i in enumerate(perlu, 1):
            judul_en = tr.translate_title_auto(pool, p.at[i, "judul"]) or ""
            time.sleep(1)
            abs_en = tr.panggil_gemini(pool, PROMPT_ABSTRAK.format(teks=tr.bersihkan_abstrak(p.at[i, "abstract"])),
                                       tr.TRANSLATE_SYSTEM_PROMPT, 0.1) or ""
            time.sleep(1)
            if not judul_en or not abs_en:
                print(f"  [!] gagal: {p.at[i, 'judul'][:60]}")
            baris.append({"_h": p.at[i, "_h"], "title_en": judul_en, "abstract_en": abs_en})
            if n % 10 == 0:
                print(f"  {n}/{len(perlu)}")
        cache = pd.concat([cache, pd.DataFrame(baris).set_index("_h")])
        cache = cache[~cache.index.duplicated(keep="last")]
        cache.reset_index().rename(columns={"index": "_h"}).to_csv(F_TERJ, index=False, encoding="utf-8-sig")
    p["title_en"] = p["_h"].map(cache["title_en"]).fillna("")
    p["abstract_en"] = p["_h"].map(cache["abstract_en"]).fillna("")

    import clean_text as cl
    bersih, rusak = [], []
    for j, a in zip(p["title_en"], p["abstract_en"]):
        alasan = cl.cek_rusak(a, j) if a else "kosong"
        rusak.append(alasan or "")
        bersih.append("" if alasan else cl.bersihkan(a)[0])
    p["abstract_en_bersih"], p["abstrak_rusak"] = bersih, rusak
    p["_abs_layak"] = p["abstract_en_bersih"].str.split().str.len().fillna(0) > 0
    if (~p["_abs_layak"]).any():
        print(f"[i] {int((~p['_abs_layak']).sum())} abstrak tidak layak -> embedding judul saja")
    return p


# 3. ATRIBUT (tipe, tier, jurnal internal, PkM)
def atribut(p: pd.DataFrame, korpus: pd.DataFrame) -> pd.DataFrame:
    if "jurnal_benar" in p.columns:
        p["jurnal_dipakai"] = p["jurnal_benar"].where(p["jurnal_benar"].str.strip() != "", p["jurnal"])
    else:
        p["jurnal_dipakai"] = p["jurnal"]
    p["tipe_norm"] = np.where(p["jurnal_dipakai"].str.contains(KATA_PROSIDING), "conference-paper", "article")

    k = korpus.copy()
    k["_nj"] = k["jurnal"].map(norm_jurnal)
    k["_th"] = pd.to_numeric(k["tahun"], errors="coerce")
    tier_k = k[k["sinta_tier_historis"].str.match(r"^S[1-6]$")]
    internal = set(k.loc[k.get("jurnal_internal_petra", pd.Series("", index=k.index)).str.lower() == "true", "_nj"])

    tier, asal = [], []
    for nj, th, tg in zip(p["jurnal_dipakai"].map(norm_jurnal), pd.to_numeric(p["tahun"], errors="coerce"),
                          p["sinta_tier_historis"].fillna("")):
        cocok = tier_k[tier_k["_nj"] == nj]
        if len(cocok):
            sama = cocok[cocok["_th"] == th]
            pakai = sama if len(sama) else cocok.loc[(cocok["_th"] - th).abs() == (cocok["_th"] - th).abs().min()]
            tier.append(pakai["sinta_tier_historis"].mode().iloc[0])
            asal.append("korpus" + ("" if len(sama) else " (tahun terdekat)"))
        else:
            tier.append(tg.strip() if re.fullmatch(r"S[1-6]", tg.strip()) else "")
            asal.append("garuda" if tier[-1] else "tidak ada")
    p["sinta_tier_historis"], p["asal_tier"] = tier, asal
    p["scopus_tier_akhir"] = ""
    p["jurnal_internal_petra"] = (p["jurnal_dipakai"].map(norm_jurnal).isin(internal)
                                  | p["link_external"].str.contains(r"petra\.ac\.id", case=False)
                                  | p["bukti"].str.contains(r"petra\.ac\.id", case=False)).map({True: "True", False: "False"})

    otomatis = (p["jurnal_dipakai"].str.contains(KATA_PKM) | p["judul"].str.contains(KATA_PKM))
    if "pkm_manual" in p.columns:
        m = p["pkm_manual"].str.strip().str.lower()
        p["pkm"] = np.where(m.isin(["ya", "true"]), True, np.where(m.isin(["tidak", "false"]), False, otomatis))
        p["asal_pkm"] = np.where(m.isin(["ya", "true", "tidak", "false"]), "manual", "kata kunci")
    else:
        p["pkm"], p["asal_pkm"] = otomatis, "kata kunci"
    p["pkm"] = p["pkm"].map({True: "True", False: "False"})
    p["kum"] = [st.kum_paper(r) for _, r in p.assign(sumber="garuda").iterrows()]
    return p


# 4. EMBEDDING + TEMPEL
def tempel(p: pd.DataFrame, d: Path):
    m = {x["kode"]: x for x in ce.MODEL}[MODEL]
    dx = p[["title_en", "judul", "abstract_en_bersih", "_abs_layak"]].copy()
    dx["title_en"] = dx["title_en"].where(dx["title_en"].str.strip() != "", dx["judul"])
    dx.loc[~dx["_abs_layak"], "abstract_en_bersih"] = ""
    teks = ce.teks_model(dx, m)
    h = [md5(t) for t in teks]
    cache = {}
    if F_EMB.exists() and F_EMB_HASH.exists():
        V = np.load(F_EMB)
        cache = {k: V[i] for i, k in enumerate(pd.read_csv(F_EMB_HASH, dtype=str)["hash"]) if i < len(V)}
    perlu = [i for i, k in enumerate(h) if k not in cache]
    if perlu:
        print(f"Embedding {MODEL}: {len(perlu)} paper baru (cache {len(cache)})")
        baru = ce.hitung_embedding([teks[i] for i in perlu], m)
        for j, i in enumerate(perlu):
            cache[h[i]] = baru[j]
    V = np.vstack([cache[k] for k in h]).astype(np.float32)
    np.save(F_EMB, V)
    pd.DataFrame({"hash": h}).to_csv(F_EMB_HASH, index=False)

    C = np.load(d / f"centroid_topik_{MODEL}.npy").astype(np.float64)
    ids = pd.read_csv(d / f"centroid_topik_{MODEL}_ids.csv")["topik"].astype(int).tolist()
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    batas = BATAS_CADANGAN
    fk = d / "konfigurasi_final.json"
    if fk.exists():
        batas = float(json.loads(fk.read_text(encoding="utf-8")).get("batas_tempel_dipakai", batas))
    t, s = tm_mod.tempel(V.astype(np.float64), ids, C)
    ok = s >= batas
    p["topik_terdekat"], p["sim_ke_topik"] = t, np.round(s, 4)
    p["ditempel"] = ok
    p["topik"] = np.where(ok, t.astype(str), "-1")
    print(f"Ditempel (cosine >= {batas:.3f}): {int(ok.sum())}/{len(p)} | di bawah batas: {int((~ok).sum())}")
    return p, batas


# 5. SKOR
def skor_lengkap(d: Path, dok: pd.DataFrame, w: dict, topik: list, sit: pd.DataFrame, campur: pd.Series):
    riset = st.paper_riset(dok)
    raw = st.kriteria_internal(riset, topik, st.MIN_PAPER_SDM, sit)
    raw = raw.join(st.kriteria_tren(riset, topik)).join(st.kriteria_embedding(d, MODEL, topik))
    for k in st.KRIT:
        raw[k] = raw[k].fillna(raw[k].median())
    P = pd.DataFrame({k: st.persentil(raw[k]) for k in st.KRIT}, index=topik)
    sk = st.skor(raw, w)
    mc = st.monte_carlo(P, w, campur)
    return raw, sk, mc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = tm_mod.dir_hasil(MODEL)
    w = st.bobot_global()
    nm = st.nama_topik(d)
    dok = st.baca_csv(d / "dokumen_topik.csv")
    topik = pd.read_csv(d / f"centroid_topik_{MODEL}_ids.csv")["topik"].astype(int).tolist()
    campur = nm["campuran"].reindex(topik).fillna("tidak")
    sit = st.baca_csv(st.SITASI_CSV)[["paper_id", "gs_kutipan"]]
    sit["gs_kutipan"] = pd.to_numeric(sit["gs_kutipan"], errors="coerce")
    sit = sit.dropna().drop_duplicates("paper_id")

    p = muat_paper()
    p = terjemahkan(p)
    p = atribut(p, baca(F_KORPUS))
    p, batas = tempel(p, d)

    # baris baru dengan kolom dokumen_topik
    baru = pd.DataFrame({c: "" for c in dok.columns}, index=p.index)
    isi = {"paper_id": p["paper_id"], "judul": p["judul"], "title_en": p["title_en"], "tahun": p["tahun"],
           "sumber": "garuda", "jurnal": p["jurnal_dipakai"], "prodi": p["prodi"], "dosen_cocok": p["dosen_cocok"],
           "tipe_norm": p["tipe_norm"], "tipe_dikecualikan": "False", "jurnal_mahasiswa": "False",
           "atribusi_dikecualikan": "False", "pkm": p["pkm"], "layak_topik_final": p["_abs_layak"].astype(str),
           "topik": p["topik"], "topik_via": np.where(p["ditempel"], "skenario_garuda->terdekat",
                                                    "skenario_garuda (di bawah batas)"),
           "sim_ke_topik": p["sim_ke_topik"].astype(str), "sinta_tier_historis": p["sinta_tier_historis"],
           "scopus_tier_akhir": "", "jurnal_internal_petra": p["jurnal_internal_petra"]}
    for c, v in isi.items():
        if c in baru.columns:
            baru[c] = v
    dok2 = pd.concat([dok, baru], ignore_index=True)

    raw1, sk1, mc1 = skor_lengkap(d, dok, w, topik, sit, campur)
    raw2, sk2, mc2 = skor_lengkap(d, dok2, w, topik, sit, campur)

    # pemeriksaan: skor (a) harus sama dengan skor_topik.csv
    ref = st.baca_csv(d / "skor_topik.csv").set_index("topik")
    ref.index = ref.index.astype(int)
    selisih = (sk1.round(4) - pd.to_numeric(ref["skor_ahp"]).reindex(topik)).abs().max()
    print(f"[cek] skor tanpa tambahan vs skor_topik.csv: selisih maksimum {selisih:.4f}"
          + ("  (sama)" if selisih <= 0.0001 else "  <- BERBEDA, kirim output ini sebelum hasilnya dipakai"))

    l5_1, l5_2 = st.lima_besar(sk1, campur), st.lima_besar(sk2, campur)
    pr1, pr2 = sk1.rank(ascending=False, method="min").astype(int), sk2.rank(ascending=False, method="min").astype(int)
    rho = sk1.corr(sk2, method="spearman")

    p["nama_topik"] = p["topik"].astype(int).map(nm["nama"]).fillna("(tanpa topik)")
    riset_baru = (p["pkm"] == "False") & p["tahun"].isin([str(t) for t in st.TAHUN]) & p["ditempel"]
    p["dihitung_di_skor"] = riset_baru
    kol = ["dihitung_di_skor", "ditempel", "topik", "nama_topik", "sim_ke_topik", "judul", "title_en", "tahun",
           "dosen_cocok", "prodi", "jurnal_dipakai", "tipe_norm", "sinta_tier_historis", "asal_tier", "kum",
           "jurnal_internal_petra", "pkm", "asal_pkm", "abstrak_rusak", "prioritas", "link_external"]
    p.sort_values(["dihitung_di_skor", "topik"], ascending=[False, True])[[c for c in kol if c in p.columns]] \
        .to_csv(OUT / "paper_tambahan.csv", index=False, encoding="utf-8-sig")

    b = pd.DataFrame(index=topik)
    b.index.name = "topik"
    b["nama"] = nm["nama"].reindex(topik)
    b["skor_utama"], b["skor_plus_garuda"] = sk1.round(4), sk2.round(4)
    b["peringkat_utama"], b["peringkat_plus_garuda"] = pr1, pr2
    b["paper_riset_utama"], b["paper_riset_plus"] = raw1["n_paper_riset_2021_2025"], raw2["n_paper_riset_2021_2025"]
    b["sdm_utama"], b["sdm_plus"] = raw1["sdm"], raw2["sdm"]
    b["mc_pakar_utama"], b["mc_pakar_plus"] = mc1["sekitar_pakar"].round(3), mc2["sekitar_pakar"].round(3)
    b["mc_bebas_utama"], b["mc_bebas_plus"] = mc1["bobot_bebas"].round(3), mc2["bobot_bebas"].round(3)
    b = b.sort_values("peringkat_plus_garuda")
    b.to_csv(OUT / "banding_peringkat.csv", encoding="utf-8-sig")

    lap = [f"SKENARIO 14: + paper Garuda terverifikasi manual | batas tempel {batas:.3f}",
           f"Paper 'ya': {len(p)} | ditempel: {int(p['ditempel'].sum())} | dihitung di skor (riset, bukan PkM, "
           f"2021-2025, ditempel): {int(riset_baru.sum())}",
           f"  per topik: " + ", ".join(f"T{t} {n}" for t, n in p.loc[riset_baru, "topik"].astype(int)
                                        .value_counts().sort_index().items()),
           f"Spearman skor utama vs + Garuda: {rho:.3f}",
           f"5 besar utama : " + ", ".join(f"T{t}" for t in l5_1),
           f"5 besar + Garuda: " + ", ".join(f"T{t}" for t in l5_2)
           + ("   (SAMA)" if l5_1 == l5_2 else ("   (anggota sama, urutan berubah)" if set(l5_1) == set(l5_2)
                                              else "   (BERUBAH)")),
           "", f"{'topik':<44} {'skor':>13} {'peringkat':>11} {'paper':>9} {'SDM':>7} {'MC pakar':>13}"]
    for t, r in b.head(12).iterrows():
        lap.append(f"T{t:<3}{str(r['nama'])[:40]:<41} {r['skor_utama']:.3f}->{r['skor_plus_garuda']:.3f} "
                   f"{r['peringkat_utama']:>4}->{r['peringkat_plus_garuda']:<4} "
                   f"{int(r['paper_riset_utama']):>4}->{int(r['paper_riset_plus']):<4}"
                   f"{int(r['sdm_utama']):>3}->{int(r['sdm_plus']):<3} "
                   f"{r['mc_pakar_utama']:>5.0%}->{r['mc_pakar_plus']:<5.0%}")
    teks = "\n".join(lap)
    print("\n" + teks)
    (OUT / "ringkasan.txt").write_text(teks, encoding="utf-8")
    print(f"\nOutput: {OUT.relative_to(BASE)} (paper_tambahan.csv = cek manual topik tujuan)")


if __name__ == "__main__":
    main()