"""
app/topic_modeling/tren_riset.py   v1.1 (10 Nov 2026: paper dikecualikan & PkM tidak dipakai)
(sefolder dengan topic_modeling.py)

KRITERIA "TREN MINAT RISET": seberapa cepat topik riset UKP tumbuh di publikasi ilmiah 2021-2025, RELATIF terhadap
pertumbuhan seluruh publikasi (semua bidang tumbuh setiap tahun, jadi yang diukur adalah pertambahan PORSI).
Skor utama = GLOBAL; versi INDONESIA (penulis berafiliasi Indonesia) = analisis sensitivitas (keputusan 10 Nov 2026).

CARA KERJA (tanpa kata kunci, jadi tidak bergantung pada pilihan kata):
  1. Setiap paper korpus UKP dicari di OpenAlex (lewat OpenAlex ID atau DOI) -> diambil primary_topic-nya
     (klasifikasi topik bawaan OpenAlex, sekitar 4.500 topik, hierarki domain > field > subfield > topic).
  2. Untuk setiap topik OpenAlex yang muncul: jumlah publikasi per tahun 2021-2025 (global & Indonesia), dan jumlah
     SELURUH publikasi per tahun (global & Indonesia) sebagai pembagi.
  3. Pertumbuhan topik OpenAlex = kemiringan regresi ln(porsi) terhadap tahun, porsi = (jumlah + 0,5) / total.
     Angka 0,05 artinya porsi topik itu naik sekitar 5% per tahun dibanding seluruh publikasi.
  4. Tren topik UKP = rata-rata pertumbuhan topik OpenAlex anggotanya, dibobot jumlah paper UKP di tiap topik OpenAlex.
     Cakupan (persen paper UKP yang punya primary_topic) dilaporkan.

URUTAN
  python tren_riset.py uji      -> cek API key + 3 panggilan kecil (sintaks filter); hemat kredit
  python tren_riset.py ambil    -> langkah 1-2 (cache di data/tren_riset/; aman dihentikan & dijalankan ulang)
  python tren_riset.py hitung   -> langkah 3-4, SETELAH topic_modeling.py MODE final (butuh data/topik/dokumen_topik.csv)

API KEY: OpenAlex mewajibkan API key sejak 13 Feb 2026 (mailto tidak dipakai lagi). Ambil gratis di
openalex.org/settings/api, lalu tulis di file .env di folder proyek:  OPENALEX_API_KEY=xxxxx
JANGAN menulis key di kode. Key tidak pernah dicetak oleh skrip ini.

OUTPUT (data/tren_riset/)
  aturan_tren.txt               aturan (ditulis sebelum data diambil)
  paper_topik_openalex.csv      paper_id -> primary_topic OpenAlex (+ subfield, field, domain)
  hitung_topik_openalex.csv     topik OpenAlex x tahun x cakupan (global/ID) -> jumlah publikasi
  total_publikasi.csv           tahun x cakupan -> jumlah seluruh publikasi
  tren_topik_openalex.csv       pertumbuhan per topik OpenAlex
  tren_topik_ukp.csv            pertumbuhan per topik UKP (skor kriteria) + 3 topik OpenAlex terbesar + cakupan
"""

import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ─────────────────────────────────────────────
# PENGATURAN
# ─────────────────────────────────────────────
MODE = "uji"
TAHUN = list(range(2021, 2026))                        # 2021-2025
TIPE = "article|review|book-chapter"                   # jenis karya yang dihitung (pembilang & pembagi sama)
NEGARA_SENSITIVITAS = "ID"
BATCH = 50                                             # nilai per filter OR (pakai "|")
JEDA = 0.15                                            # detik antar-panggilan


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
DOKUMEN_TOPIK = BASE_DIR / "data" / "topik" / "dokumen_topik.csv"
DIR_T = BASE_DIR / "data" / "tren_riset"
F_PAPER = DIR_T / "paper_topik_openalex.csv"
F_HITUNG = DIR_T / "hitung_topik_openalex.csv"
F_TOTAL = DIR_T / "total_publikasi.csv"
API = "https://api.openalex.org/works"

sesi = requests.Session()
sesi.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=2,
                                                     status_forcelist=[429, 500, 502, 503, 504])))


# ─────────────────────────────────────────────
# API
# ─────────────────────────────────────────────
def api_key() -> str:
    k = os.environ.get("OPENALEX_API_KEY", "").strip()
    if not k:
        env = BASE_DIR / ".env"
        if env.exists():
            for baris in env.read_text(encoding="utf-8").splitlines():
                if baris.strip().startswith("OPENALEX_API_KEY"):
                    k = baris.split("=", 1)[1].strip().strip('"').strip("'")
    if not k:
        raise SystemExit("OPENALEX_API_KEY belum ada. Ambil di openalex.org/settings/api lalu tulis di .env:\n"
                         "  OPENALEX_API_KEY=xxxxx")
    return k


KEY = None


def panggil(params: dict) -> dict:
    global KEY
    KEY = KEY or api_key()
    time.sleep(JEDA)
    r = sesi.get(API, params={**params, "api_key": KEY}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def per_tahun(filt: str) -> dict:
    """filter -> {tahun: jumlah}"""
    js = panggil({"filter": f"{filt},publication_year:{TAHUN[0]}-{TAHUN[-1]},type:{TIPE}",
                  "group_by": "publication_year"})
    out = {int(g["key"]): int(g["count"]) for g in js.get("group_by", []) if str(g.get("key", "")).isdigit()}
    return {t: out.get(t, 0) for t in TAHUN}


# ─────────────────────────────────────────────
# ATURAN
# ─────────────────────────────────────────────
def tulis_aturan():
    f = DIR_T / "aturan_tren.txt"
    if f.exists():
        return
    DIR_T.mkdir(parents=True, exist_ok=True)
    f.write_text(
        f"Aturan kriteria Tren Minat Riset, ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM data OpenAlex diambil.\n\n"
        f"1. Sumber: OpenAlex. Topik pembanding = primary_topic OpenAlex dari paper UKP (bukan kata kunci).\n"
        f"2. Periode {TAHUN[0]}-{TAHUN[-1]}; jenis karya {TIPE} (pembilang dan pembagi sama).\n"
        f"3. Porsi = (jumlah publikasi topik + 0,5) / jumlah seluruh publikasi pada tahun yang sama.\n"
        f"   Pertumbuhan = kemiringan regresi kuadrat terkecil ln(porsi) terhadap tahun.\n"
        f"4. Tren topik UKP = rata-rata pertumbuhan topik OpenAlex, dibobot jumlah paper UKP di tiap topik OpenAlex.\n"
        f"   Yang dipakai: paper RISET dengan topik akhir (termasuk outlier & tanpa abstrak yang ditempel).\n"
        f"   Tidak dipakai: paper dikecualikan (tipe bukan penelitian, jurnal mahasiswa, salah atribusi/duplikat)\n"
        f"   dan PkM (laporan pengabdian, bukan arah riset). Paper tanpa primary_topic tidak ikut; cakupannya\n"
        f"   dilaporkan per topik.\n"
        f"5. Skor utama = GLOBAL. Indonesia (authorships.countries:{NEGARA_SENSITIVITAS}) = analisis sensitivitas;\n"
        f"   dilaporkan bila peringkat kandidat teratas berubah. Skor dinormalisasi peringkat (persentil) sebelum AHP.\n"
        f"6. Hasil tidak diulang dengan pengaturan lain untuk mendapat hasil berbeda.\n", encoding="utf-8")
    print(f"Aturan ditulis: {f}")


# ─────────────────────────────────────────────
# LANGKAH 1: primary_topic paper UKP
# ─────────────────────────────────────────────
POLA_W = re.compile(r"(?:openalex\.org/)?(W\d{4,})$", re.I)


def id_paper(df: pd.DataFrame) -> pd.DataFrame:
    """paper_id -> openalex_id (Wxxx) dan/atau doi (10.xxx), dicari dari kolom yang ada."""
    out = pd.DataFrame({"paper_id": df["paper_id"].astype(str)})
    w = pd.Series("", index=df.index)
    for c in [c for c in df.columns if c in ("paper_id", "openalex_id", "id_openalex", "openalex")]:
        m = df[c].astype(str).str.strip().str.extract(POLA_W)[0]
        w = w.where(w != "", m.fillna(""))
    out["openalex_id"] = w.str.upper().values
    d = pd.Series("", index=df.index)
    for c in [c for c in df.columns if "doi" in c.lower()]:
        m = df[c].astype(str).str.lower().str.extract(r"(10\.\d{4,9}/\S+)")[0]
        d = d.where(d != "", m.fillna(""))
    out["doi"] = d.str.rstrip(".").values
    return out


def kecuali(df: pd.DataFrame) -> pd.Series:
    """True = paper tidak dipakai: tipe bukan penelitian, jurnal mahasiswa, atribusi/duplikat, PkM."""
    m = pd.Series(False, index=df.index)
    for c in ("tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan", "pkm"):
        if c in df.columns:
            m |= df[c].astype(str).str.strip().str.lower().isin(["true", "1", "ya", "yes"])
        else:
            print(f"  [i] kolom {c} tidak ada di korpus -> tidak dipakai sebagai penyaring")
    return m


def isi_topik(baris: list, js_results: list, kunci: str):
    peta = {}
    for w in js_results:
        pt = w.get("primary_topic") or {}
        rec = {"openalex_id": (w.get("id") or "").split("/")[-1].upper(),
               "doi_oa": (w.get("doi") or "").lower().replace("https://doi.org/", ""),
               "topik_oa": (pt.get("id") or "").split("/")[-1], "topik_oa_nama": pt.get("display_name", ""),
               "subfield": (pt.get("subfield") or {}).get("display_name", ""),
               "field": (pt.get("field") or {}).get("display_name", ""),
               "domain": (pt.get("domain") or {}).get("display_name", ""), "skor_topik": pt.get("score")}
        peta[rec["openalex_id"] if kunci == "openalex_id" else rec["doi_oa"]] = rec
    return peta


def ambil_paper():
    if F_PAPER.exists():
        lama = pd.read_csv(F_PAPER, dtype=str, keep_default_na=False)
    else:
        lama = pd.DataFrame(columns=["paper_id"])
    df = pd.read_csv(CORPUS_CSV, dtype=str, keep_default_na=False)
    n_awal = len(df)
    df = df[~kecuali(df)]
    print(f"Korpus {n_awal} paper | dikecualikan/PkM (tidak dicari) {n_awal - len(df)}")
    ids = id_paper(df)
    ids = ids[~ids["paper_id"].isin(lama["paper_id"])]
    print(f"Dipakai {len(df)} paper | belum dicari {len(ids)} | punya OpenAlex ID {int((ids['openalex_id'] != '').sum())}"
          f" | hanya DOI {int(((ids['openalex_id'] == '') & (ids['doi'] != '')).sum())}"
          f" | tanpa keduanya {int(((ids['openalex_id'] == '') & (ids['doi'] == '')).sum())}")
    hasil = []
    for kunci, flt in (("openalex_id", "openalex"), ("doi", "doi")):
        sub = ids[ids[kunci] != ""] if kunci == "openalex_id" else ids[(ids["openalex_id"] == "") & (ids["doi"] != "")]
        nilai = sub[kunci].tolist()
        for i in range(0, len(nilai), BATCH):
            potong = nilai[i:i + BATCH]
            try:
                js = panggil({"filter": f"{flt}:{'|'.join(potong)}", "per_page": 200,
                              "select": "id,doi,primary_topic"})
                peta = isi_topik(potong, js.get("results", []), kunci)
            except RuntimeError as e:
                print(f"  [!] batch {kunci} {i}: {e} -> dilewati (akan dicoba lagi di run berikutnya)")
                continue
            for pid, v in zip(sub["paper_id"].iloc[i:i + BATCH], potong):
                rec = peta.get(v.upper() if kunci == "openalex_id" else v.lower())
                hasil.append({"paper_id": pid, "dicari_via": kunci, **(rec or {"topik_oa": ""})})
            if (i // BATCH) % 10 == 0:
                print(f"  {kunci}: {min(i + BATCH, len(nilai))}/{len(nilai)}")
                simpan_paper(lama, hasil)
    for pid in ids.loc[(ids["openalex_id"] == "") & (ids["doi"] == ""), "paper_id"]:
        hasil.append({"paper_id": pid, "dicari_via": "tidak ada ID/DOI", "topik_oa": ""})
    t = simpan_paper(lama, hasil)
    ada = (t["topik_oa"].fillna("") != "").sum()
    print(f"primary_topic ditemukan: {ada}/{len(t)} paper ({100 * ada / max(len(t), 1):.1f}%) -> {F_PAPER}")
    return t


def simpan_paper(lama, hasil):
    t = pd.concat([lama, pd.DataFrame(hasil)], ignore_index=True).drop_duplicates("paper_id", keep="last")
    t.to_csv(F_PAPER, index=False, encoding="utf-8-sig")
    return t


# ─────────────────────────────────────────────
# LANGKAH 2: jumlah per tahun
# ─────────────────────────────────────────────
def ambil_hitung(paper: pd.DataFrame):
    if not F_TOTAL.exists():
        rows = []
        for cak, flt in (("global", "is_paratext:false"),
                         ("ID", f"is_paratext:false,authorships.countries:{NEGARA_SENSITIVITAS}")):
            for th, n in per_tahun(flt).items():
                rows.append({"cakupan": cak, "tahun": th, "jumlah": n})
        pd.DataFrame(rows).to_csv(F_TOTAL, index=False, encoding="utf-8-sig")
        print(f"Total publikasi per tahun disimpan: {F_TOTAL}")
    lama = pd.read_csv(F_HITUNG, dtype={"topik_oa": str}) if F_HITUNG.exists() else \
        pd.DataFrame(columns=["topik_oa", "cakupan", "tahun", "jumlah"])
    sudah = set(zip(lama["topik_oa"], lama["cakupan"]))
    topik = sorted({t for t in paper["topik_oa"].fillna("") if t})
    rows = lama.to_dict("records")
    perlu = [(t, c) for t in topik for c in ("global", "ID") if (t, c) not in sudah]
    print(f"Topik OpenAlex unik: {len(topik)} | panggilan yang perlu: {len(perlu)}")
    for j, (t, cak) in enumerate(perlu, 1):
        flt = f"primary_topic.id:{t},is_paratext:false" + \
              (f",authorships.countries:{NEGARA_SENSITIVITAS}" if cak == "ID" else "")
        try:
            for th, n in per_tahun(flt).items():
                rows.append({"topik_oa": t, "cakupan": cak, "tahun": th, "jumlah": n})
        except RuntimeError as e:
            print(f"  [!] {t} {cak}: {e} -> dilewati")
        if j % 25 == 0 or j == len(perlu):
            pd.DataFrame(rows).to_csv(F_HITUNG, index=False, encoding="utf-8-sig")
            print(f"  {j}/{len(perlu)}")
    pd.DataFrame(rows).to_csv(F_HITUNG, index=False, encoding="utf-8-sig")


# ─────────────────────────────────────────────
# LANGKAH 3-4: pertumbuhan
# ─────────────────────────────────────────────
def kemiringan(y_tahun: dict, total: dict) -> float:
    x = np.array(TAHUN, dtype=float)
    y = np.log(np.array([(y_tahun.get(t, 0) + 0.5) / total[t] for t in TAHUN]))
    return float(np.polyfit(x - x.mean(), y, 1)[0])


def hitung():
    for f in (F_PAPER, F_HITUNG, F_TOTAL):
        if not f.exists():
            raise SystemExit(f"{f.name} belum ada -> python tren_riset.py ambil dulu.")
    if not DOKUMEN_TOPIK.exists():
        raise SystemExit(f"{DOKUMEN_TOPIK} belum ada -> jalankan topic_modeling.py MODE final dulu.")
    paper = pd.read_csv(F_PAPER, dtype=str, keep_default_na=False)
    h = pd.read_csv(F_HITUNG, dtype={"topik_oa": str})
    tot = pd.read_csv(F_TOTAL)
    tren = []
    for (t, cak), s in h.groupby(["topik_oa", "cakupan"]):
        total = dict(zip(tot.loc[tot["cakupan"] == cak, "tahun"], tot.loc[tot["cakupan"] == cak, "jumlah"]))
        jml = dict(zip(s["tahun"], s["jumlah"]))
        tren.append({"topik_oa": t, "cakupan": cak, "pertumbuhan": round(kemiringan(jml, total), 4),
                     "jumlah_2021_2025": int(s["jumlah"].sum())})
    tren = pd.DataFrame(tren).pivot(index="topik_oa", columns="cakupan").reset_index()
    tren.columns = ["topik_oa"] + [f"{a}_{b}" for a, b in tren.columns[1:]]
    nama = paper.drop_duplicates("topik_oa").set_index("topik_oa")[["topik_oa_nama", "subfield", "field"]]
    tren = tren.join(nama, on="topik_oa")
    tren.to_csv(DIR_T / "tren_topik_openalex.csv", index=False, encoding="utf-8-sig")

    dok = pd.read_csv(DOKUMEN_TOPIK, dtype=str, keep_default_na=False)
    n0 = len(dok)
    dok = dok[~dok["topik_via"].str.startswith("dikecualikan") & ~dok["topik_via"].str.startswith("pkm")
              & ~kecuali(dok) & (dok["topik"] != "-1") & (dok["topik"] != "")]
    print(f"Paper riset bertopik dipakai: {len(dok)}/{n0} (dikecualikan, PkM, dan tanpa topik tidak dihitung)")
    d = dok[["paper_id", "topik"]].merge(paper[["paper_id", "topik_oa"]], on="paper_id", how="left")
    d["topik_oa"] = d["topik_oa"].fillna("")
    tr = tren.set_index("topik_oa")
    rows = []
    for top, s in d.groupby("topik"):
        ada = s[s["topik_oa"] != ""]
        w = ada["topik_oa"].value_counts()
        w = w[w.index.isin(tr.index)]
        r = {"topik": top, "n_paper": len(s), "cakupan_pct": round(100 * len(ada) / len(s), 1),
             "n_topik_openalex": len(w)}
        for cak in ("global", "ID"):
            g = tr.loc[w.index, f"pertumbuhan_{cak}"]
            r[f"tren_{cak}"] = round(float(np.average(g, weights=w.values)), 4) if len(w) else np.nan
        top3 = w.head(3)
        r["topik_openalex_teratas"] = " | ".join(f"{tr.loc[i, 'topik_oa_nama']} ({n})" for i, n in top3.items())
        r["porsi_top3_pct"] = round(100 * top3.sum() / max(w.sum(), 1), 1)
        rows.append(r)
    u = pd.DataFrame(rows)
    u["topik"] = pd.to_numeric(u["topik"], errors="coerce")
    u = u.sort_values("topik")
    u["peringkat_global"] = u["tren_global"].rank(ascending=False, method="min")
    u["peringkat_ID"] = u["tren_ID"].rank(ascending=False, method="min")
    u.to_csv(DIR_T / "tren_topik_ukp.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(u.to_string(index=False))
    rho = u[["tren_global", "tren_ID"]].corr(method="spearman").iloc[0, 1]
    print(f"\nSpearman tren global vs Indonesia (sensitivitas): {rho:.3f}")
    print(f"Disimpan: {DIR_T / 'tren_topik_ukp.csv'}")


# ─────────────────────────────────────────────
def uji():
    print("Uji 1: total publikasi global per tahun")
    print("  ", per_tahun("is_paratext:false"))
    print(f"Uji 2: total publikasi berafiliasi {NEGARA_SENSITIVITAS} per tahun")
    print("  ", per_tahun(f"is_paratext:false,authorships.countries:{NEGARA_SENSITIVITAS}"))
    df = pd.read_csv(CORPUS_CSV, dtype=str, keep_default_na=False, nrows=200)
    ids = id_paper(df)
    w = ids.loc[ids["openalex_id"] != "", "openalex_id"].head(3).tolist()
    print(f"Uji 3: primary_topic 3 paper korpus {w}")
    if w:
        js = panggil({"filter": f"openalex:{'|'.join(w)}", "select": "id,primary_topic"})
        for r in js.get("results", []):
            print("  ", r["id"].split("/")[-1], "->", (r.get("primary_topic") or {}).get("display_name"))
    else:
        print("   [!] tidak ada OpenAlex ID di 200 baris pertama; kolom korpus:", list(df.columns)[:15])
    d = ids.loc[ids["doi"] != "", "doi"].head(2).tolist()
    print(f"Uji 4: primary_topic lewat DOI {d}")
    if d:
        js = panggil({"filter": f"doi:{'|'.join(d)}", "select": "id,doi,primary_topic"})
        print(f"   ditemukan {len(js.get('results', []))}/{len(d)}")
        for r in js.get("results", []):
            print("  ", r.get("doi"), "->", (r.get("primary_topic") or {}).get("display_name"))
    else:
        print("   [!] tidak ada kolom DOI terbaca di 200 baris pertama")
    print("\nKalau uji keluar angka/nama topik, lanjut:  python tren_riset.py ambil")


def main():
    global MODE
    if len(sys.argv) > 1:
        MODE = sys.argv[1]
    if MODE not in ("uji", "ambil", "hitung"):
        raise SystemExit("pakai: python tren_riset.py uji | ambil | hitung")
    DIR_T.mkdir(parents=True, exist_ok=True)
    if MODE == "uji":
        uji()
    elif MODE == "ambil":
        tulis_aturan()
        p = ambil_paper()
        ambil_hitung(p)
        print("\nSelesai mengambil. Setelah topic_modeling.py MODE final:  python tren_riset.py hitung")
    else:
        hitung()


if __name__ == "__main__":
    main()