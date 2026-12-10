"""
cek_cakupan.py   v1.0.1 (10 Nov 2026: tahan ID penulis kosong) -- kalau smpt sblm sidang
(berdiri sendiri; taruh di folder yang sama dengan fetch_openalex.py atau subfolder app/ mana pun)

PERKIRAAN CAKUPAN KORPUS: berapa paper dosen yang TERLEWAT karena OpenAlex diambil per institusi (Petra),
Scopus per afiliasi Petra, dan Garuda per profil dosen.

CARA
  1. Sampel acak N_DOSEN dosen aktif (seed tetap) yang punya ID penulis OpenAlex. ID penulis diambil dari paper
     korpus OpenAlex yang dosennya hanya satu (pasangan nama dosen <-> ID penulis pasti, tidak tertukar).
  2. Semua karya ID penulis itu di OpenAlex, terbit TAHUN_DARI s.d. TAHUN_SAMPAI, TANPA filter institusi.
  3. Dicocokkan ke korpus gabungan (OpenAlex ID, DOI, atau judul yang sama). Yang tidak ada di korpus =
     KANDIDAT TERLEWAT -> dicek manual (ID penulis OpenAlex kadang menggabungkan orang lain bernama sama).
  4. Cakupan per dosen = di korpus / (di korpus + terlewat yang dikonfirmasi).

URUTAN
  python cek_cakupan.py ambil   -> data/cek_cakupan/kandidat_terlewat.csv (+ .xlsx)
  isi kolom cek_manual di kandidat_terlewat.xlsx/.csv:
     ya    = benar paper dosen itu, karya riset, dan memang tidak ada di korpus (TERLEWAT)
     bukan = bukan dosen itu (orang lain bernama sama)
     luar  = di luar cakupan korpus (preprint, erratum, editorial, dataset, abstrak konferensi, dll.)
  python cek_cakupan.py rekap   -> cakupan per dosen + total

API KEY: OPENALEX_API_KEY di .env (sama dengan research_trend.py).
"""

import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ─────────────────────────────────────────────
# PENGATURAN
# ─────────────────────────────────────────────
N_DOSEN = 10
SEED = 42
TAHUN_DARI, TAHUN_SAMPAI = 2021, 2026      # sama dengan rentang korpus (2021 s.d. Juni 2026)
JEDA = 0.15


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
DIR_OA = BASE_DIR / "data" / "publikasi" / "openalex"
CORPUS_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
DIR_C = BASE_DIR / "data" / "cek_cakupan"
F_KAND = DIR_C / "kandidat_terlewat"
F_SAMPEL = DIR_C / "sampel_dosen.csv"
API = "https://api.openalex.org/works"

sesi = requests.Session()
sesi.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=2,
                                                     status_forcelist=[429, 500, 502, 503, 504])))


def api_key() -> str:
    k = os.environ.get("OPENALEX_API_KEY", "").strip()
    env = BASE_DIR / ".env"
    if not k and env.exists():
        for baris in env.read_text(encoding="utf-8").splitlines():
            if baris.strip().startswith("OPENALEX_API_KEY"):
                k = baris.split("=", 1)[1].strip().strip('"').strip("'")
    if not k:
        raise SystemExit("OPENALEX_API_KEY belum ada di .env")
    return k


def norm_judul(t) -> str:
    return re.sub(r"[^a-z0-9]", "", str(t or "").lower())[:120]


def norm_doi(d) -> str:
    m = re.search(r"(10\.\d{4,9}/\S+)", str(d or "").lower())
    return m.group(1).rstrip(".") if m else ""


# ─────────────────────────────────────────────
# 1. ID penulis OpenAlex per dosen
# ─────────────────────────────────────────────
def peta_id_penulis() -> pd.DataFrame:
    files = sorted(DIR_OA.glob("data_publikasi_petra_*.csv"))
    if not files:
        raise SystemExit(f"Tidak ada data_publikasi_petra_*.csv di {DIR_OA}")
    rows = []
    for f in files:
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        for c in ("penulis", "penulis_id", "dosen_cocok", "penulis_cocok"):
            if c not in d.columns:
                raise SystemExit(f"{f.name}: kolom {c} tidak ada")
        d = d[~d["dosen_cocok"].str.contains(";")]          # hanya paper dengan SATU dosen aktif
        for r in d.itertuples():
            nama = [x.strip() for x in r.penulis.split(";")]
            ids = [x.strip() for x in r.penulis_id.split(";")]
            if len(nama) != len(ids):
                continue
            for n, a in zip(nama, ids):
                if n == r.penulis_cocok.strip() and a:
                    rows.append({"dosen": r.dosen_cocok.strip(), "author_id": a})
    p = pd.DataFrame(rows)
    print(f"File OpenAlex: {len(files)} | pasangan dosen-ID penulis (paper satu dosen): {len(p)} | "
          f"dosen: {p['dosen'].nunique()}")
    return p.groupby(["dosen", "author_id"]).size().rename("n_paper").reset_index()


# ─────────────────────────────────────────────
# 2. karya per ID penulis
# ─────────────────────────────────────────────
def karya(author_ids: list, key: str) -> list:
    hasil, cursor = [], "*"
    while cursor:
        time.sleep(JEDA)
        r = sesi.get(API, params={
            "filter": f"author.id:{'|'.join(author_ids)},publication_year:{TAHUN_DARI}-{TAHUN_SAMPAI},"
                      f"is_paratext:false",
            "select": "id,doi,title,publication_year,type,primary_location,authorships",
            "per_page": 200, "cursor": cursor, "api_key": key}, timeout=60)
        if r.status_code != 200:
            raise SystemExit(f"HTTP {r.status_code}: {r.text[:300]}")
        js = r.json()
        hasil += js.get("results", [])
        cursor = js.get("meta", {}).get("next_cursor")
        if not js.get("results"):
            break
    return hasil


def id_penulis(a) -> str:
    return str(((a or {}).get("author") or {}).get("id") or "").split("/")[-1]


def ambil():
    DIR_C.mkdir(parents=True, exist_ok=True)
    peta = peta_id_penulis()
    rng = np.random.default_rng(SEED)
    dosen = sorted(peta["dosen"].unique())
    sampel = sorted(rng.choice(dosen, size=min(N_DOSEN, len(dosen)), replace=False).tolist())
    korpus = pd.read_csv(CORPUS_CSV, dtype=str, keep_default_na=False)
    k_w = set(korpus["paper_id"].str.extract(r"(W\d+)", expand=False).dropna().str.upper())
    k_doi = {norm_doi(x) for c in korpus.columns if "doi" in c.lower() for x in korpus[c]} - {""}
    k_jdl = {norm_judul(x) for c in ("judul", "title_en", "title") if c in korpus.columns for x in korpus[c]} - {""}
    key = api_key()
    rows, ring = [], []
    for nama in sampel:
        ids = peta.loc[peta["dosen"] == nama, "author_id"].tolist()
        ws = karya(ids, key)
        n_ada = 0
        for w in ws:
            wid = (w.get("id") or "").split("/")[-1].upper()
            doi = norm_doi(w.get("doi"))
            jdl = norm_judul(w.get("title"))
            ada = wid in k_w or (doi and doi in k_doi) or (jdl and jdl in k_jdl)
            if ada:
                n_ada += 1
                continue
            src = (w.get("primary_location") or {}).get("source") or {}
            milik = [a for a in (w.get("authorships") or []) if id_penulis(a) in ids]
            aff = sorted({(i or {}).get("display_name") or "" for a in milik for i in (a.get("institutions") or [])}
                         - {""})
            nm = sorted({(a.get("author") or {}).get("display_name") or "" for a in milik} - {""})
            rows.append({"dosen": nama, "judul": w.get("title"), "tahun": w.get("publication_year"),
                         "tipe": w.get("type"), "jurnal": src.get("display_name", ""), "doi": doi,
                         "openalex_id": wid, "nama_di_openalex": "; ".join(nm),
                         "afiliasi_tercatat": "; ".join(aff) or "(kosong)", "cek_manual": "", "catatan": ""})
        ring.append({"dosen": nama, "n_id_penulis": len(ids), "karya_openalex": len(ws), "ada_di_korpus": n_ada,
                     "kandidat_terlewat": len(ws) - n_ada})
        print(f"  {nama}: {len(ws)} karya OpenAlex | di korpus {n_ada} | kandidat terlewat {len(ws) - n_ada}")
    pd.DataFrame(ring).to_csv(F_SAMPEL, index=False, encoding="utf-8-sig")
    k = pd.DataFrame(rows)
    k.to_csv(F_KAND.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    try:
        k.to_excel(F_KAND.with_suffix(".xlsx"), index=False)
    except Exception:  # noqa: BLE001
        pass
    print(f"\nSampel {len(sampel)} dosen (seed {SEED}) -> {F_SAMPEL}\n"
          f"Kandidat terlewat: {len(k)} -> {F_KAND.with_suffix('.xlsx')} (isi kolom cek_manual: ya / bukan / luar)\n"
          f"Lalu: python cek_cakupan.py rekap")


def rekap():
    f = F_KAND.with_suffix(".xlsx") if F_KAND.with_suffix(".xlsx").exists() else F_KAND.with_suffix(".csv")
    k = pd.read_excel(f, dtype=str).fillna("") if f.suffix == ".xlsx" else pd.read_csv(f, dtype=str,
                                                                                        keep_default_na=False)
    s = pd.read_csv(F_SAMPEL)
    k["cek_manual"] = k["cek_manual"].str.strip().str.lower()
    belum = k[~k["cek_manual"].isin(["ya", "bukan", "luar"])]
    if len(belum):
        print(f"[!] {len(belum)} baris cek_manual belum diisi (ya/bukan/luar) -> dihitung belum pasti.")
    ya = k[k["cek_manual"] == "ya"].groupby("dosen").size()
    s["terlewat_dikonfirmasi"] = s["dosen"].map(ya).fillna(0).astype(int)
    s["cakupan_pct"] = (100 * s["ada_di_korpus"] / (s["ada_di_korpus"] + s["terlewat_dikonfirmasi"])
                        .replace(0, np.nan)).round(1)
    print(s.to_string(index=False))
    tot_ada, tot_lewat = s["ada_di_korpus"].sum(), s["terlewat_dikonfirmasi"].sum()
    print(f"\nTOTAL sampel: di korpus {tot_ada}, terlewat {tot_lewat} -> cakupan "
          f"{100 * tot_ada / max(tot_ada + tot_lewat, 1):.1f}%")
    print("Rincian cek_manual:", k["cek_manual"].replace("", "(kosong)").value_counts().to_dict())
    if len(k[k["cek_manual"] == "ya"]):
        print("\nTerlewat menurut tipe / jurnal (5 teratas):")
        print(k[k["cek_manual"] == "ya"]["jurnal"].value_counts().head(5).to_string())
    s.to_csv(DIR_C / "rekap_cakupan.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "ambil":
        ambil()
    elif mode == "rekap":
        rekap()
    else:
        raise SystemExit("pakai: python cek_cakupan.py ambil | rekap")