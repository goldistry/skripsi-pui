"""
app/data_collection/enrich_citation_openalex.py

Ambil jumlah sitasi (cited_by_count) dari OpenAlex untuk SEMUA publikasi
(Scopus + Garuda) di corpus merged. Disimpan di kolom BARU 'citation_openalex'
supaya konsisten satu sumber untuk semua (Garuda total_kutipan=0, Scopus pakai
sitasi Scopus; OpenAlex jadi sumber seragam untuk perbandingan Kriteria 1).

total_kutipan asli TIDAK ditimpa (tetap ada untuk audit).
Auto-save + resume.
"""

import time
import sys
import urllib.parse
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "publikasi"

DATA_CSV = DATA_DIR / "data_publikasi_merged.csv"

EMAIL = "c14230250@john.petra.ac.id"
SLEEP = 0.15
SAVE_EVERY = 25

session = requests.Session()
session.headers.update({"User-Agent": f"mailto:{EMAIL}"})


def fetch_citation(doi, title):
    """Return cited_by_count (int) dari OpenAlex, atau None kalau tak ketemu."""
    if pd.notna(doi) and str(doi).strip() not in ("", "nan"):
        clean = str(doi).replace("https://doi.org/", "").strip()
        url = f"https://api.openalex.org/works/doi:{urllib.parse.quote(clean)}"
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200:
                return r.json().get("cited_by_count")
        except Exception:
            pass
    if pd.notna(title) and str(title).strip():
        url = f"https://api.openalex.org/works?filter=title.search:{urllib.parse.quote(str(title).strip())}"
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200:
                res = r.json().get("results", [])
                if res:
                    return res[0].get("cited_by_count")
        except Exception:
            pass
    return None


def main():
    df = pd.read_csv(DATA_CSV, encoding="utf-8")

    if "citation_openalex" not in df.columns:
        df["citation_openalex"] = pd.NA
    if "_citation_checked" not in df.columns:
        df["_citation_checked"] = pd.NA

    # yg belum dicek
    need = df[df["_citation_checked"].isna()]
    print("=" * 60)
    print("ENRICH CITATION dari OpenAlex")
    print("=" * 60)
    print(f"Total: {len(df)} | perlu dicek: {len(need)}\n")

    done = 0
    for idx in need.index:
        row = df.loc[idx]
        cit = fetch_citation(row.get("doi"), row.get("judul"))
        df.at[idx, "citation_openalex"] = cit if cit is not None else pd.NA
        df.at[idx, "_citation_checked"] = "ok" if cit is not None else "notfound"
        done += 1
        short = str(row.get("judul", ""))[:40].ljust(40)
        sys.stdout.write(f"\r    [{done}/{len(need)}] {short} -> {cit}")
        sys.stdout.flush()
        time.sleep(SLEEP)
        if done % SAVE_EVERY == 0:
            df.to_csv(DATA_CSV, index=False, encoding="utf-8")

    df.to_csv(DATA_CSV, index=False, encoding="utf-8")

    ada = df["citation_openalex"].notna().sum()
    print(f"\n\nSelesai. Citation OpenAlex terisi: {ada}/{len(df)}")
    print(f"Tidak ditemukan di OpenAlex: {(df['_citation_checked']=='notfound').sum()}")
    print(f"Output: {DATA_CSV}")


if __name__ == "__main__":
    main()