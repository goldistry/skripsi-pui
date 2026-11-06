"""
app/data_collection/try_crossref_abstract.py

UJI: coba ambil abstract dari Crossref untuk publikasi Scopus ber-DOI yang
abstract-nya tidak ada di OpenAlex. Crossref kadang punya abstract yg OpenAlex
tak simpan. Ini cuma UJI hit-rate -- belum menyimpan; kalau hasilnya banyak,
baru kita integrasikan.

Crossref abstract sering dalam JATS XML (ada tag <jats:p> dll) -> dibersihkan.
"""

import re
import time
import sys
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "publikasi"
INPUT_CSV = DATA_DIR / "scopus_enriched.csv"

EMAIL = "c14230250@john.petra.ac.id"
session = requests.Session()
session.headers.update({"User-Agent": f"PCU-research (mailto:{EMAIL})"})


def is_empty(t):
    if pd.isna(t): return True
    s = str(t).strip().lower()
    if s in ("", "none", "null", "na", "n/a", "nan"): return True
    return (len(re.sub(r"[^a-z]", "", s)) + len(re.findall(r"[\u4e00-\u9fff]", s))) < 10


def clean_jats(raw: str) -> str:
    """Bersihkan abstract Crossref dari tag JATS/XML + prefix 'Abstract'."""
    if not raw:
        return ""
    t = re.sub(r"<[^>]+>", " ", raw)          # buang tag <jats:p> dll
    t = re.sub(r"^\s*abstract\s*", "", t, flags=re.IGNORECASE)  # buang kata 'Abstract' di awal
    t = re.sub(r"\s+", " ", t).strip()
    return t


def fetch_crossref_abstract(doi: str) -> str:
    clean = str(doi).replace("https://doi.org/", "").strip()
    url = f"https://api.crossref.org/works/{clean}"
    try:
        r = session.get(url, timeout=15)
        if r.status_code == 200:
            msg = r.json().get("message", {})
            return clean_jats(msg.get("abstract", ""))
    except Exception:
        pass
    return ""


def main():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    # target: abstract kosong DAN punya DOI
    kosong = df[df["abstract"].apply(is_empty)]
    ber_doi = kosong[~(kosong["doi"].isna() | kosong["doi"].astype(str).str.strip().isin(["", "nan"]))]
    print(f"Target uji (kosong + ber-DOI): {len(ber_doi)}")

    dapat = 0
    hasil = []
    for i, (idx, row) in enumerate(ber_doi.iterrows(), 1):
        abs_cr = fetch_crossref_abstract(row["doi"])
        ok = not is_empty(abs_cr)
        if ok:
            dapat += 1
        hasil.append({"paper_id": row["paper_id"], "judul": str(row["judul"])[:50],
                      "dapat": ok, "abstract_crossref": abs_cr})
        sys.stdout.write(f"\r    [{i}/{len(ber_doi)}] dapat: {dapat}")
        sys.stdout.flush()
        time.sleep(0.2)

    print(f"\n\nHASIL UJI CROSSREF:")
    print(f"  Dari {len(ber_doi)} ber-DOI kosong, Crossref punya abstract: {dapat}")
    print(f"  Tetap tidak ada: {len(ber_doi) - dapat}")

    # simpan hasil uji utk dilihat
    dfh = pd.DataFrame(hasil)
    out = BASE_DIR / "data" / "review" / "uji_crossref_abstract.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    dfh.to_csv(out, index=False, encoding="utf-8")
    print(f"\nDetail: {out}")
    print("Contoh yg dapat:")
    for _, r in dfh[dfh["dapat"]].head(5).iterrows():
        print(f"  {r['judul']} | {r['abstract_crossref'][:80]}")


if __name__ == "__main__":
    main()