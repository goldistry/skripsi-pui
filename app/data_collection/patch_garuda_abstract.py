"""
app/preprocessing/cleaning_data/patch_garuda_abstract.py

Patch abstract Garuda yang kosong/sampah ('-----', '-', dll) dari OpenAlex.
Hanya untuk Garuda yg sudah Petra (garuda_petra_only.csv) -> hemat API.

Author Garuda sudah lengkap, jadi TIDAK ambil author -- hanya abstract.
Auto-save + resume. Buang di sini? TIDAK -- baris tanpa abstract dibiarkan,
dibuang belakangan di clean terpadu (biar bisa retry patch dulu).

Input/Output: garuda_petra_only.csv (ditimpa in-place, dgn resume)
"""

import re
import time
import sys
import urllib.parse
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "publikasi"

DATA_CSV = DATA_DIR / "garuda_petra_only.csv"

EMAIL = "c14230250@john.petra.ac.id"
SLEEP = 0.15
SAVE_EVERY = 25

session = requests.Session()
session.headers.update({"User-Agent": f"mailto:{EMAIL}"})


def is_empty_abstract(text) -> bool:
    """
    True kalau abstract kosong/sampah. Menghitung karakter bermakna dari
    Latin DAN Han (Mandarin) -- supaya abstract berbahasa Mandarin (jurusan
    Chinese Petra) tidak salah dianggap kosong hanya karena tak ada huruf Latin.
    """
    if pd.isna(text):
        return True
    t = str(text).strip().lower()
    if t in ("", "none", "null", "na", "n/a", "nan"):
        return True
    latin = len(re.sub(r"[^a-z]", "", t))            # huruf Latin
    han = len(re.findall(r"[\u4e00-\u9fff]", t))     # karakter Mandarin
    return (latin + han) < 10                         # gabungan < 10 = sampah


def reconstruct_abstract(inverted_index) -> str:
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    max_i = max(pos for positions in inverted_index.values() for pos in positions)
    words = [""] * (max_i + 1)
    for word, positions in inverted_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words).strip()


def fetch_abstract(doi, title) -> str:
    if pd.notna(doi) and str(doi).strip():
        clean = str(doi).replace("https://doi.org/", "").strip()
        url = f"https://api.openalex.org/works/doi:{urllib.parse.quote(clean)}"
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200:
                a = reconstruct_abstract(r.json().get("abstract_inverted_index"))
                if a:
                    return a
        except Exception:
            pass
    if pd.notna(title) and str(title).strip():
        url = f"https://api.openalex.org/works?filter=title.search:{urllib.parse.quote(str(title).strip())}&per_page=1"
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200:
                res = r.json().get("results", [])
                if res:
                    a = reconstruct_abstract(res[0].get("abstract_inverted_index"))
                    if a:
                        return a
        except Exception:
            pass
    return ""


def main():
    df = pd.read_csv(DATA_CSV, encoding="utf-8")
    df["abstract"] = df["abstract"].fillna("").astype(str)

    # kolom penanda supaya resume tahu mana yg sudah dicoba
    if "_abstract_patched" not in df.columns:
        df["_abstract_patched"] = pd.NA

    # yg perlu patch: abstract kosong DAN belum pernah dicoba
    need = df[df["abstract"].apply(is_empty_abstract) & df["_abstract_patched"].isna()]
    print("=" * 60)
    print("PATCH ABSTRACT GARUDA (OpenAlex)")
    print("=" * 60)
    print(f"Total Garuda Petra   : {len(df)}")
    print(f"Abstract kosong      : {df['abstract'].apply(is_empty_abstract).sum()}")
    print(f"Perlu dipatch (baru) : {len(need)}\n")

    done = 0
    for idx in need.index:
        row = df.loc[idx]
        new_abs = fetch_abstract(row.get("doi"), row.get("judul"))
        if new_abs:
            df.at[idx, "abstract"] = new_abs
            df.at[idx, "_abstract_patched"] = "ok"
        else:
            df.at[idx, "_abstract_patched"] = "gagal"
        done += 1
        short = str(row.get("judul", ""))[:40].ljust(40)
        sys.stdout.write(f"\r    [{done}/{len(need)}] {short}")
        sys.stdout.flush()
        time.sleep(SLEEP)
        if done % SAVE_EVERY == 0:
            df.to_csv(DATA_CSV, index=False, encoding="utf-8")

    df.to_csv(DATA_CSV, index=False, encoding="utf-8")

    sisa_kosong = df["abstract"].apply(is_empty_abstract).sum()
    print(f"\n\nSelesai. Abstract masih kosong: {sisa_kosong}")
    print(f"(jalankan ulang utk retry yg 'gagal' kalau perlu)")
    print(f"Output: {DATA_CSV}")


if __name__ == "__main__":
    main()