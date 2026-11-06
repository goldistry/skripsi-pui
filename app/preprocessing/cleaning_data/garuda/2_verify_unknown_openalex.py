"""
app/preprocessing/cleaning_data/verify_unknown_openalex.py

Triangulasi afiliasi via OpenAlex untuk publikasi Garuda yang status-nya BUKAN
'PETRA'. Konfirmasi Petra HANYA jika ada penulis yang (a) namanya cocok dosen
aktif (Dosen.csv + alias, lewat dosen_matcher) DAN (b) penulis ITU SENDIRI
berafiliasi Petra (AF-ID/ROR) di OpenAlex.

Fitur:
  - Fallback cari-by-judul hanya dipercaya kalau judul yang balik mirip >= 0.90.
  - Tahan-resume: hasil lama dipetakan pakai kunci judul+tahun (paper_id Garuda
    masih kosong di tahap ini), dan "True" dari CSV dibaca benar (is_true).
  - Untuk baris yang terkonfirmasi, kolom dosen_cocok/prodi diisi ulang dari
    penulis yang BENAR-BENAR terkonfirmasi Petra (bukan kandidat dari filter).

TIDAK menghapus, hanya menandai.
"""

import difflib
import re
import sys
import time
import urllib.parse
from pathlib import Path

import pandas as pd
import requests


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
DATA_DIR = BASE_DIR / "data" / "publikasi" / "garuda"          # satu folder dgn filter & extract
REVIEW_DIR = BASE_DIR / "data" / "review"

INPUT_CSV = DATA_DIR / "garuda_filtered_status.csv"
OUTPUT_CSV = DATA_DIR / "garuda_openalex_verified.csv"
DOSEN_CSV = BASE_DIR / "data" / "dosen" / "Dosen.csv"
ALIAS_CSV = BASE_DIR / "data" / "dosen" / "dosen_alias.csv"

EMAIL = "c14230250@john.petra.ac.id"
SLEEP = 0.15
SAVE_EVERY = 25
TITLE_SIM_MIN = 0.90

sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from dosen_matcher import DosenMatcher, is_petra_authorship  # noqa: E402

session = requests.Session()
session.headers.update({"User-Agent": f"mailto:{EMAIL}"})

OA_COLS = ["openalex_petra", "_openalex_note", "_oa_dosen_cocok", "_oa_penulis_cocok",
           "_oa_cocok_via", "_oa_prodi", "_oa_n_prodi"]


# ── Utilitas ──────────────────────────────────────────────────────────────
def is_true(v) -> bool:
    return v is True or str(v).strip().lower() == "true"


def row_key(judul, tahun) -> str:
    j = re.sub(r"[^a-z0-9]+", " ", str(judul).lower()).strip()
    t = re.search(r"\d{4}", str(tahun))
    return f"{j}|{t.group(0) if t else ''}"


def title_similar(judul_asli, work) -> bool:
    t1 = str(judul_asli or "").lower().strip()
    t2 = str(work.get("title") or "").lower().strip()
    return bool(t1 and t2) and difflib.SequenceMatcher(None, t1, t2).ratio() >= TITLE_SIM_MIN


def fetch_work(doi, judul):
    """Ambil work OpenAlex by DOI (utama) atau judul (fallback, dgn cek kemiripan)."""
    if isinstance(doi, str) and doi.strip():
        clean = doi.replace("https://doi.org/", "").strip()
        try:
            r = session.get(f"https://api.openalex.org/works/doi:{urllib.parse.quote(clean)}", timeout=15)
            if r.status_code == 200:
                return r.json(), "by DOI"
        except Exception:
            pass
    if isinstance(judul, str) and judul.strip():
        q = urllib.parse.quote(judul.strip())
        try:
            r = session.get(f"https://api.openalex.org/works?filter=title.search:{q}&per_page=1", timeout=15)
            if r.status_code == 200:
                res = r.json().get("results", [])
                if res and title_similar(judul, res[0]):
                    return res[0], "by judul (mirip cukup)"
                if res:
                    return None, "kandidat judul ada tapi TIDAK cukup mirip -> ditolak"
        except Exception:
            pass
    return None, "tidak ditemukan di OpenAlex"


def check_work(work, matcher):
    """Return (confirmed, detail, dict nama_dosen -> {unit, via, penulis})."""
    confirmed, ada_nama = {}, False
    for a in work.get("authorships", []) or []:
        name = (a.get("author") or {}).get("display_name") or ""
        hits = matcher.match_author(name)
        if not hits:
            continue
        ada_nama = True
        if is_petra_authorship(a):
            for h in hits:
                confirmed[h["nama_dosen"]] = {"unit": h["unit"], "via": h["via"], "penulis": name}
    if confirmed:
        return True, "author Petra cocok: " + "; ".join(sorted({c["penulis"] for c in confirmed.values()})), confirmed
    if ada_nama:
        return False, "nama dosen cocok TAPI afiliasinya bukan Petra (kemungkinan orang lain)", {}
    return False, "tidak ada author yang namanya cocok dosen", {}


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    print(f"INPUT : {INPUT_CSV}")
    print(f"OUTPUT: {OUTPUT_CSV}\n")
    if not INPUT_CSV.exists():
        raise SystemExit("INPUT tidak ada -> jalankan filter_garuda_petra.py dulu.")

    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    matcher = DosenMatcher(DOSEN_CSV, ALIAS_CSV)
    df["_key"] = [row_key(j, t) for j, t in zip(df["judul"], df["tahun"])]
    for c in OA_COLS:
        df[c] = pd.NA

    # Resume aman (by judul+tahun)
    if OUTPUT_CSV.exists():
        prev = pd.read_csv(OUTPUT_CSV, encoding="utf-8")
        if {"judul", "tahun", "openalex_petra"}.issubset(prev.columns):
            prev["_key"] = [row_key(j, t) for j, t in zip(prev["judul"], prev["tahun"])]
            prev = prev[prev["openalex_petra"].notna()].drop_duplicates("_key", keep="last")
            keep_cols = [c for c in OA_COLS if c in prev.columns]
            pmap = prev.set_index("_key")[keep_cols].to_dict("index")
            for c in keep_cols:
                df[c] = df["_key"].map(lambda k, c=c: pmap.get(k, {}).get(c, pd.NA))
            print(f"Resume: {len(pmap)} hasil lama dimuat")

    perlu_cek = df[(df["_status"] != "PETRA") & (df["openalex_petra"].isna())]
    print(f"Baris non-PETRA yg dicek ke OpenAlex: {len(perlu_cek)}\n")

    for n, idx in enumerate(perlu_cek.index, start=1):
        row = df.loc[idx]
        work, note = fetch_work(row.get("doi", ""), row.get("judul", ""))
        if work is None:
            df.at[idx, "openalex_petra"] = False
            df.at[idx, "_openalex_note"] = note
        else:
            ok, detail, conf = check_work(work, matcher)
            df.at[idx, "openalex_petra"] = ok
            df.at[idx, "_openalex_note"] = f"{note}; {detail}"
            if ok:
                prodi = sorted({c["unit"] for c in conf.values() if c["unit"]})
                df.at[idx, "_oa_dosen_cocok"] = "; ".join(sorted(conf))
                df.at[idx, "_oa_penulis_cocok"] = "; ".join(sorted({c["penulis"] for c in conf.values()}))
                df.at[idx, "_oa_cocok_via"] = "; ".join(sorted({c["via"] for c in conf.values()}))
                df.at[idx, "_oa_prodi"] = "; ".join(prodi)
                df.at[idx, "_oa_n_prodi"] = len(prodi)
        if n % 10 == 0:
            print(f"  [{n}/{len(perlu_cek)}] -> {df.at[idx, 'openalex_petra']}")
        time.sleep(SLEEP)
        if n % SAVE_EVERY == 0:
            df.drop(columns=["_key"]).to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    # Status final + isi ulang dosen/prodi utk yg terkonfirmasi OpenAlex
    def status_final(r):
        if r["_status"] == "PETRA":
            return "PETRA"
        if is_true(r["openalex_petra"]):
            return "PETRA_OPENALEX"
        return "BUANG"

    df["_status_final"] = df.apply(status_final, axis=1)
    conf_mask = df["_status_final"] == "PETRA_OPENALEX"
    for src, dst in [("_oa_dosen_cocok", "dosen_cocok"), ("_oa_penulis_cocok", "penulis_cocok"),
                     ("_oa_cocok_via", "cocok_via"), ("_oa_prodi", "prodi"), ("_oa_n_prodi", "n_prodi")]:
        if dst not in df.columns:
            df[dst] = pd.NA
        df[dst] = df[dst].astype(object)
        df.loc[conf_mask, dst] = df.loc[conf_mask, src]

    df = df.drop(columns=["_key"])
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    dicek = df[df["_status"] != "PETRA"]
    n_ok = int(dicek["openalex_petra"].apply(is_true).sum())
    print("\n" + "=" * 60)
    print("HASIL")
    print("=" * 60)
    print(f"  Dikonfirmasi Petra via OpenAlex: {n_ok}")
    print(f"  Tidak dikonfirmasi            : {len(dicek) - n_ok}")
    print("\n--- STATUS FINAL ---")
    print(df["_status_final"].value_counts().to_string())

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    sel_cols = [c for c in ["paper_id", "judul", "penulis", "afiliasi_garuda", "jurnal",
                            "dosen_cocok", "prodi", "_openalex_note"] if c in df.columns]
    df.loc[conf_mask, sel_cols].to_csv(REVIEW_DIR / "diselamatkan_openalex.csv", index=False, encoding="utf-8")
    print(f"\nOutput: {OUTPUT_CSV}")
    print(f"Diselamatkan OpenAlex: {REVIEW_DIR / 'diselamatkan_openalex.csv'}")


if __name__ == "__main__":
    main()