"""
app/preprocessing/cleaning_data/reclassify_scopus_final.py

Terapkan aturan pencocokan dosen VERSI BARU (dosen_matcher: alias, gelar dibuang,
nama 1 kata wajib berafiliasi Petra) ke hasil Scopus yang SUDAH final
(scopus_final_status.csv), TANPA mengulang filter dan TANPA mengulang review manual.
Menggantikan patch_scopus_singleword.py (tidak perlu dijalankan lagi).

Yang dilakukan:
  1. Baris PETRA OTOMATIS (_status_scopus == 'PETRA'):
       - cocok nama lengkap / alias            -> tetap PETRA
       - cuma cocok nama 1 kata                -> dicek ke OpenAlex (by DOI):
            penulis 1 kata itu berafiliasi Petra -> tetap PETRA
            tidak                               -> BUANG
       - tidak cocok sama sekali (aturan baru) -> BUANG
         (ini yg dulu lolos krn aturan 1 kata longgar, mis. 'Amelia Lorensia')
  2. Baris PETRA hasil REVIEW MANUAL: status TIDAK diubah. Script cuma mencoba
     mengisi dosen_cocok/prodi dari OpenAlex (penulis yg berafiliasi Petra).
  3. Baris non-PETRA: tidak disentuh. (Aturan baru lebih ketat dari aturan lama,
     jadi tidak ada baris BUANG yang bisa berubah jadi PETRA.)
  4. Semua baris PETRA dapat kolom dosen_cocok, penulis_cocok, cocok_via, prodi, n_prodi.

Kalau koneksi OpenAlex gagal, baris itu TIDAK diubah (dicatat), jalankan ulang nanti.
Sebelum menimpa file, dibuat backup .BAK.csv. Semua perubahan dicatat di laporan.
"""

import difflib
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
DATA_DIR = BASE_DIR / "data" / "publikasi" / "scopus"
REVIEW_DIR = BASE_DIR / "data" / "review"

FINAL_CSV = DATA_DIR / "scopus_final_status.csv"
BACKUP_CSV = DATA_DIR / "scopus_final_status.BAK.csv"
REPORT_CSV = REVIEW_DIR / "scopus_reclassify_report.csv"
DOSEN_CSV = BASE_DIR / "data" / "dosen" / "Dosen.csv"
ALIAS_CSV = BASE_DIR / "data" / "dosen" / "dosen_alias.csv"

APPLY = True          # False = cuma laporan, file final tidak ditimpa
EMAIL = "c14230250@john.petra.ac.id"
SLEEP = 0.15
TITLE_SIM_MIN = 0.90

sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from dosen_matcher import DosenMatcher, is_petra_authorship  # noqa: E402

session = requests.Session()
session.headers.update({"User-Agent": f"mailto:{EMAIL}"})

NEW_COLS = ["dosen_cocok", "penulis_cocok", "cocok_via", "prodi", "n_prodi"]


def _empty(v) -> bool:
    return pd.isna(v) or str(v).strip() in ("", "nan")


def author_source(row) -> str:
    oa = row.get("penulis_openalex", "")
    return str(row.get("penulis", "")) if _empty(oa) else str(oa)


def get_work(doi, judul):
    """Return (work|None, catatan, error_koneksi: bool)."""
    try:
        if not _empty(doi):
            clean = str(doi).replace("https://doi.org/", "").strip()
            r = session.get(f"https://api.openalex.org/works/doi:{urllib.parse.quote(clean)}", timeout=15)
            if r.status_code == 200:
                return r.json(), "OpenAlex by DOI", False
            if r.status_code not in (404,):
                return None, f"HTTP {r.status_code}", True
        if not _empty(judul):
            q = urllib.parse.quote(str(judul).strip())
            r = session.get(f"https://api.openalex.org/works?filter=title.search:{q}&per_page=1", timeout=15)
            if r.status_code != 200:
                return None, f"HTTP {r.status_code}", True
            res = r.json().get("results", [])
            if res:
                t1, t2 = str(judul).lower().strip(), str(res[0].get("title") or "").lower().strip()
                if t2 and difflib.SequenceMatcher(None, t1, t2).ratio() >= TITLE_SIM_MIN:
                    return res[0], "OpenAlex by judul", False
        return None, "tidak ditemukan di OpenAlex", False
    except Exception as e:
        return None, f"koneksi gagal: {e}", True


def petra_hits_from_work(work, matcher, only_single=False) -> dict:
    """Dosen yang cocok DAN penulisnya berafiliasi Petra di work OpenAlex."""
    out = {}
    for a in work.get("authorships", []) or []:
        if not is_petra_authorship(a):
            continue
        name = (a.get("author") or {}).get("display_name") or ""
        for h in matcher.match_author(name):
            if only_single and not h["perlu_afiliasi"]:
                continue
            out[h["nama_dosen"]] = {**h, "penulis": name}
    return out


def credit_columns(credited: dict) -> dict:
    prodi = sorted({h["unit"] for h in credited.values() if h.get("unit")})
    return {
        "dosen_cocok": "; ".join(sorted(credited)),
        "penulis_cocok": "; ".join(sorted({h["penulis"] for h in credited.values()})),
        "cocok_via": "; ".join(sorted({h["via"] for h in credited.values()})),
        "prodi": "; ".join(prodi),
        "n_prodi": len(prodi),
    }


def main():
    print(f"INPUT : {FINAL_CSV}")
    if not FINAL_CSV.exists():
        raise SystemExit("scopus_final_status.csv tidak ada di path di atas.")
    df = pd.read_csv(FINAL_CSV, encoding="utf-8")
    for c in ["_status_scopus", "_status_final"]:
        if c not in df.columns:
            raise SystemExit(f"Kolom {c} tidak ada. Salah file?")
    for c in NEW_COLS + ["_reclass_note"]:
        df[c] = df[c].astype(object) if c in df.columns else pd.Series(pd.NA, index=df.index, dtype=object)

    matcher = DosenMatcher(DOSEN_CSV, ALIAS_CSV)
    auto = (df["_status_scopus"] == "PETRA") & (df["_status_final"] == "PETRA")
    manual = (df["_status_scopus"] != "PETRA") & (df["_status_final"] == "PETRA")
    print(f"PETRA otomatis: {int(auto.sum())} | PETRA hasil review manual: {int(manual.sum())}\n")

    report, n = [], {"tetap_lengkap_alias": 0, "tetap_1kata_terkonfirmasi": 0,
                     "buang_tak_cocok": 0, "buang_1kata_tak_terkonfirmasi": 0,
                     "tak_diubah_gagal_koneksi": 0, "manual_dosen_terisi": 0,
                     "manual_dosen_kosong": 0}

    for idx in df[auto | manual].index:
        row = df.loc[idx]
        before = row["_status_final"]
        credited, note = {}, ""

        if auto[idx]:
            hits = matcher.match_authors(author_source(row))
            full = [h for h in hits if not h["perlu_afiliasi"]]
            mono = [h for h in hits if h["perlu_afiliasi"]]
            credited = {h["nama_dosen"]: h for h in full}

            if mono:
                work, wnote, err = get_work(row.get("doi"), row.get("judul"))
                time.sleep(SLEEP)
                if err:
                    n["tak_diubah_gagal_koneksi"] += 1
                    df.at[idx, "_reclass_note"] = f"{wnote} -> belum diputuskan, jalankan ulang"
                    report.append({"paper_id": row.get("paper_id"), "judul": row.get("judul"),
                                   "sebelum": before, "sesudah": before, "catatan": df.at[idx, "_reclass_note"]})
                    continue
                if work:
                    conf = petra_hits_from_work(work, matcher, only_single=True)
                    credited.update({k: v for k, v in conf.items() if k in {m["nama_dosen"] for m in mono}})
                note = wnote

            if credited:
                if any(h["via"] == "satu_kata" for h in credited.values()) and not full:
                    n["tetap_1kata_terkonfirmasi"] += 1
                    note = f"nama 1 kata terkonfirmasi Petra ({note})"
                else:
                    n["tetap_lengkap_alias"] += 1
                    note = note or "nama lengkap/alias cocok"
            else:
                df.at[idx, "_status_final"] = "BUANG"
                if mono:
                    n["buang_1kata_tak_terkonfirmasi"] += 1
                    note = f"nama 1 kata tidak terkonfirmasi Petra ({note})"
                else:
                    n["buang_tak_cocok"] += 1
                    note = "tidak ada dosen cocok dengan aturan baru (dulu lolos krn aturan 1 kata longgar)"

        else:  # manual: status tidak diubah, cuma isi dosen/prodi kalau bisa
            work, wnote, err = get_work(row.get("doi"), row.get("judul"))
            time.sleep(SLEEP)
            if work:
                credited = petra_hits_from_work(work, matcher)
            if credited:
                n["manual_dosen_terisi"] += 1
                note = f"review manual; dosen dari {wnote}"
            else:
                n["manual_dosen_kosong"] += 1
                note = f"review manual; dosen tidak teridentifikasi ({wnote})"
                df.at[idx, "cocok_via"] = "manual"

        if credited:
            for k, v in credit_columns(credited).items():
                df.at[idx, k] = v
        df.at[idx, "_reclass_note"] = note
        after = df.at[idx, "_status_final"]
        if after != before or manual[idx] or any(h["via"] != "nama_lengkap" for h in credited.values()):
            report.append({"paper_id": row.get("paper_id"), "judul": row.get("judul"),
                           "penulis": author_source(row)[:120], "sebelum": before, "sesudah": after,
                           "dosen_cocok": df.at[idx, "dosen_cocok"], "cocok_via": df.at[idx, "cocok_via"],
                           "catatan": note})

    print("=" * 64)
    print("RINGKASAN RECLASSIFY SCOPUS")
    print("=" * 64)
    for k, v in n.items():
        print(f"  {k:32s}: {v}")
    print(f"\n  PETRA sebelum: {int((auto | manual).sum())} | "
          f"PETRA sesudah: {int((df['_status_final'] == 'PETRA').sum())}")

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).to_csv(REPORT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nLaporan perubahan: {REPORT_CSV}")

    if APPLY:
        if not BACKUP_CSV.exists():
            pd.read_csv(FINAL_CSV, encoding="utf-8").to_csv(BACKUP_CSV, index=False, encoding="utf-8")
            print(f"Backup: {BACKUP_CSV}")
        else:
            print(f"Backup sudah ada, tidak ditimpa: {BACKUP_CSV}")
        df.to_csv(FINAL_CSV, index=False, encoding="utf-8")
        print(f"DITERAPKAN ke: {FINAL_CSV}")
        print("Berikutnya: jalankan extract_scopus_petra.py")
    else:
        print("APPLY=False -> file final tidak diubah.")


if __name__ == "__main__":
    main()