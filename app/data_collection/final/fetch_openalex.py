"""
openalex/fetch_openalex.py

Fetch publikasi Petra dari OpenAlex (by AF-ID), LANGSUNG difilter hanya yang
melibatkan dosen aktif (Dosen.csv + dosen_alias.csv).

Pencocokan nama pakai modul bersama app/utils/dosen_matcher.py:
  - nama lengkap / alias (>=2 kata): cocok jika >=2 kata sama.
  - nama 1 kata (mis. 'Yulia', 'Meilinda'): cocok HANYA jika penulis itu SENDIRI
    berafiliasi Petra di paper ini (cek institusi per-penulis dari OpenAlex).
    Alasan: ada dosen kampus lain dgn nama 1 kata yang persis sama.

Kolom tambahan: dosen_cocok, penulis_cocok, cocok_via, prodi, n_prodi,
layak_topik (False = tanpa abstrak, tetap disimpan), sumber='openalex'.

Catatan:
- Cek bilingual dilakukan nanti di tahap lang_detection, bukan di sini.
- 1 baris = 1 paper. Multi-prodi digabung di kolom 'prodi' (dipisah '; ').
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

session = requests.Session()
retries = Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retries))

BASE_DIR   = Path(__file__).resolve().parents[3]
OUTPUT_DIR = BASE_DIR / "data" / "publikasi" / "openalex"
LOG_DIR    = BASE_DIR / "data" / "logs" / "openalex"
DOSEN_CSV  = BASE_DIR / "data" / "dosen" / "Dosen.csv"
ALIAS_CSV  = BASE_DIR / "data" / "dosen" / "dosen_alias.csv"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from dosen_matcher import DosenMatcher, is_petra_authorship  # noqa: E402

EMAIL = "c14230250@john.petra.ac.id"


# ─────────────────────────────────────────────
# Pencocokan dosen aktif per paper
# ─────────────────────────────────────────────
def match_work_lecturers(authorships, matcher):
    """Return (diterima, ditolak_satu_kata).
    diterima: dict nama_dosen -> {unit, via, penulis}
    ditolak_satu_kata: list nama penulis yg cocok nama 1 kata tapi TIDAK berafiliasi Petra."""
    diterima, ditolak = {}, []
    for a in authorships:
        nama_penulis = (a.get("author") or {}).get("display_name") or ""
        if not nama_penulis:
            continue
        for h in matcher.match_author(nama_penulis):
            if h["perlu_afiliasi"] and not is_petra_authorship(a):
                ditolak.append(nama_penulis)
                continue
            prev = diterima.get(h["nama_dosen"])
            if prev is None or (prev["via"] == "satu_kata" and h["via"] != "satu_kata"):
                diterima[h["nama_dosen"]] = {"unit": h["unit"], "via": h["via"], "penulis": nama_penulis}
    return diterima, ditolak


# ─────────────────────────────────────────────
# UTILITAS
# ─────────────────────────────────────────────
def get_openalex_id_from_ror(ror_id: str):
    ror_only = ror_id.split("/")[-1]
    url = f"https://api.openalex.org/institutions?filter=ror:{ror_only}"
    response = requests.get(url, timeout=30)
    if response.status_code == 200:
        data = response.json()
        if data["results"]:
            return data["results"][0]["id"].split("/")[-1]
    return None


def reconstruct_abstract(inverted_index):
    if not inverted_index:
        return None
    word_index = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            word_index[pos] = word
    return " ".join([word_index[i] for i in sorted(word_index.keys())])


def fetch_all_publications(inst_id, year_from=2020):
    all_results, page = [], 1
    print(f"--- Menarik data institusi ID: {inst_id} ---")
    while True:
        params = {
            "filter": f"institutions.id:{inst_id},publication_year:>{year_from}",
            "select": ("id,title,publication_year,publication_date,"
                       "authorships,cited_by_count,abstract_inverted_index,"
                       "doi,primary_location,biblio,is_retracted,type"),
            "per_page": 200, "page": page,
            "mailto": EMAIL,
        }
        time.sleep(0.5)
        response = session.get("https://api.openalex.org/works", params=params, timeout=30)
        if response.status_code != 200:
            print(f"Error halaman {page}: {response.status_code}")
            break
        results = response.json().get("results", [])
        if not results:
            break
        all_results.extend(results)
        print(f"  Halaman {page}… total: {len(all_results)}")
        page += 1
        time.sleep(0.5)
    print(f"Selesai. Total raw: {len(all_results)}\n")
    return all_results


def transform_to_dataframe(raw_results, matcher):
    kept_data, dropped_data = [], []
    n_via = {"nama_lengkap": 0, "alias": 0, "satu_kata": 0}

    for work in raw_results:
        paper_id = work["id"].split("/")[-1]
        judul = work.get("title")

        # 1) retracted -> buang
        is_retracted_field = bool(work.get("is_retracted"))
        is_retracted_title = bool(judul) and "retracted" in judul.lower()
        if is_retracted_field or is_retracted_title:
            alasan = "retracted" if is_retracted_field else "retracted_title_only"
            dropped_data.append({"paper_id": paper_id, "judul": judul, "alasan": alasan})
            continue

        authorships = work.get("authorships", []) or []
        nama_list = [(a.get("author") or {}).get("display_name") or "" for a in authorships]

        # 2) dosen aktif (nama 1 kata wajib berafiliasi Petra)
        diterima, ditolak = match_work_lecturers(authorships, matcher)
        if not diterima:
            alasan = "satu_kata_bukan_petra" if ditolak else "no_active_lecturer"
            dropped_data.append({"paper_id": paper_id, "judul": judul, "alasan": alasan,
                                 "penulis_ditolak": "; ".join(ditolak)})
            continue

        for info in diterima.values():
            n_via[info["via"]] += 1

        dosen_cocok = "; ".join(sorted(diterima))
        penulis_cocok = "; ".join(sorted({i["penulis"] for i in diterima.values()}))
        cocok_via = "; ".join(sorted({i["via"] for i in diterima.values()}))
        prodi_set = sorted({i["unit"] for i in diterima.values() if i["unit"]})

        # 3) abstrak kosong -> TIDAK dibuang, cuma layak_topik=False
        clean_abstract = reconstruct_abstract(work.get("abstract_inverted_index")) or ""

        id_penulis = "; ".join(
            ((a.get("author") or {}).get("id") or "").split("/")[-1] for a in authorships
        )
        source_info = (work.get("primary_location") or {}).get("source") or {}
        issn_list = source_info.get("issn") or []

        kept_data.append({
            "paper_id": paper_id, "judul": judul,
            "penulis": "; ".join(nama_list), "penulis_id": id_penulis,
            "tahun": work.get("publication_year"),
            "tgl_publikasi": work.get("publication_date"),
            "total_kutipan": work.get("cited_by_count", 0),
            "abstract": clean_abstract, "doi": work.get("doi"),
            "link_external": (work.get("primary_location") or {}).get("landing_page_url"),
            "jurnal": source_info.get("display_name"),
            "tipe_publikasi": work.get("type"),
            "tipe_sumber": source_info.get("type"),
            "issn_l": source_info.get("issn_l"),
            "issn_all": "; ".join(issn_list),
            "penerbit": source_info.get("publisher"),
            "volume": (work.get("biblio") or {}).get("volume"),
            "issue": (work.get("biblio") or {}).get("issue"),
            "dosen_cocok": dosen_cocok,
            "penulis_cocok": penulis_cocok,
            "cocok_via": cocok_via,
            "prodi": "; ".join(prodi_set),
            "n_prodi": len(prodi_set),
            "layak_topik": bool(clean_abstract),
            "sumber": "openalex",
            "scraped_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    df_clean = pd.DataFrame(kept_data)
    df_dropped = pd.DataFrame(dropped_data)

    def cnt(a):
        return int((df_dropped["alasan"] == a).sum()) if not df_dropped.empty else 0

    if not df_clean.empty:
        issn_kosong = df_clean["issn_all"].fillna("") == ""
        jurnal_kosong = df_clean["jurnal"].fillna("") == ""
        n_no_issn = int(issn_kosong.sum())
        n_no_issn_ada_nama = int((issn_kosong & ~jurnal_kosong).sum())
        n_no_issn_no_jurnal = int((issn_kosong & jurnal_kosong).sum())
        n_no_abstract = int((~df_clean["layak_topik"]).sum())
        n_multi_prodi = int((df_clean["n_prodi"] > 1).sum())
    else:
        n_no_issn = n_no_issn_ada_nama = n_no_issn_no_jurnal = 0
        n_no_abstract = n_multi_prodi = 0

    stats = {
        "total_raw": len(raw_results), "total_dropped": len(dropped_data),
        "dropped_retracted": cnt("retracted"),
        "dropped_retracted_title_only": cnt("retracted_title_only"),
        "dropped_no_active_lecturer": cnt("no_active_lecturer"),
        "dropped_satu_kata_bukan_petra": cnt("satu_kata_bukan_petra"),
        "total_kept": len(kept_data),
        "kept_tanpa_abstract": n_no_abstract,
        "kept_multi_prodi": n_multi_prodi,
        "cocok_nama_lengkap": n_via["nama_lengkap"],
        "cocok_alias": n_via["alias"],
        "cocok_satu_kata_petra": n_via["satu_kata"],
        "total_no_issn": n_no_issn,
        "no_issn_ada_nama_jurnal": n_no_issn_ada_nama,
        "no_issn_no_jurnal_sama_sekali": n_no_issn_no_jurnal,
    }
    return df_clean, df_dropped, stats


def write_extraction_log(stats, inst_id, year_from, log_dir=LOG_DIR):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pct_dropped = (stats["total_dropped"] / stats["total_raw"] * 100) if stats["total_raw"] else 0
    pct_no_issn = (stats["total_no_issn"] / stats["total_kept"] * 100) if stats["total_kept"] else 0
    lines = [
        "=" * 64, "LOG EKSTRAKSI DATA OPENALEX", "=" * 64,
        f"Waktu run          : {ts}",
        f"Institution ID     : {inst_id}",
        f"Filter tahun       : > {year_from}",
        "-" * 64,
        f"Total raw ditarik  : {stats['total_raw']}",
        f"Dibuang - retracted (field)             : {stats['dropped_retracted']}",
        f"Dibuang - retracted (judul saja)        : {stats['dropped_retracted_title_only']}",
        f"Dibuang - tanpa dosen aktif             : {stats['dropped_no_active_lecturer']}",
        f"Dibuang - nama 1 kata, bukan afil Petra : {stats['dropped_satu_kata_bukan_petra']}",
        f"Total dibuang      : {stats['total_dropped']} ({pct_dropped:.1f}%)",
        f"Total data bersih  : {stats['total_kept']}",
        f"  - tanpa abstrak (layak_topik=False) : {stats['kept_tanpa_abstract']}",
        f"  - paper multi-prodi                 : {stats['kept_multi_prodi']}",
        "-" * 64,
        "Kecocokan dosen (dihitung per dosen per paper):",
        f"  - nama lengkap        : {stats['cocok_nama_lengkap']}",
        f"  - alias               : {stats['cocok_alias']}",
        f"  - nama 1 kata + Petra : {stats['cocok_satu_kata_petra']}",
        "-" * 64,
        f"Tanpa ISSN         : {stats['total_no_issn']} ({pct_no_issn:.1f}%)",
        f"  - ada nama jurnal : {stats['no_issn_ada_nama_jurnal']}",
        f"  - tanpa jurnal    : {stats['no_issn_no_jurnal_sama_sekali']}",
        "=" * 64,
    ]
    log_text = "\n".join(lines)
    print("\n" + log_text + "\n")
    log_path = log_dir / f"extraction_log_{datetime.now().strftime('%Y%m%d_%H%M')}.txt"
    log_path.write_text(log_text, encoding="utf-8")
    print(f"Log tersimpan: {log_path}")
    return log_path


def save_dataframe(df, prefix="data_publikasi", output_dir=None):
    output_dir = Path(output_dir or OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = output_dir / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    df.to_csv(filename, index=False, encoding="utf-8")
    print(f"File tersimpan: {filename}")
    return filename


def main():
    ROR_ID, INST_ID, YEAR_FROM = "045e97x26", "I114202661", 2020

    resolved = get_openalex_id_from_ror(ROR_ID)
    if resolved:
        print(f"OpenAlex ID dari ROR: {resolved}")
        INST_ID = resolved

    if not ALIAS_CSV.exists():
        print(f"[!] {ALIAS_CSV} tidak ada -> jalan tanpa alias")
    matcher = DosenMatcher(DOSEN_CSV, ALIAS_CSV)

    raw = fetch_all_publications(INST_ID, year_from=YEAR_FROM)
    df, df_dropped, stats = transform_to_dataframe(raw, matcher)

    save_dataframe(df, prefix="data_publikasi_petra")
    if not df_dropped.empty:
        save_dataframe(df_dropped, prefix="dropped_records", output_dir=LOG_DIR)
    write_extraction_log(stats, INST_ID, YEAR_FROM)
    return df


if __name__ == "__main__":
    main()