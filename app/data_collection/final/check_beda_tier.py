"""
cek_tier_beda.py

Untuk paper yang beririsan tapi tier Scopus-nya BEDA antara:
  A = data_publikasi_petra_enriched_scopus_sinta.csv  (enrich pakai issn_l + tahun OpenAlex)
  B = data_publikasi_merged.csv                        (fetch Scopus pakai prism:issn + PUBYEAR)

Cek: tahunnya beda ga? ISSN-nya beda ga? bidang/rata-rata beda ga?
Tidak mengubah data. Simpan hasil ke data/logs/.
"""

import re
import pandas as pd
from pathlib import Path
from datetime import datetime


def find_base_dir(start: Path) -> Path:
    for p in [start] + list(start.parents):
        if (p / "data" / "publikasi").is_dir():
            return p
    return start.parents[3] if len(start.parents) >= 4 else start


BASE_DIR   = find_base_dir(Path(__file__).resolve())
F_OPENALEX = BASE_DIR / "data" / "publikasi" / "data_publikasi_petra_enriched_scopus_sinta.csv"
F_MERGED   = BASE_DIR / "data" / "publikasi" / "draft" / "data_publikasi_merged.csv"
LOG_DIR    = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCOPUS_Q = {"Q1", "Q2", "Q3", "Q4"}


def norm_doi(x):
    if not isinstance(x, str):
        return ""
    x = x.strip().lower()
    if not x or x in ("nan", "none"):
        return ""
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", x).strip()


def norm_title(x):
    if not isinstance(x, str):
        return ""
    x = re.sub(r"[^a-z0-9]+", " ", x.lower())
    return re.sub(r"\s+", " ", x).strip()


def clean_year(x):
    """Ambil 4 digit tahun sebagai string, dari 'tahun' atau apa pun."""
    if x is None:
        return ""
    s = str(x)
    m = re.search(r"(19|20)\d{2}", s)
    return m.group(0) if m else ""


def issn_used_a(row):
    """ISSN yg dipakai kode enrich A: issn_l, split ',', buang '-'."""
    v = str(row.get("issn_l", "") or "")
    v = v.split(",")[0]
    if v.startswith("['"):
        v = v.strip("[]'\"").split("',")[0]
    return v.replace("-", "").strip()


def issn_used_b(row):
    """ISSN yg dipakai kode fetch B: issn_all (gabungan ';'), split ';', buang '-'."""
    v = str(row.get("issn_all", "") or "")
    return v.split(";")[0].replace("-", "").strip()


def load(path, label):
    if not path.exists():
        raise FileNotFoundError(f"[{label}] tidak ketemu: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["_doi"] = df.get("doi", "").map(norm_doi)
    df["_title"] = df.get("judul", "").map(norm_title)
    print(f"[{label}] {path.name}: {len(df)} baris")
    return df


def build_index(m):
    doi_to, title_to = {}, {}
    for j, r in m.iterrows():
        if r["_doi"]:
            doi_to.setdefault(r["_doi"], j)
        if r["_title"]:
            title_to.setdefault(r["_title"], j)
    return doi_to, title_to


def main():
    print(f"BASE_DIR: {BASE_DIR}\n")
    o = load(F_OPENALEX, "A/OpenAlex")
    m = load(F_MERGED, "B/Merged")
    doi_to, title_to = build_index(m)

    rows = []
    for i, ra in o.iterrows():
        j, how = None, None
        if ra["_doi"] and ra["_doi"] in doi_to:
            j, how = doi_to[ra["_doi"]], "doi"
        elif ra["_title"] and ra["_title"] in title_to:
            j, how = title_to[ra["_title"]], "judul"
        if j is None:
            continue

        rb = m.loc[j]
        qa = str(ra.get("scopus_tier_akhir", "")).strip()
        qb = str(rb.get("scopus_tier_akhir", "")).strip()

        # hanya yang dua"nya punya quartile & beda
        if qa in SCOPUS_Q and qb in SCOPUS_Q and qa != qb:
            th_a, th_b = clean_year(ra.get("tahun")), clean_year(rb.get("tahun"))
            iss_a, iss_b = issn_used_a(ra), issn_used_b(rb)
            rows.append({
                "judul": ra.get("judul", "")[:80],
                "doi": ra["_doi"],
                "match_via": how,
                "scopus_A": qa, "scopus_B": qb,
                "tahun_A": th_a, "tahun_B": th_b,
                "tahun_beda": "YA" if th_a != th_b else "-",
                "issn_A": iss_a, "issn_B": iss_b,
                "issn_beda": "YA" if iss_a != iss_b else "-",
                "rata_A": ra.get("scopus_rata_rata_q", ""),
                "rata_B": rb.get("scopus_rata_rata_q", ""),
                "detail_A": ra.get("scopus_detail_bidang", ""),
                "detail_B": rb.get("scopus_detail_bidang", ""),
            })

    if not rows:
        print("Tidak ada paper beririsan dengan tier Scopus berbeda.")
        return

    df = pd.DataFrame(rows)

    # cetak rapi
    print("\n" + "=" * 90)
    print(f"PAPER TIER SCOPUS BEDA (beririsan): {len(df)}")
    print("=" * 90)
    for _, r in df.iterrows():
        print(f"\n• {r['judul']}")
        print(f"  DOI: {r['doi']}  (match via {r['match_via']})")
        print(f"  Tier   : A={r['scopus_A']}  vs  B={r['scopus_B']}")
        print(f"  Tahun  : A={r['tahun_A']}  vs  B={r['tahun_B']}   [beda: {r['tahun_beda']}]")
        print(f"  ISSN   : A={r['issn_A']}  vs  B={r['issn_B']}   [beda: {r['issn_beda']}]")
        print(f"  RataQ  : A={r['rata_A']}  vs  B={r['rata_B']}")
        print(f"  Bidang A: {r['detail_A']}")
        print(f"  Bidang B: {r['detail_B']}")

    # ringkasan penyebab
    n = len(df)
    n_th = int((df["tahun_beda"] == "YA").sum())
    n_is = int((df["issn_beda"] == "YA").sum())
    n_both = int(((df["tahun_beda"] == "YA") & (df["issn_beda"] == "YA")).sum())
    n_none = int(((df["tahun_beda"] == "-") & (df["issn_beda"] == "-")).sum())
    print("\n" + "=" * 90)
    print("RINGKAS PENYEBAB")
    print("=" * 90)
    print(f"Total tier beda            : {n}")
    print(f"  - tahun beda             : {n_th}")
    print(f"  - ISSN beda              : {n_is}")
    print(f"  - tahun DAN ISSN beda    : {n_both}")
    print(f"  - tahun & ISSN SAMA      : {n_none}  <- kalau ini banyak, penyebabnya bukan input")
    print("    (kemungkinan update CiteScore antar tanggal run, atau beda urutan bidang)")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out = LOG_DIR / f"cek_tier_beda_{ts}.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"\nTersimpan: {out}")


if __name__ == "__main__":
    main()