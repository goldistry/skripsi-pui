"""
app/preprocessing/merge/merge_three_sources.py

Gabungkan 3 sumber publikasi Petra yang SUDAH bersih menjadi SATU korpus
(satu baris = satu paper):
  - Scopus   : data/publikasi/scopus/scopus_petra_only.csv
  - OpenAlex : data/publikasi/**/data_publikasi_petra_<timestamp>_plus_alias.csv (hasil fetch terbaru)
  - Garuda   : data/publikasi/garuda/garuda_petra_only_2.csv

Pengaman DOI: kalau DI DALAM SATU SUMBER satu DOI dipakai oleh beberapa paper yang
judulnya berbeda jauh (< DOI_SAME_TITLE_MIN), DOI itu dianggap BUKAN DOI artikel
(mis. DOI volume/prosiding yang tertangkap scraper) -> DOI dikosongkan untuk baris-baris
itu (mereka masih bisa tergabung lewat judul). Dicatat di data/review/doi_tidak_valid.csv.

Aturan deduplikasi (bertingkat):
  1. DOI sama (setelah dinormalisasi)                         -> digabung otomatis
  2. Judul sama (dinormalisasi, >= MIN_TITLE_LEN huruf) dan
     selisih tahun <= 1 (online-first vs terbit cetak)         -> digabung otomatis
  3. Judul MIRIP >= FUZZY_AUTO dan penulis tumpang tindih     -> digabung otomatis
     Judul mirip FUZZY_REVIEW..FUZZY_AUTO (atau mirip tapi penulis beda)
                                                               -> TIDAK digabung, masuk daftar review

Aturan isi kolom per paper (kalau ada di beberapa sumber):
  - Metadata (judul, jurnal, penerbit, volume, ...) : Scopus -> OpenAlex -> Garuda
  - Tahun                                           : Scopus -> OpenAlex -> Garuda (sesuai aturan tier)
  - Abstrak                                         : OpenAlex -> Scopus -> Garuda (yang pertama tidak kosong)
  - Penulis                                         : daftar lengkap (OpenAlex -> Scopus penulis_openalex -> Garuda)
  - ISSN                                            : GABUNGAN semua sumber (membantu lookup tier)
  - Dosen                                           : GABUNGAN semua sumber, prodi dihitung ulang dari Dosen.csv
  - Kutipan                                         : nilai terbesar antar sumber (bukan dasar Kriteria 1)
  - SINTA tier yang sudah ada                       : dibawa (Garuda dulu), sisanya diisi di tahap pengayaan tier
Kolom tier Scopus lama TIDAK dibawa: tier dihitung ulang seragam di tahap berikutnya.

Output:
  data/publikasi/final/corpus_gabungan.csv
  data/review/merge_kandidat_review.csv   (pasangan judul mirip yang TIDAK digabung otomatis)
  data/review/merge_gabungan_log.csv      (paper yang berasal dari >1 baris, beserta alasannya)
"""

import difflib
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── Konfigurasi ────────────────────────────────────────────────────────────
SCOPUS_CSV = None     # None = cari otomatis
OPENALEX_CSV = None
GARUDA_CSV = None

MIN_TITLE_LEN = 20        # judul (dinormalisasi) lebih pendek dari ini tidak dipakai utk cocok-judul
FUZZY_AUTO = 0.95         # >= ini + penulis tumpang tindih -> digabung otomatis
FUZZY_REVIEW = 0.85       # antara ini dan FUZZY_AUTO -> daftar review
AUTHOR_OVERLAP_MIN = 0.5
MIN_ABSTRACT_LETTERS = 50  # abstrak dianggap ada kalau huruf Latin/Han >= ini
DOI_SAME_TITLE_MIN = 0.6   # di dalam 1 sumber, DOI sama tapi judul semirip ini pun tidak -> DOI tak valid

SRC_META = ["scopus", "openalex", "garuda"]     # urutan untuk metadata & tahun
SRC_ABSTRACT = ["openalex", "scopus", "garuda"]


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
PUB_DIR = BASE_DIR / "data" / "publikasi"
OUT_DIR = PUB_DIR / "final"
REVIEW_DIR = BASE_DIR / "data" / "review"
DOSEN_CSV = BASE_DIR / "data" / "dosen" / "Dosen.csv"


# ── Cari file input ────────────────────────────────────────────────────────
def find_input(override, names=None, pattern=None, exclude=None):
    if override:
        p = Path(override)
        if not p.exists():
            raise SystemExit(f"File tidak ada: {p}")
        return p
    if names:
        for n in names:
            hits = sorted(PUB_DIR.rglob(n))
            if hits:
                return hits[-1]
    if pattern:
        hits = sorted(p for p in PUB_DIR.rglob(pattern) if not (exclude and exclude in p.name))
        if hits:
            return hits[-1]   # timestamp di nama -> urutan abjad = urutan waktu
    raise SystemExit(f"Tidak menemukan file input ({names or pattern}) di bawah {PUB_DIR}")


# ── Normalisasi ────────────────────────────────────────────────────────────
def blank(v) -> bool:
    return v is None or str(v).strip().lower() in ("", "nan", "none", "nat")


def norm_doi(x) -> str:
    if blank(x):
        return ""
    x = str(x).strip().lower()
    x = re.sub(r"^https?://(dx\.)?doi\.org/", "", x)
    x = re.sub(r"^doi:\s*", "", x)
    return x.strip()


def norm_title(x) -> str:
    if blank(x):
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(x).lower())).strip()


def year_of(x) -> str:
    m = re.search(r"(19|20)\d{2}", str(x))
    return m.group(0) if m else ""


def issn_set(*vals) -> list:
    out = []
    for v in vals:
        for t in re.findall(r"\d{4}-?\d{3}[\dxX]", str(v or "")):
            t = t.replace("-", "").upper()
            t = f"{t[:4]}-{t[4:]}"
            if t not in out:
                out.append(t)
    return out


def split_list(v) -> list:
    return [x.strip() for x in str(v or "").split(";") if x.strip() and x.strip().lower() != "nan"]


def author_tokens(s) -> set:
    return {w for w in re.split(r"[\s;,.\-]+", str(s or "").lower()) if len(w) > 2 and w.isalpha()}


def title_tokens(t) -> set:
    return {w for w in t.split() if len(w) > 2}


def letters(s) -> int:
    return len(re.findall(r"[A-Za-z一-鿿]", str(s or "")))


# ── Load ───────────────────────────────────────────────────────────────────
def load(path, src):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    df["_src"] = src
    return df


def full_authors(r) -> str:
    if r["_src"] == "scopus" and not blank(r.get("penulis_openalex", "")):
        return r["penulis_openalex"]
    return r.get("penulis", "")


# ── Union-Find ─────────────────────────────────────────────────────────────
class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    f_sc = find_input(SCOPUS_CSV, names=["scopus_petra_only.csv"])
    f_oa = find_input(OPENALEX_CSV, pattern="data_publikasi_petra_20*.csv", exclude="enriched")
    f_ga = find_input(GARUDA_CSV, names=["garuda_petra_only_2.csv", "garuda_petra_only.csv"])
    print("INPUT")
    print(f"  Scopus  : {f_sc}")
    print(f"  OpenAlex: {f_oa}")
    print(f"  Garuda  : {f_ga}\n")

    df = pd.concat([load(f_sc, "scopus"), load(f_oa, "openalex"), load(f_ga, "garuda")],
                   ignore_index=True, sort=False).fillna("")
    n = len(df)
    df["_doi"] = df["doi"].map(norm_doi)
    df["_title"] = df["judul"].map(norm_title)
    df["_year"] = df["tahun"].map(year_of)
    df["_authors"] = df.apply(full_authors, axis=1)
    df["_atok"] = df["_authors"].map(author_tokens)
    df["_ttok"] = df["_title"].map(title_tokens)
    print("Baris per sumber:", df["_src"].value_counts().to_dict())

    # Pengaman: DOI yang dipakai beberapa paper berbeda di dalam SATU sumber
    doi_invalid = []
    for (src, doi), g in df[df["_doi"] != ""].groupby(["_src", "_doi"]):
        titles = sorted({t for t in g["_title"] if t})
        if len(g) < 2 or len(titles) < 2:
            continue
        min_sim = min(difflib.SequenceMatcher(None, a, b).ratio()
                      for x, a in enumerate(titles) for b in titles[x + 1:])
        if min_sim < DOI_SAME_TITLE_MIN:
            for i in g.index:
                doi_invalid.append({"sumber": src, "doi": doi, "paper_id": df.at[i, "paper_id"],
                                    "judul": df.at[i, "judul"][:100], "n_paper_dgn_doi_ini": len(g)})
            df.loc[g.index, "_doi"] = ""
    if doi_invalid:
        print(f"[!] DOI dipakai beberapa paper berbeda dlm 1 sumber -> diabaikan: "
              f"{len({(d['sumber'], d['doi']) for d in doi_invalid})} DOI, {len(doi_invalid)} baris")

    uf = UF(n)
    how = defaultdict(set)   # akar sementara -> alasan (diisi ulang di akhir)
    reasons = []             # (i, j, alasan)

    # 1) DOI sama
    for _, idx in df[df["_doi"] != ""].groupby("_doi").groups.items():
        idx = list(idx)
        for j in idx[1:]:
            uf.union(idx[0], j)
            reasons.append((idx[0], j, "doi"))

    # 2) Judul sama + tahun selisih <= 1
    long_title = df["_title"].str.len() >= MIN_TITLE_LEN
    for _, g in df[long_title].groupby("_title"):
        rows = list(g.index)
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                i, j = rows[a], rows[b]
                yi, yj = df.at[i, "_year"], df.at[j, "_year"]
                if yi and yj and abs(int(yi) - int(yj)) > 1:
                    continue
                if uf.find(i) != uf.find(j):
                    uf.union(i, j)
                    reasons.append((i, j, "judul_sama"))

    # 3) Judul mirip (blok per tahun +-1, saring cepat pakai Jaccard kata judul)
    by_year = defaultdict(list)
    for i in df[long_title].index:
        if df.at[i, "_year"]:
            by_year[int(df.at[i, "_year"])].append(i)
    review = []
    for y in sorted(by_year):
        pool = by_year[y] + by_year.get(y + 1, [])
        own = set(by_year[y])
        for a in range(len(pool)):
            i = pool[a]
            if i not in own:
                continue
            ti = df.at[i, "_ttok"]
            for b in range(a + 1, len(pool)):
                j = pool[b]
                if uf.find(i) == uf.find(j):
                    continue
                tj = df.at[j, "_ttok"]
                if not ti or not tj or len(ti & tj) / len(ti | tj) < 0.5:
                    continue
                sim = difflib.SequenceMatcher(None, df.at[i, "_title"], df.at[j, "_title"]).ratio()
                if sim < FUZZY_REVIEW:
                    continue
                ai, aj = df.at[i, "_atok"], df.at[j, "_atok"]
                ov = len(ai & aj) / min(len(ai), len(aj)) if ai and aj else 0.0
                if sim >= FUZZY_AUTO and ov >= AUTHOR_OVERLAP_MIN:
                    uf.union(i, j)
                    reasons.append((i, j, f"judul_mirip({sim:.2f})"))
                else:
                    review.append({
                        "id_1": df.at[i, "paper_id"], "sumber_1": df.at[i, "_src"],
                        "id_2": df.at[j, "paper_id"], "sumber_2": df.at[j, "_src"],
                        "kemiripan_judul": round(sim, 3), "tumpang_tindih_penulis": round(ov, 2),
                        "tahun_1": df.at[i, "_year"], "tahun_2": df.at[j, "_year"],
                        "judul_1": df.at[i, "judul"][:90], "judul_2": df.at[j, "judul"][:90],
                        "penulis_1": df.at[i, "_authors"][:60], "penulis_2": df.at[j, "_authors"][:60],
                    })

    df["_cluster"] = [uf.find(i) for i in range(n)]
    for i, j, r in reasons:
        how[uf.find(i)].add(r.split("(")[0])

    # ── Konsolidasi per paper ─────────────────────────────────────────────
    dosen_ref = pd.read_csv(DOSEN_CSV)
    unit_of = {str(a).strip(): str(b).strip() for a, b in zip(dosen_ref["Nama"], dosen_ref["Unit"])}

    def first(recs, col, order):
        for s in order:
            for r in recs:
                if r["_src"] == s and not blank(r.get(col, "")):
                    return r[col], s
        return "", ""

    out, log_rows = [], []
    for cid, g in df.groupby("_cluster", sort=False):
        recs = g.to_dict("records")
        srcs = [s for s in SRC_META if any(r["_src"] == s for r in recs)]

        ids = {s: "; ".join(sorted({r["paper_id"] for r in recs if r["_src"] == s and r["paper_id"]}))
               for s in SRC_META}
        paper_id = next((ids[s].split("; ")[0] for s in SRC_META if ids[s]), "")

        tahun, tahun_src = first(recs, "_year", SRC_META)
        years = {r["_year"] for r in recs if r["_year"]}
        abstrak, abs_src = first(recs, "abstract", SRC_ABSTRACT)
        penulis = next((r["_authors"] for s in ["openalex", "scopus", "garuda"]
                        for r in recs if r["_src"] == s and not blank(r["_authors"])), "")

        dosen = sorted({d for r in recs for d in split_list(r.get("dosen_cocok", ""))})
        prodi = sorted({unit_of[d] for d in dosen if d in unit_of})
        if not prodi:   # fallback kalau nama dosen tak dikenali
            prodi = sorted({p for r in recs for p in split_list(r.get("prodi", ""))})

        issns = issn_set(*[r.get("issn_l", "") for r in recs], *[r.get("issn_all", "") for r in recs])
        issn_l, _ = first(recs, "issn_l", ["openalex", "scopus", "garuda"])
        sinta, sinta_src = first(recs, "sinta_tier_historis", ["garuda", "openalex", "scopus"])
        kutipan = max([int(float(r["total_kutipan"])) for r in recs
                       if re.fullmatch(r"\d+(\.0+)?", str(r.get("total_kutipan", "")).strip())] or [0])

        row = {
            "paper_id": paper_id,
            "id_scopus": ids["scopus"], "id_openalex": ids["openalex"], "id_garuda": ids["garuda"],
            "sumber": "+".join(srcs), "n_sumber": len(srcs),
            "judul": first(recs, "judul", SRC_META)[0],
            "penulis": penulis,
            "tahun": tahun, "tahun_sumber": tahun_src,
            "tahun_konflik": "; ".join(sorted(years)) if len(years) > 1 else "",
            "tgl_publikasi": first(recs, "tgl_publikasi", SRC_META)[0],
            "doi": next((r["_doi"] for s in SRC_META for r in recs if r["_src"] == s and r["_doi"]), ""),
            "doi_diabaikan": "; ".join(sorted({norm_doi(r.get("doi", "")) for r in recs
                                               if norm_doi(r.get("doi", "")) and not r["_doi"]})),
            "jurnal": first(recs, "jurnal", SRC_META)[0],
            "issn_l": issn_l or (issns[0] if issns else ""),
            "issn_all": "; ".join(issns),
            "penerbit": first(recs, "penerbit", SRC_META)[0],
            "volume": first(recs, "volume", SRC_META)[0],
            "issue": first(recs, "issue", SRC_META)[0],
            "tipe_publikasi": first(recs, "tipe_publikasi", SRC_META)[0],
            "tipe_sumber": first(recs, "tipe_sumber", SRC_META)[0],
            "abstract": abstrak, "abstract_sumber": abs_src,
            "layak_topik": letters(abstrak) >= MIN_ABSTRACT_LETTERS,
            "total_kutipan": kutipan,
            "dosen_cocok": "; ".join(dosen),
            "penulis_cocok": "; ".join(sorted({p for r in recs for p in split_list(r.get("penulis_cocok", ""))})),
            "cocok_via": "; ".join(sorted({p for r in recs for p in split_list(r.get("cocok_via", ""))})),
            "prodi": "; ".join(prodi), "n_prodi": len(prodi),
            "sinta_tier_historis": sinta, "sinta_sumber": sinta_src,
            "afiliasi_garuda": first(recs, "afiliasi_garuda", ["garuda"])[0],
            "link_external": first(recs, "link_external", SRC_META)[0],
            "merge_via": "; ".join(sorted(how.get(cid, set()))),
        }
        out.append(row)
        if len(recs) > 1:
            # Pengaman: kalau judul antar baris yang digabung sangat berbeda, kemungkinan DOI salah
            titles = sorted({r["_title"] for r in recs if r["_title"]})
            min_sim = min((difflib.SequenceMatcher(None, a, b).ratio()
                           for x, a in enumerate(titles) for b in titles[x + 1:]), default=1.0)
            log_rows.append({"paper_id": paper_id, "n_baris": len(recs), "sumber": row["sumber"],
                             "merge_via": row["merge_via"], "tahun_konflik": row["tahun_konflik"],
                             "judul_min_mirip": round(min_sim, 2),
                             "judul_judul": " || ".join(t[:80] for t in titles),
                             "judul": row["judul"][:100]})

    res = pd.DataFrame(out)

    # ── Simpan ────────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "corpus_gabungan.csv"
    res.to_csv(out_csv, index=False, encoding="utf-8")
    log_df = pd.DataFrame(log_rows)
    if not log_df.empty:
        log_df = log_df.sort_values("judul_min_mirip")
    log_df.to_csv(REVIEW_DIR / "merge_gabungan_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(review).to_csv(REVIEW_DIR / "merge_kandidat_review.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(doi_invalid).to_csv(REVIEW_DIR / "doi_tidak_valid.csv", index=False, encoding="utf-8-sig")

    # ── Ringkasan ─────────────────────────────────────────────────────────
    def abs_ok(frame):
        return int((frame["abstract"].map(letters) >= MIN_ABSTRACT_LETTERS).sum())

    print("\n" + "=" * 64)
    print(f"RINGKASAN MERGE  ({datetime.now():%Y-%m-%d %H:%M})")
    print("=" * 64)
    print(f"Total baris masuk          : {n}")
    print(f"Total paper unik (keluar)  : {len(res)}")
    print(f"  digabung via DOI         : {sum(1 for r in reasons if r[2] == 'doi')} pasangan")
    print(f"  digabung via judul sama  : {sum(1 for r in reasons if r[2] == 'judul_sama')} pasangan")
    print(f"  digabung via judul mirip : {sum(1 for r in reasons if r[2].startswith('judul_mirip'))} pasangan")
    print(f"  kandidat review (tak digabung): {len(review)} pasangan")
    print("\nKombinasi sumber:")
    print(res["sumber"].value_counts().to_string())
    print("\nAbstrak ada:")
    for s in SRC_META:
        sub = df[df["_src"] == s]
        print(f"  {s:9s}: {abs_ok(sub)}/{len(sub)}")
    print(f"  GABUNGAN : {int(res['layak_topik'].sum())}/{len(res)}  (layak_topik=True)")
    print(f"\nTahun beda antar sumber (pakai tahun Scopus): {int((res['tahun_konflik'] != '').sum())}")
    if not log_df.empty:
        curiga = log_df[log_df["judul_min_mirip"] < 0.6]
        print(f"Gabungan dgn judul sangat berbeda (<0.6, cek DOI): {len(curiga)}  "
              f"-> baris teratas merge_gabungan_log.csv")
    print(f"Paper tanpa dosen teridentifikasi         : {int((res['dosen_cocok'] == '').sum())}")
    print(f"SINTA tier sudah terisi                   : {int((res['sinta_tier_historis'] != '').sum())}")
    print(f"\nOutput : {out_csv}")
    print(f"Log    : {REVIEW_DIR / 'merge_gabungan_log.csv'}")
    print(f"Review : {REVIEW_DIR / 'merge_kandidat_review.csv'}")


if __name__ == "__main__":
    main()