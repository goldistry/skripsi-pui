"""
compare_sources.py

Bandingkan dua sumber corpus publikasi Petra untuk memutuskan:
pilih salah satu, atau gabung keduanya.

  A) data/publikasi/data_publikasi_petra_enriched_scopus_sinta.csv   (murni OpenAlex)
  B) data/publikasi/draft/data_publikasi_merged.csv                  (Scopus + Garuda, sudah filter Petra)

Yang dihitung:
  - jumlah baris, DOI, abstrak kosong/ada
  - distribusi tier Scopus (Q1..Q4/Unranked) + hitung Q1/Q2 (Panduan A6)
  - distribusi tier SINTA (S1..S6/Unranked) + hitung terakreditasi S1-S6 (Panduan A4)
  - IRISAN antar file (by DOI, lalu by judul untuk yg tak ada DOI)
  - khusus-A, khusus-B, dan union (kalau digabung)
  - "gain" tier kalau digabung (berapa Q1/Q2 & SINTA tambahan dari tiap sumber)
  - konsistensi tier Scopus utk paper yg beririsan (sanity check)

TIDAK mengubah file sumber. Output ditulis ke data/logs/.
"""

import re
import pandas as pd
from pathlib import Path
from datetime import datetime


# ─────────────────────────────────────────────
# BASE DIR (pathlib, naik cari folder data/publikasi)
# ─────────────────────────────────────────────
def find_base_dir(start: Path) -> Path:
    for p in [start] + list(start.parents):
        if (p / "data" / "publikasi").is_dir():
            return p
    # fallback ala fetch_openalex.py -- sesuaikan angka kalau perlu
    return start.parents[3] if len(start.parents) >= 4 else start


BASE_DIR = find_base_dir(Path(__file__).resolve())
F_OPENALEX = BASE_DIR / "data" / "publikasi" / "data_publikasi_petra_enriched_scopus_sinta.csv"
F_MERGED   = BASE_DIR / "data" / "publikasi" / "draft" / "data_publikasi_merged.csv"
LOG_DIR    = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCOPUS_Q  = {"Q1", "Q2", "Q3", "Q4"}
SINTA_ACC = {"S1", "S2", "S3", "S4", "S5", "S6"}


# ─────────────────────────────────────────────
# NORMALISASI
# ─────────────────────────────────────────────
def norm_doi(x):
    if not isinstance(x, str):
        return ""
    x = x.strip().lower()
    if not x or x in ("nan", "none"):
        return ""
    x = re.sub(r"^https?://(dx\.)?doi\.org/", "", x)
    return x.strip()


def norm_title(x):
    if not isinstance(x, str):
        return ""
    x = x.lower()
    x = re.sub(r"[^a-z0-9]+", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def is_empty_abstract(x):
    return not (isinstance(x, str) and x.strip())


def norm_tier(x):
    if not isinstance(x, str):
        return "(kosong)"
    x = x.strip()
    return x if x else "(kosong)"


def load(path, label):
    if not path.exists():
        raise FileNotFoundError(f"[{label}] tidak ketemu: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["_doi"] = df.get("doi", "").map(norm_doi)
    df["_title"] = df.get("judul", "").map(norm_title)
    df["_abstract_kosong"] = df.get("abstract", "").map(is_empty_abstract)
    df["_scopus"] = df.get("scopus_tier_akhir", "").map(norm_tier)
    df["_sinta"] = df.get("sinta_tier_historis", "").map(norm_tier)
    df["_key"] = df.apply(lambda r: r["_doi"] if r["_doi"] else ("T:" + r["_title"]), axis=1)
    print(f"[{label}] {path.name}: {len(df)} baris")
    return df


# ─────────────────────────────────────────────
# PROFIL SATU FILE
# ─────────────────────────────────────────────
def profile(df, label, lines):
    n = len(df)
    ada_doi = int((df["_doi"] != "").sum())
    ab_kosong = int(df["_abstract_kosong"].sum())
    ab_ada = n - ab_kosong

    sc = df["_scopus"].value_counts()
    q1q2 = int(df["_scopus"].isin({"Q1", "Q2"}).sum())
    q_any = int(df["_scopus"].isin(SCOPUS_Q).sum())

    si = df["_sinta"].value_counts()
    sinta_acc = int(df["_sinta"].isin(SINTA_ACC).sum())

    lines += [
        "=" * 64, f"PROFIL: {label}", "=" * 64,
        f"Total baris          : {n}",
        f"Punya DOI            : {ada_doi} ({ada_doi/n*100:.1f}%)",
        f"Abstrak ADA          : {ab_ada} ({ab_ada/n*100:.1f}%)",
        f"Abstrak KOSONG       : {ab_kosong} ({ab_kosong/n*100:.1f}%)",
        "-" * 64,
        "Tier Scopus (scopus_tier_akhir):",
    ]
    for k, v in sc.items():
        lines.append(f"    {k:<12}: {v}")
    lines += [
        f"  -> Q1+Q2 (Panduan A6): {q1q2} ({q1q2/n*100:.1f}%)",
        f"  -> ada quartile Q1-Q4: {q_any} ({q_any/n*100:.1f}%)",
        "-" * 64,
        "Tier SINTA (sinta_tier_historis):",
    ]
    for k, v in si.items():
        lines.append(f"    {k:<12}: {v}")
    lines += [
        f"  -> terakreditasi S1-S6 (Panduan A4): {sinta_acc} ({sinta_acc/n*100:.1f}%)",
    ]

    # breakdown sumber kalau ada (khusus file merged)
    if "sumber" in df.columns:
        lines.append("-" * 64)
        lines.append("Breakdown kolom 'sumber':")
        for k, v in df["sumber"].value_counts().items():
            lines.append(f"    {k:<16}: {v}")
    lines.append("")
    return {"n": n, "q1q2": q1q2, "q_any": q_any, "sinta_acc": sinta_acc,
            "ab_ada": ab_ada, "ab_kosong": ab_kosong}


# ─────────────────────────────────────────────
# IRISAN (matching DOI dulu, lalu judul)
# ─────────────────────────────────────────────
def match(o, m):
    doi_to_m, title_to_m = {}, {}
    for j, r in m.iterrows():
        if r["_doi"]:
            doi_to_m.setdefault(r["_doi"], j)
        if r["_title"]:
            title_to_m.setdefault(r["_title"], j)

    pairs, matched_m = [], set()
    for i, r in o.iterrows():
        j, how = None, None
        if r["_doi"] and r["_doi"] in doi_to_m:
            j, how = doi_to_m[r["_doi"]], "doi"
        elif r["_title"] and r["_title"] in title_to_m:
            j, how = title_to_m[r["_title"]], "judul"
        if j is not None:
            pairs.append((i, j, how))
            matched_m.add(j)
    return pairs, matched_m


def main():
    print(f"BASE_DIR terdeteksi: {BASE_DIR}\n")
    o = load(F_OPENALEX, "OpenAlex")
    m = load(F_MERGED, "Merged")
    print()

    lines = []
    lines.append(f"LAPORAN BANDING SUMBER  ({datetime.now():%Y-%m-%d %H:%M})")
    lines.append(f"A = OpenAlex : {F_OPENALEX.name}")
    lines.append(f"B = Merged   : {F_MERGED.name}")
    lines.append("")

    stat_o = profile(o, "A) OpenAlex murni", lines)
    stat_m = profile(m, "B) Scopus + Garuda (merged)", lines)

    # --- irisan ---
    pairs, matched_m = match(o, m)
    matched_o = {i for i, _, _ in pairs}
    by_doi = sum(1 for _, _, h in pairs if h == "doi")
    by_title = sum(1 for _, _, h in pairs if h == "judul")

    n_o, n_m = len(o), len(m)
    uniq_o = n_o - len(matched_o)
    uniq_m = n_m - len(matched_m)
    union = len(matched_m) + uniq_o + uniq_m  # tiap paper irisan dihitung 1x

    lines += [
        "=" * 64, "IRISAN ANTAR FILE", "=" * 64,
        f"Baris A (OpenAlex)              : {n_o}",
        f"Baris B (Merged)               : {n_m}",
        f"Beririsan (A cocok ke B)        : {len(matched_o)} baris A  /  {len(matched_m)} baris B",
        f"    - via DOI                  : {by_doi}",
        f"    - via judul (tanpa DOI)    : {by_title}",
        f"Khusus A saja (tak ada di B)    : {uniq_o}",
        f"Khusus B saja (tak ada di A)    : {uniq_m}",
        f"UNION (kalau digabung, unik)    : {union}",
        "",
        "Catatan: selisih 'baris A cocok' vs 'baris B cocok' bisa terjadi kalau",
        "ada judul/DOI duplikat dalam satu file. Cek CSV output kalau angkanya beda jauh.",
        "",
    ]

    # --- apa yg 'digain' kalau gabung ---
    o_uniq_df = o.loc[list(set(o.index) - matched_o)]
    m_uniq_df = m.loc[list(set(m.index) - matched_m)]

    def tier_gain(df):
        return (int(df["_scopus"].isin({"Q1", "Q2"}).sum()),
                int(df["_scopus"].isin(SCOPUS_Q).sum()),
                int(df["_sinta"].isin(SINTA_ACC).sum()))

    gq12_o, gqa_o, gsi_o = tier_gain(o_uniq_df)
    gq12_m, gqa_m, gsi_m = tier_gain(m_uniq_df)

    lines += [
        "=" * 64, "NILAI TAMBAH KALAU DIGABUNG (fokus Kriteria 1: tier jurnal)", "=" * 64,
        "Yang HANYA ada di A (hilang kalau pilih B saja):",
        f"    Q1+Q2: {gq12_o} | ada quartile: {gqa_o} | SINTA S1-S6: {gsi_o}",
        "Yang HANYA ada di B (hilang kalau pilih A saja):",
        f"    Q1+Q2: {gq12_m} | ada quartile: {gqa_m} | SINTA S1-S6: {gsi_m}",
        "",
        "Interpretasi:",
        "  - B unik biasanya = publikasi lokal (Garuda) yg ber-SINTA tapi tak ber-DOI/tak di OpenAlex.",
        "  - A unik biasanya = publikasi ber-DOI internasional yg tak tertangkap Scopus-mu.",
        "  - Kalau gsi_m (SINTA tambahan dari B) besar, itu alasan kuat GABUNG (Panduan A4 pakai SINTA).",
        "",
    ]

    # --- konsistensi tier scopus utk paper beririsan ---
    setuju = beda = 0
    beda_rows = []
    for i, j, _ in pairs:
        ta, tb = o.at[i, "_scopus"], m.at[j, "_scopus"]
        if ta in SCOPUS_Q and tb in SCOPUS_Q:
            if ta == tb:
                setuju += 1
            else:
                beda += 1
                beda_rows.append({"judul": o.at[i, "judul"][:70],
                                  "scopus_A": ta, "scopus_B": tb,
                                  "doi": o.at[i, "_doi"]})
    lines += [
        "=" * 64, "SANITY CHECK: konsistensi tier Scopus di paper beririsan", "=" * 64,
        f"Keduanya punya quartile & SAMA : {setuju}",
        f"Keduanya punya quartile & BEDA : {beda}",
    ]
    if beda_rows:
        lines.append("Contoh beda (maks 15):")
        for r in beda_rows[:15]:
            lines.append(f"    {r['scopus_A']} vs {r['scopus_B']}  | {r['judul']}")
    lines.append("")

    # --- ringkas keputusan ---
    lines += [
        "=" * 64, "RINGKAS (bahan keputusan)", "=" * 64,
        f"{'':22}{'A(OpenAlex)':>14}{'B(Merged)':>14}{'UNION':>10}",
        f"{'Total paper':22}{stat_o['n']:>14}{stat_m['n']:>14}{union:>10}",
        f"{'Abstrak ada':22}{stat_o['ab_ada']:>14}{stat_m['ab_ada']:>14}{'-':>10}",
        f"{'Q1+Q2':22}{stat_o['q1q2']:>14}{stat_m['q1q2']:>14}{stat_o['q1q2']+gq12_m:>10}",
        f"{'ada quartile Q1-4':22}{stat_o['q_any']:>14}{stat_m['q_any']:>14}{stat_o['q_any']+gqa_m:>10}",
        f"{'SINTA S1-S6':22}{stat_o['sinta_acc']:>14}{stat_m['sinta_acc']:>14}{stat_o['sinta_acc']+gsi_m:>10}",
        "",
        "(Kolom UNION = A + yang unik dari B; angka sitasi sengaja tak jadi patokan",
        " karena Panduan PUI menilai academic excellence dari indeksasi jurnal.)",
        "=" * 64,
    ]

    report = "\n".join(lines)
    print("\n" + report + "\n")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    (LOG_DIR / f"compare_sources_{ts}.txt").write_text(report, encoding="utf-8")
    o_uniq_df.drop(columns=[c for c in o_uniq_df.columns if c.startswith("_")]) \
        .to_csv(LOG_DIR / f"khusus_openalex_{ts}.csv", index=False, encoding="utf-8")
    m_uniq_df.drop(columns=[c for c in m_uniq_df.columns if c.startswith("_")]) \
        .to_csv(LOG_DIR / f"khusus_merged_{ts}.csv", index=False, encoding="utf-8")
    # irisan
    iris = pd.DataFrame([{
        "judul": o.at[i, "judul"],
        "doi": o.at[i, "_doi"],
        "match_via": h,
        "scopus_A": o.at[i, "_scopus"], "scopus_B": m.at[j, "_scopus"],
        "sinta_A": o.at[i, "_sinta"], "sinta_B": m.at[j, "_sinta"],
    } for i, j, h in pairs])
    iris.to_csv(LOG_DIR / f"irisan_{ts}.csv", index=False, encoding="utf-8")
    print(f"Tersimpan di {LOG_DIR}:")
    print(f"  compare_sources_{ts}.txt / irisan_{ts}.csv / khusus_openalex_{ts}.csv / khusus_merged_{ts}.csv")


if __name__ == "__main__":
    main()