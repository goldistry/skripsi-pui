"""
app/preprocessing/merge/audit_sinta_lookup.py

Audit hasil lookup SINTA (A4 naik 983 -> 1233): apakah jurnal yang 'ketemu' benar jurnal yang sama?
Tidak mengubah data/cache. Taruh di folder yang sama dengan enrich_tier_corpus.py.

Output:
  data/review/audit_sinta_pasangan.csv   -> 1 baris per pasangan (jurnal di data, jurnal SINTA); isi kolom benar: y/n
  data/review/audit_sinta_konsistensi.csv -> 7 sampel Garuda yg tier-nya beda + nama jurnal SINTA yang dipakai
"""

import json
import re
from difflib import SequenceMatcher

import pandas as pd

from enrich_tier_corpus import BASE_DIR, SINTA_CACHE, issns_of, norm_nama_jurnal

TIER_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_gabungan_tier.csv"
KONS_CSV = BASE_DIR / "data" / "review" / "sinta_konsistensi_garuda.csv"
OUT_PAIR = BASE_DIR / "data" / "review" / "audit_sinta_pasangan.csv"
OUT_KONS = BASE_DIR / "data" / "review" / "audit_sinta_konsistensi.csv"


def mirip(a, b):
    return round(SequenceMatcher(None, norm_nama_jurnal(a, False), norm_nama_jurnal(b, False)).ratio(), 2)


def cache_key(jurnal, issns):
    return re.sub(r"\s+", " ", str(jurnal).lower().strip()) + "|" + ",".join(sorted(issns))


def main():
    df = pd.read_csv(TIER_CSV, dtype=str, keep_default_na=False)
    cache = json.loads(SINTA_CACHE.read_text(encoding="utf-8"))

    lk = df[df["sinta_sumber"] == "sinta_lookup"].copy()
    m = lk["sinta_catatan"].str.extract(r"^cocok: (?P<nama_sinta>.*) \[(?P<via>[^\]]*)\]$")
    lk = lk.join(m)
    lk["jalur"] = lk["via"].fillna("").str.split(":").str[0].replace("", "tak ketemu")
    lk["akred"] = lk["sinta_tier_historis"].str.upper().str.match(r"^S[1-6]$")

    print("=" * 70)
    print("1) BARIS LOOKUP PER JALUR KUERI")
    print("=" * 70)
    print(pd.crosstab(lk["jalur"], lk["akred"].map({True: "S1-S6", False: "Unranked"}), margins=True).to_string())

    ok = lk[lk["jalur"] != "tak ketemu"]
    pair = (ok.groupby(["jurnal", "nama_sinta", "via"])
              .agg(n_paper=("paper_id", "size"), n_s1_s6=("akred", "sum"),
                   tier_contoh=("sinta_tier_historis", lambda s: ", ".join(sorted(set(s)))),
                   issn_data=("issn_all", "first") if "issn_all" in ok.columns else ("jurnal", "size"))
              .reset_index())
    pair["issn_sinta"] = pair.apply(
        lambda r: ", ".join(cache.get(cache_key(r["jurnal"], issns_of(ok[ok["jurnal"] == r["jurnal"]].iloc[0])), {})
                            .get("issn", [])), axis=1)
    pair["kemiripan_nama"] = pair.apply(lambda r: mirip(r["jurnal"], r["nama_sinta"]), axis=1)
    pair = pair.sort_values(["kemiripan_nama", "n_s1_s6"], ascending=[True, False])
    pair["benar"] = ""

    print("\n" + "=" * 70)
    print("2) PASANGAN JURNAL (data -> SINTA)")
    print("=" * 70)
    print(f"Pasangan unik: {len(pair)} | paper terakreditasi di dalamnya: {int(pair['n_s1_s6'].sum())}")
    for batas in [0.5, 0.7, 0.9]:
        sub = pair[pair["kemiripan_nama"] < batas]
        print(f"  kemiripan nama < {batas}: {len(sub)} pasangan, {int(sub['n_s1_s6'].sum())} paper S1-S6")
    print("\n20 pasangan dengan nama paling TIDAK mirip:")
    for _, r in pair.head(20).iterrows():
        print(f"  [{r['kemiripan_nama']:.2f}] {r['jurnal'][:45]:45s} -> {r['nama_sinta'][:45]:45s} "
              f"| {r['via'][:20]:20s} | S1-6: {r['n_s1_s6']}")
    OUT_PAIR.parent.mkdir(parents=True, exist_ok=True)
    pair.to_csv(OUT_PAIR, index=False, encoding="utf-8-sig")
    print(f"\nSemua pasangan: {OUT_PAIR}")

    # 3) 7 sampel Garuda yang tier-nya beda
    if KONS_CSV.exists():
        kons = pd.read_csv(KONS_CSV, dtype=str, keep_default_na=False)
        beda = kons[kons["sama"].str.lower() != "true"].copy()
        info = df.set_index("paper_id")
        rows = []
        for _, r in beda.iterrows():
            src = info.loc[r["paper_id"]] if r["paper_id"] in info.index else None
            if isinstance(src, pd.DataFrame):
                src = src.iloc[0]
            hasil = cache.get(cache_key(r["jurnal"], issns_of(src) if src is not None else []), {})
            rows.append({**r.to_dict(), "nama_sinta": hasil.get("nama", ""), "via": hasil.get("via", ""),
                         "issn_sinta": ", ".join(hasil.get("issn", [])),
                         "issn_data": src.get("issn_all", "") if src is not None else ""})
        out = pd.DataFrame(rows)
        print("\n" + "=" * 70)
        print("3) SAMPEL GARUDA YANG TIER-NYA BEDA")
        print("=" * 70)
        for _, r in out.iterrows():
            print(f"  {r['jurnal'][:40]:40s} ({r['tahun']}) Garuda {r['tier_garuda']} vs lookup {r['tier_lookup']}"
                  f"\n     -> SINTA: {r['nama_sinta'][:50]} | via {r['via']} | ISSN SINTA {r['issn_sinta']}"
                  f" | ISSN data {r['issn_data']}")
        out.to_csv(OUT_KONS, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()