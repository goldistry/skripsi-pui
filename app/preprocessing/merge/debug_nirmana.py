"""
app/preprocessing/merge/debug_nirmana.py

Kenapa 9 paper 'Nirmana' masih RAGU? Tampilkan ISSN tebakan Garuda, jurnal SINTA hasil lookup
(nama + ISSN), dan isi daftar jurnal Petra untuk Nirmana. Tidak mengubah data/cache.
"""

import re

import pandas as pd

from enrich_tier_corpus import SINTA_CACHE, issns_of, load_cache, lookup_cached
from fix_sinta_garuda import TIER_CSV, nama_utama_cocok, petra_issn_set


def main():
    df = pd.read_csv(TIER_CSV, dtype=str, keep_default_na=False)
    p_issn = petra_issn_set()
    print("Daftar Petra yang namanya memuat 'nirmana':")
    for i, n in p_issn.items():
        if "nirmana" in n.lower():
            print(f"   {i} -> {n}")
    print(f"(total ISSN di daftar Petra: {len(p_issn)})\n")

    cache = load_cache(SINTA_CACHE)
    sub = df[df["jurnal"].str.contains("nirmana", case=False) & (df["sinta_sumber"] == "garuda")]
    print(f"Baris Garuda ber-nama Nirmana: {len(sub)}")
    for (jr, iss, pen), g in sub.groupby(["jurnal", "issn_all", "penerbit"]):
        hasil, _ = lookup_cached(g.iloc[0], cache)
        print(f"\n[{len(g)}] jurnal='{jr}' | ISSN baris='{iss}' | penerbit='{pen}'")
        print(f"     tier lama: {sorted(set(g['sinta_tier_historis']))}")
        if hasil:
            h_issn = hasil.get("issn", [])
            print(f"     SINTA: '{hasil.get('nama')}' | ISSN SINTA {h_issn} | via {hasil.get('via', 'lama')}")
            print(f"     ISSN SINTA ada di daftar Petra? {[i for i in h_issn if i in p_issn] or 'TIDAK'}")
            print(f"     nama_utama_cocok('{jr}', nama daftar Petra): "
                  f"{[nama_utama_cocok(jr, p_issn[i]) for i in h_issn if i in p_issn]}")
        else:
            print(f"     SINTA: {hasil!r}")


if __name__ == "__main__":
    main()