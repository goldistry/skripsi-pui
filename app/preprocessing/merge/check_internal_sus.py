# """
# app/preprocessing/merge/cek_internal_curiga.py

# Verifikasi 211 paper yang ditandai 'jurnal internal' lewat ISSN padahal nama jurnalnya
# beda jauh dengan nama di daftar jurnal Petra. Tidak mengubah data.

# Per pasangan (nama jurnal di data -> nama di daftar Petra) ditampilkan:
#   - ISSN mana yang cocok, dan semua ISSN paper
#   - apakah paper punya >2 ISSN (rawan ISSN tercampur dari merge)
#   - penerbit/sumber data (kalau kolomnya ada)
# Output: data/review/internal_curiga_pasangan.csv  (isi kolom benar_petra: y/n)
# """

# import re
# from difflib import SequenceMatcher

# import pandas as pd

# from enrich_tier_corpus import BASE_DIR, issns_of, norm_nama_jurnal

# TIER_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_gabungan_tier.csv"
# JURNAL_PETRA_CSV = BASE_DIR / "data" / "publikasi" / "garuda" / "jurnal_internal_petra.csv"
# OUT_CSV = BASE_DIR / "data" / "review" / "internal_curiga_pasangan.csv"


# def main():
#     df = pd.read_csv(TIER_CSV, dtype=str, keep_default_na=False)
#     jp = pd.read_csv(JURNAL_PETRA_CSV, dtype=str, keep_default_na=False)
#     issn2nama = {}
#     for _, r in jp.iterrows():
#         for col in ["p_issn", "e_issn"]:
#             c = re.sub(r"[^0-9xX]", "", str(r.get(col, ""))).upper()
#             if len(c) == 8:
#                 issn2nama[c] = r.get("nama_jurnal", "")

#     rows = []
#     for _, r in df[df["jurnal_internal_via"] == "issn"].iterrows():
#         iss = issns_of(r)
#         hit = [i for i in iss if i in issn2nama]
#         nama_petra = issn2nama[hit[0]]
#         mirip = SequenceMatcher(None, norm_nama_jurnal(r["jurnal"]), norm_nama_jurnal(nama_petra)).ratio()
#         if mirip >= 0.5:
#             continue
#         rows.append({"jurnal_data": r["jurnal"], "nama_di_daftar_petra": nama_petra,
#                      "issn_cocok": ", ".join(hit), "issn_paper": r.get("issn_all", ""),
#                      "issn_lebih_dari_2": len(iss) > 2, "sumber": r.get("sumber", ""),
#                      "penerbit": r.get("penerbit", r.get("publisher", "")),
#                      "contoh_judul": r["judul"], "tahun": r["tahun"]})
#     cur = pd.DataFrame(rows)
#     if cur.empty:
#         print("Tidak ada paper yang dicurigai.")
#         return

#     pas = (cur.groupby(["jurnal_data", "nama_di_daftar_petra", "issn_cocok"])
#               .agg(n_paper=("contoh_judul", "size"),
#                    n_issn_lebih_2=("issn_lebih_dari_2", "sum"),
#                    issn_paper=("issn_paper", "first"),
#                    sumber=("sumber", lambda s: ", ".join(sorted(set(s)))),
#                    penerbit=("penerbit", lambda s: ", ".join(sorted({x for x in s if x}))[:80]),
#                    contoh_judul=("contoh_judul", "first"))
#               .reset_index().sort_values("n_paper", ascending=False))
#     pas["benar_petra"] = ""

#     print(f"Total paper dicurigai: {len(cur)} | pasangan unik: {len(pas)}\n")
#     for _, r in pas.iterrows():
#         tanda = "  <-- >2 ISSN, rawan tercampur" if r["n_issn_lebih_2"] else ""
#         print(f"[{r['n_paper']:3d}] data: {r['jurnal_data'][:45]}")
#         print(f"       daftar Petra: {r['nama_di_daftar_petra'][:60]} | ISSN cocok {r['issn_cocok']}")
#         print(f"       ISSN paper: {r['issn_paper']} | sumber: {r['sumber']}"
#               f"{' | penerbit: ' + r['penerbit'] if r['penerbit'] else ''}{tanda}")
#     OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
#     pas.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
#     print(f"\nFile: {OUT_CSV}")


# if __name__ == "__main__":
#     main()

