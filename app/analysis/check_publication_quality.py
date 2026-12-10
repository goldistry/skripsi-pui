"""
cek_mutu_publikasi.py  (HANYA MEMBACA)
Mutu tempat terbit per topik: porsi Scopus Q1–Q2, porsi Scopus (semua kuartil), porsi jurnal internal UKP.
Tujuan: menguji apakah rekomendasi (T1, T4, T6, T7, T0) juga unggul dari sisi mutu publikasi,
bukan hanya dari jumlah dosen. Dasar: paper riset 2021–2025 yang bertopik (sama dengan skor).

Jalankan dari folder analysis:  python cek_mutu_publikasi.py
Output: data/review/bab5/mutu_publikasi_per_topik.csv
"""
from pathlib import Path

import pandas as pd

BASE = next(p for p in Path(__file__).resolve().parents if (p / "data" / "topik").exists())
DOK = BASE / "data" / "topik" / "dokumen_topik.csv"
SKOR = BASE / "data" / "topik" / "skor_topik.csv"
OUT = BASE / "data" / "review" / "bab5"
SOROT = [1, 4, 6, 7, 0, 24, 8, 14, 21]


def ya(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "ya", "yes"])


d = pd.read_csv(DOK, low_memory=False)
d["topik"] = pd.to_numeric(d["topik"], errors="coerce")
d["tahun"] = pd.to_numeric(d["tahun"], errors="coerce")
d = d[(d["topik"] >= 0) & d["tahun"].between(2021, 2025)]
if "pkm" in d:
    d = d[~ya(d["pkm"])]

print("Nilai kolom scopus_tier_akhir:", d["scopus_tier_akhir"].astype(str).value_counts().to_dict())
print("Nilai kolom sinta_tier_historis:", d["sinta_tier_historis"].astype(str).value_counts().head(10).to_dict())

q = d["scopus_tier_akhir"].astype(str).str.upper().str.strip()
d["q12"] = q.isin(["Q1", "Q2"])
d["scopus"] = q.isin(["Q1", "Q2", "Q3", "Q4"])
d["internal"] = ya(d["jurnal_internal_petra"])

t = d.groupby("topik").agg(n_paper=("paper_id", "size"), pct_q1q2=("q12", "mean"),
                           pct_scopus=("scopus", "mean"), pct_internal=("internal", "mean"))
for c in ["pct_q1q2", "pct_scopus", "pct_internal"]:
    t[c] = (t[c] * 100).round(1)
s = pd.read_csv(SKOR)[["topik", "nama", "peringkat"]]
t = t.reset_index().merge(s, on="topik").sort_values("peringkat")
for c in ["pct_q1q2", "pct_scopus", "pct_internal"]:
    t["peringkat_" + c] = t[c].rank(ascending=(c == "pct_internal"), method="min").astype(int)

print(f"\nMedian 34 topik: Q1–Q2 {t['pct_q1q2'].median():.1f}% | Scopus {t['pct_scopus'].median():.1f}% | "
      f"internal {t['pct_internal'].median():.1f}%")
print(t[t["topik"].isin(SOROT)][["topik", "nama", "peringkat", "n_paper", "pct_q1q2", "peringkat_pct_q1q2",
                                  "pct_scopus", "pct_internal"]].to_string(index=False))
OUT.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT / "mutu_publikasi_per_topik.csv", index=False, encoding="utf-8-sig")
print("\nTersimpan:", OUT / "mutu_publikasi_per_topik.csv")
print("Cek: T0 harus sekitar 14,0% Q1–Q2 dan T1 sekitar 58,1% internal (angka di draf lama).")