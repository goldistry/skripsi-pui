import pandas as pd
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parents[3]
df = pd.read_csv(BASE_DIR / "data" / "review" / "content_duplicate_candidates.csv")

pasti_duplikat = df[df["abstract_sim"] >= 0.99]
cek_manual     = df[(df["abstract_sim"] >= 0.90) & (df["abstract_sim"] < 0.99)]
bukan_duplikat = df[df["abstract_sim"] < 0.90]

print(f"Pasti duplikat (≥0.99): {len(pasti_duplikat)}")
print(f"Cek manual (0.90-0.99): {len(cek_manual)}")
print(f"Bukan duplikat (<0.90, ABAIKAN): {len(bukan_duplikat)}")

pasti_duplikat.to_csv(BASE_DIR / "data" / "review" / "dup_pasti.csv", index=False)
cek_manual.to_csv(BASE_DIR / "data" / "review" / "dup_cek_manual.csv", index=False)