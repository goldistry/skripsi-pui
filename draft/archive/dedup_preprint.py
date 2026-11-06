import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
PAPER_DIHAPUS = ["W4310905342", "W3130942144", "W4200372869"]

df = pd.read_csv(BASE_DIR / "data" / "publikasi" / "data_publikasi_terindeks_final.csv")
n_sebelum = len(df)
df_final = df[~df["paper_id"].isin(PAPER_DIHAPUS)].copy()
print(f"Dihapus: {n_sebelum - len(df_final)} baris (harusnya 3)")
df_final.to_csv(BASE_DIR / "data" / "publikasi" / "data_publikasi_terindeks_final.csv", index=False)
