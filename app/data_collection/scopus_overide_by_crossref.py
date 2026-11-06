import pandas as pd
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parents[2]

# baca teks LENGKAP dari file uji (bukan yg terpotong di preview)
uji = pd.read_csv(BASE_DIR / "data" / "review" / "uji_crossref_abstract.csv")
lengkap = dict(zip(uji["paper_id"].astype(str), uji["abstract_crossref"]))

CROSSREF_PIDS = ["105041207929", "105016637253"]

df = pd.read_csv(BASE_DIR / "data" / "publikasi" / "scopus_enriched.csv")
n = 0
for pid in CROSSREF_PIDS:
    abs_text = lengkap.get(pid, "")
    if abs_text and len(str(abs_text).strip()) > 20:
        df.loc[df["paper_id"].astype(str) == pid, "abstract"] = abs_text
        n += 1
        print(f"  {pid}: ditempel ({len(str(abs_text))} char)")
    else:
        print(f"  {pid}: teks tidak lengkap di file uji, cek manual")

df.to_csv(BASE_DIR / "data" / "publikasi" / "scopus_enriched.csv", index=False)
print(f"\nDitempel {n} abstract dari Crossref (manual, terdokumentasi)")