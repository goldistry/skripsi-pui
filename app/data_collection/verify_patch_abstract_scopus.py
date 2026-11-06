import pandas as pd
import urllib.parse
import requests
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parents[2]
df = pd.read_csv(BASE_DIR / "data" / "publikasi" / "scopus_enriched.csv")

no_doi = df[df["doi"].isna() | (df["doi"].astype(str).str.strip().isin(["","nan"]))]
session = requests.Session()
session.headers.update({"User-Agent": "mailto:c14230250@john.petra.ac.id"})

for _, r in no_doi.iterrows():
    judul_asli = str(r["judul"])
    # cari lagi di OpenAlex utk lihat judul yg dikembalikan
    url = f"https://api.openalex.org/works?filter=title.search:{urllib.parse.quote(judul_asli)}"
    try:
        res = session.get(url, timeout=15).json().get("results", [])
        judul_oa = res[0].get("display_name","") if res else "(tidak ada hasil)"
    except Exception:
        judul_oa = "(error)"
    print("="*70)
    print(f"ASLI    : {judul_asli[:80]}")
    print(f"OPENALEX: {judul_oa[:80]}")
    print(f"abstract: {str(r['abstract'])[:100]}")