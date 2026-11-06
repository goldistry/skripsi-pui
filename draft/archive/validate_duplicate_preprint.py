import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
df = pd.read_csv(BASE_DIR / "data" / "publikasi" / "data_publikasi_terindeks_final.csv")

pasangan_cek = [
    ("W4310905342", "W4319758749"),   # Hydrodynamic: preprint vs article
    ("W3130942144", "W3132498017"),   # Customer Satisfaction: preprint vs article
    ("W4255899644", "W4200372869"),   # Full-Page Wrapper: preprint vs preprint
]

for pid1, pid2 in pasangan_cek:
    print("="*70)
    for pid in (pid1, pid2):
        r = df[df["paper_id"] == pid]
        if r.empty:
            print(f"{pid}: TIDAK DITEMUKAN di corpus")
            continue
        r = r.iloc[0]
        print(f"{pid} | {r['tipe_publikasi']} | {r['tahun']} | sitasi={r['total_kutipan']}")
        print(f"   penulis: {str(r['penulis'])[:80]}")
        print(f"   doi: {r['doi']}")
    print()