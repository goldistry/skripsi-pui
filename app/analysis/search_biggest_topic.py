"""
cari_topik_terbesar.py  (HANYA MEMBACA)
Mencari angka "Topik Terbesar" (sebelum penempelan) untuk Tabel 4.4, E5 euclidean dan cosine.
Jalankan dari folder analysis:  python cari_topik_terbesar.py
"""
from pathlib import Path
import pandas as pd

BASE = next(p for p in Path(__file__).resolve().parents if (p / "data" / "topik").exists())
DATA = BASE / "data"
N_PEMBENTUK = 1960

print("=" * 70)
print("1) E5 EUCLIDEAN dari run final (data/topik/dokumen_topik.csv)")
print("=" * 70)
f = DATA / "topik" / "dokumen_topik.csv"
if f.exists():
    d = pd.read_csv(f, low_memory=False)
    print("Kolom:", list(d.columns))
    # kolom topik sebelum penempelan: coba beberapa nama yang mungkin
    kandidat = [c for c in d.columns if any(k in c.lower() for k in ["asli", "inti", "sebelum", "hdbscan", "awal", "raw"])
                and "topik" in c.lower() or c.lower() in ("topic", "topik_hdbscan")]
    print("Kolom kandidat topik-sebelum-tempel:", kandidat)
    for c in kandidat:
        s = pd.to_numeric(d[c], errors="coerce")
        s = s[s >= 0]                                   # -1 = outlier
        if len(s):
            vc = s.value_counts()
            print(f"  [{c}] anggota inti {len(s)} paper (harus 1.654); "
                  f"topik terbesar T{int(vc.index[0])} = {vc.iloc[0]} paper = {vc.iloc[0] / N_PEMBENTUK:.1%} dari {N_PEMBENTUK}")
    if not kandidat:
        print("  Tidak ketemu otomatis. Kirim baris 'Kolom:' di atas ke Claude.")
else:
    print("  File tidak ada:", f)

print()
print("=" * 70)
print("2) E5 COSINE dari output uji metrik jarak (11 Nov, analysis_embedding.py MODE metrik)")
print("=" * 70)
hasil = [p for p in DATA.rglob("*") if p.is_file() and p.suffix.lower() in (".csv", ".txt")
         and any(k in p.name.lower() for k in ["metrik", "metric"])]
if not hasil:
    print("  Tidak ada file bernama *metrik* / *metric* di folder data.")
for p in sorted(hasil):
    print(f"\n--- {p.relative_to(BASE)}")
    try:
        if p.suffix.lower() == ".csv":
            t = pd.read_csv(p)
            print(t.to_string(max_rows=20, max_colwidth=40))
        else:
            print(p.read_text(encoding="utf-8", errors="replace")[:1500])
    except Exception as e:  # noqa: BLE001
        print("  gagal dibaca:", e)