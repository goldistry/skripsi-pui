"""
app/topic_modeling/rinci_lintas_model.py   (hanya membaca hasil compare_embedding.py)

Untuk topik SPECTER2 tertentu: ke mana paper-papernya pergi di model embedding lain?
(konfigurasi sama dgn FINAL, kolom <model>_cfg_final di label_per_model.csv)
Per model ditampilkan: % jadi outlier, lalu topik tujuan terbesar + jumlah paper + 3 contoh judul.
Gunanya: membedakan topik yang sebenarnya GABUNGAN beberapa sub-topik (pecah rapi ke beberapa topik di model lain)
dari topik yang hanya 'ada' di SPECTER2 (di model lain jadi outlier / tersebar acak).

Output: data/topik/banding_embedding/rinci_lintas_model.txt
"""

import sys

import pandas as pd

import topic_modeling as tm_mod

TOPIK = [0, 2, 4, 21]         # topik SPECTER2 FINAL yang mau dirinci
TOP_TUJUAN = 4                # tampilkan maks. 4 topik tujuan per model
MIN_PAPER_TUJUAN = 3          # topik tujuan dgn < 3 paper tidak ditampilkan (digabung 'lainnya')

DIR = tm_mod.OUT_DIR / "banding_embedding"


def main():
    f = DIR / "label_per_model.csv"
    if not f.exists():
        raise SystemExit("label_per_model.csv belum ada -> jalankan compare_embedding.py dulu.")
    lab = pd.read_csv(f, dtype={"paper_id": str})
    kol = [c for c in lab.columns if c.endswith("_cfg_final")]
    if "specter2_cfg_final" not in kol:
        raise SystemExit("Kolom specter2_cfg_final tidak ada -> jalankan ulang compare_embedding.py versi terbaru.")
    lain = [c for c in kol if c != "specter2_cfg_final"]
    out = []
    pr = out.append
    for t in TOPIK:
        g = lab[lab["specter2_cfg_final"] == t]
        if g.empty:
            pr(f"[!] Topik {t} tidak ada.")
            continue
        pr("=" * 110)
        pr(f"TOPIK SPECTER2 T{t}: {len(g)} paper | contoh: " + " || ".join(g["judul"].astype(str).str[:70].head(3)))
        for c in lain:
            nama = c.replace("_cfg_final", "")
            vc = g[c].value_counts()
            n_out = int(vc.get(-1, 0))
            vc = vc.drop(-1, errors="ignore")
            pr(f"  -- {nama}: outlier {n_out} ({100 * n_out / len(g):.0f}%) | tersebar ke {len(vc)} topik")
            ditampilkan = 0
            for tj, n in vc.items():
                if ditampilkan >= TOP_TUJUAN or n < MIN_PAPER_TUJUAN:
                    break
                # isi topik tujuan secara keseluruhan: berapa yang dari T ini, berapa dari topik SPECTER2 lain
                tujuan = lab[lab[c] == tj]
                asal = tujuan["specter2_cfg_final"].value_counts()
                asal_lain = ", ".join(f"T{a} ({m})" for a, m in asal.drop(t, errors="ignore").head(3).items() if a != -1)
                pr(f"     topik {tj:>3}: {n:3d} paper dari T{t} ({100 * n / len(g):.0f}%) | ukuran topik tujuan "
                   f"{len(tujuan)} | juga berisi: {asal_lain or '-'}")
                for j in g.loc[g[c] == tj, "judul"].astype(str).str[:95].head(3):
                    pr(f"         - {j}")
                ditampilkan += 1
            sisa = int(vc.iloc[ditampilkan:].sum()) if len(vc) > ditampilkan else 0
            if sisa:
                pr(f"     lainnya: {sisa} paper di {len(vc) - ditampilkan} topik kecil")
    teks = "\n".join(out)
    print(teks)
    (DIR / "rinci_lintas_model.txt").write_text(teks, encoding="utf-8")
    print(f"\nOutput: {DIR / 'rinci_lintas_model.txt'}")


if __name__ == "__main__":
    sys.exit(main())