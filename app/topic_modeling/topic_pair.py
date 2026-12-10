"""
app/topic_modeling/topic_pair.py   v1.0 (11 Nov 2026)
(sefolder dengan topic_modeling.py; jalankan SETELAH FINAL kedua model + nama_topik.csv diisi)

Memasangkan topik E5 (utama) dengan topik SPECTER2 (pembanding) berdasarkan KESAMAAN ANGGOTA PAPER.
Dipakai nanti untuk uji kekokohan kandidat PUI lintas embedding (kandidat kokoh = masuk N besar di kedua model).

ATURAN (ditetapkan 11 Nov 2026 SEBELUM hasil dilihat; dicatat di KEPUTUSAN_10NOV2026.md):
  - Semesta  : paper NON-PkM yang ada di dokumen_topik.csv kedua model. Anggota topik = paper bertopik
               (termasuk yang ditempel); topik -1 tidak dihitung.
  - Kemiripan: Jaccard anggota = |A n B| / |A u B|
  - Pasangan : satu-satu, algoritma Hungaria (Kuhn 1955; scipy linear_sum_assignment) memaksimalkan total Jaccard.
               SAH jika Jaccard >= 0,5 (batas klaster 'larut', Hennig 2007; sama dgn uji stabilitas antar-seed).
               Sensitivitas: 0,4 dan 0,6.
  - Topik tanpa pasangan sah diberi keterangan (informasi saja): 'terpecah' bila >= 2 topik model lain
    masing-masing memuat >= 25% anggotanya; selain itu 'tidak ada padanan'.

Output (data/topik/):
  pasangan_topik.csv    per topik E5: pasangan SPECTER2, irisan, Jaccard, status di 0,4/0,5/0,6, keterangan
  pasangan_topik_s2.csv per topik SPECTER2 (sisi sebaliknya: yang tidak berpasangan + keterangan)
  jaccard_e5q_specter2.csv  matriks Jaccard lengkap (baris E5, kolom SPECTER2)
  aturan_pasangan.txt

Jalankan:  python topic_pair.py
"""

import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import topic_modeling as tm_mod  # noqa: E402  dir_hasil()

# ─────────────────────────────────────────────
# ATURAN (jangan diubah setelah hasil dilihat)
# ─────────────────────────────────────────────
MODEL_A, MODEL_B = "e5q", "specter2"     # A = utama, B = pembanding
BATAS = 0.5
BATAS_SENS = (0.4, 0.5, 0.6)
PORSI_PECAH = 0.25                       # 'terpecah': >= 2 topik lain masing-masing memuat >= 25% anggota


def baca_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig", dtype=str, keep_default_na=False)


def is_true(x) -> bool:
    return str(x).strip().lower() in ("true", "1", "ya", "yes")


def nama_topik(model: str) -> dict:
    f = tm_mod.dir_hasil(model) / "nama_topik.csv"
    if not f.exists():
        raise SystemExit(f"{f} tidak ada.")
    nm = baca_csv(f)
    nf = nm["nama_final"].str.strip() if "nama_final" in nm else pd.Series("", index=nm.index)
    nm["nama"] = nf.where(nf != "", nm["nama_usulan_id"].str.strip())
    return dict(zip(nm["topik"].astype(int), nm["nama"]))


def muat(model: str) -> pd.Series:
    f = tm_mod.dir_hasil(model) / "dokumen_topik.csv"
    if not f.exists():
        raise SystemExit(f"{f} tidak ada.")
    d = baca_csv(f)
    for c in ("paper_id", "topik"):
        if c not in d:
            raise SystemExit(f"{f}: kolom {c} tidak ada.")
    if d["paper_id"].duplicated().any():
        raise SystemExit(f"{f}: paper_id ganda.")
    pkm = d["pkm"].map(is_true) if "pkm" in d else pd.Series(False, index=d.index)
    d = d[~pkm]
    return d.set_index("paper_id")["topik"].str.strip()


def keterangan(baris: np.ndarray, n_anggota: int, label_lain: list) -> str:
    """baris = jumlah irisan topik ini dengan tiap topik model lain."""
    if n_anggota == 0:
        return "kosong"
    porsi = baris / n_anggota
    besar = [(label_lain[j], porsi[j]) for j in np.argsort(-porsi) if porsi[j] >= PORSI_PECAH]
    if len(besar) >= 2:
        return "terpecah ke " + ", ".join(f"T{t} ({p:.0%})" for t, p in besar)
    j = int(np.argmax(porsi))
    return f"tidak ada padanan (terbanyak ke T{label_lain[j]}, {porsi[j]:.0%})"


def main():
    from scipy.optimize import linear_sum_assignment

    out = tm_mod.dir_hasil(MODEL_A)
    ta, tb = muat(MODEL_A), muat(MODEL_B)
    semesta = ta.index.intersection(tb.index)
    if len(semesta) < 0.9 * min(len(ta), len(tb)):
        print(f"[!] irisan paper kedua model hanya {len(semesta)} dari {len(ta)}/{len(tb)} -> cek file.")
    ta, tb = ta.loc[semesta], tb.loc[semesta]
    na, nb = nama_topik(MODEL_A), nama_topik(MODEL_B)

    la = sorted({int(t) for t in ta if t not in ("-1", "")})
    lb = sorted({int(t) for t in tb if t not in ("-1", "")})
    A = np.array([(ta == str(t)).to_numpy() for t in la])        # topik x paper (bool)
    B = np.array([(tb == str(t)).to_numpy() for t in lb])
    I = A.astype(np.int32) @ B.T.astype(np.int32)                 # irisan
    nA, nB = A.sum(1), B.sum(1)
    J = I / (nA[:, None] + nB[None, :] - I)

    (out / "aturan_pasangan.txt").write_text(
        f"ATURAN pemasangan topik (ditetapkan 11 Nov 2026 sebelum hasil dilihat)\n"
        f"semesta paper non-PkM di kedua model | Jaccard anggota | Hungaria satu-satu | sah jika >= {BATAS} "
        f"(sensitivitas {BATAS_SENS}) | terpecah: >= 2 topik lain masing-masing >= {PORSI_PECAH:.0%}\n"
        f"dijalankan {datetime.now():%Y-%m-%d %H:%M} | {MODEL_A} {len(la)} topik vs {MODEL_B} {len(lb)} topik | "
        f"{len(semesta)} paper\n", encoding="utf-8")

    pd.DataFrame(np.round(J, 4), index=[f"{MODEL_A}_T{t}" for t in la],
                 columns=[f"{MODEL_B}_T{t}" for t in lb]).to_csv(out / f"jaccard_{MODEL_A}_{MODEL_B}.csv",
                                                                encoding="utf-8-sig")

    ri, ci = linear_sum_assignment(-J)
    pas = {la[i]: lb[j] for i, j in zip(ri, ci)}
    pasB = {v: k for k, v in pas.items()}

    rows = []
    for i, t in enumerate(la):
        tbp = pas.get(t)
        j = lb.index(tbp) if tbp is not None else None
        jac = float(J[i, j]) if j is not None else 0.0
        r = {"topik_e5": t, "nama_e5": na.get(t, ""), "n_e5": int(nA[i]),
             "topik_s2": tbp if jac > 0 else "", "nama_s2": nb.get(tbp, "") if jac > 0 else "",
             "n_s2": int(nB[j]) if j is not None and jac > 0 else "",
             "irisan": int(I[i, j]) if j is not None else 0, "jaccard": round(jac, 4)}
        for b in BATAS_SENS:
            r[f"sah_{b}"] = "ya" if jac >= b else "tidak"
        r["keterangan"] = "berpasangan" if jac >= BATAS else keterangan(I[i], int(nA[i]), lb)
        r["nama_sama"] = ("ya" if jac >= BATAS and r["nama_e5"].strip().lower() == r["nama_s2"].strip().lower()
                          else ("tidak" if jac >= BATAS else ""))
        rows.append(r)
    hasil = pd.DataFrame(rows).sort_values("jaccard", ascending=False)
    hasil.to_csv(out / "pasangan_topik.csv", index=False, encoding="utf-8-sig")

    rows_b = []
    for j, t in enumerate(lb):
        tap = pasB.get(t)
        jac = float(J[la.index(tap), j]) if tap is not None else 0.0
        rows_b.append({"topik_s2": t, "nama_s2": nb.get(t, ""), "n_s2": int(nB[j]),
                       "topik_e5": tap if jac >= BATAS else "", "jaccard": round(jac, 4),
                       "keterangan": "berpasangan" if jac >= BATAS else keterangan(I[:, j], int(nB[j]), la)})
    hasil_b = pd.DataFrame(rows_b).sort_values("jaccard", ascending=False)
    hasil_b.to_csv(out / "pasangan_topik_s2.csv", index=False, encoding="utf-8-sig")

    # ── cetak ──
    print(f"Semesta: {len(semesta)} paper non-PkM | {MODEL_A}: {len(la)} topik | {MODEL_B}: {len(lb)} topik")
    for b in BATAS_SENS:
        n = int((hasil["jaccard"] >= b).sum())
        print(f"  pasangan sah Jaccard >= {b}: {n}/{len(la)} topik E5 ({n / len(la):.0%})"
              + ("   <- aturan" if b == BATAS else ""))
    print(f"\nPasangan (urut Jaccard):")
    for r in hasil.itertuples():
        tanda = "OK " if r.jaccard >= BATAS else ("~  " if r.jaccard >= min(BATAS_SENS) else "   ")
        kanan = f"S2 T{r.topik_s2:<3} {str(r.nama_s2)[:38]}" if r.jaccard >= min(BATAS_SENS) else r.keterangan
        print(f" {tanda}{r.jaccard:.2f}  E5 T{r.topik_e5:<3} {r.nama_e5[:40]:<40} | {kanan}")
    beda = hasil[(hasil["jaccard"] >= BATAS) & (hasil["nama_sama"] == "tidak")]
    print(f"\nPasangan sah dengan nama berbeda: {len(beda)} (disamakan HANYA jika masuk kandidat akhir)")
    sisa = hasil_b[hasil_b["keterangan"] != "berpasangan"]
    print(f"Topik SPECTER2 tanpa pasangan sah: {len(sisa)}/{len(lb)}")
    for r in sisa.itertuples():
        print(f"     S2 T{r.topik_s2:<3} {r.nama_s2[:40]:<40} | {r.keterangan}")
    print(f"\nOutput: {out}\\pasangan_topik.csv, pasangan_topik_s2.csv, jaccard_{MODEL_A}_{MODEL_B}.csv, "
          f"aturan_pasangan.txt")


if __name__ == "__main__":
    main()