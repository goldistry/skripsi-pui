"""
pasangan_specter2_euclidean.py  (HANYA MEMBACA)
Uji sensitivitas subbab 4.8: pemasangan topik E5 dengan SPECTER2 EUCLIDEAN (arsip),
dibandingkan dengan SPECTER2 COSINE (yang dipakai di buku). Belum menghitung skor, hanya pasangan.

Cara: Jaccard anggota paper antar-topik -> Hungarian (satu-satu) -> berpasangan bila Jaccard >= batas.
Kalau hasil versi COSINE di sini sama dengan buku (18 pasangan pada batas 0,5), cara hitungnya cocok.

Jalankan dari folder analysis:  python pasangan_specter2_euclidean.py
Output: data/review/bab4/pasangan_specter2_euclidean.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

BASE = next(p for p in Path(__file__).resolve().parents if (p / "data" / "topik").exists())
TOPIK = BASE / "data" / "topik"
OUT = BASE / "data" / "review" / "bab4"
REKOMENDASI = [1, 4, 6, 7, 0]
BATAS = [0.4, 0.5, 0.6]

SUMBER = {
    "E5": TOPIK / "dokumen_topik.csv",
    "SPECTER2 euclidean": TOPIK / "arsip_final_specter2" / "dokumen_topik_specter.csv",
    "SPECTER2 cosine": TOPIK / "final_specter2" / "dokumen_topik.csv",
}


def ya(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "ya", "yes"])


def muat(f: Path, hanya_riset: bool) -> dict:
    if not f.exists():
        raise SystemExit(f"File tidak ada: {f}\nCek nama folder arsip/final SPECTER2 lalu ubah SUMBER di atas.")
    d = pd.read_csv(f, low_memory=False)
    d["topik"] = pd.to_numeric(d["topik"], errors="coerce")
    d = d[d["topik"] >= 0]
    if hanya_riset and "pkm" in d.columns:
        d = d[~ya(d["pkm"])]
    return {int(t): set(g["paper_id"].astype(str)) for t, g in d.groupby("topik")}


def nama_topik(folder: Path) -> dict:
    for f in sorted(folder.glob("nama_topik*.csv")):
        n = pd.read_csv(f)
        kol = n["nama_final"].where(n["nama_final"].notna() & (n["nama_final"].astype(str).str.strip() != ""),
                                    n["nama_usulan_id"]) if "nama_final" in n else n["nama_usulan_id"]
        return dict(zip(n["topik"].astype(int), kol.astype(str)))
    return {}


def jaccard(a: dict, b: dict):
    ta, tb = sorted(a), sorted(b)
    m = np.zeros((len(ta), len(tb)))
    for i, x in enumerate(ta):
        for j, y in enumerate(tb):
            inter = len(a[x] & b[y])
            if inter:
                m[i, j] = inter / len(a[x] | b[y])
    return ta, tb, m


def bandingkan(e5: dict, sp: dict, nama_sp: dict, label: str, cetak_detail: bool):
    ta, tb, m = jaccard(e5, sp)
    r, c = linear_sum_assignment(-m)
    pas = {ta[i]: (tb[j], m[i, j]) for i, j in zip(r, c)}
    jumlah = {b: sum(1 for _, (_, v) in pas.items() if v >= b) for b in BATAS}
    print(f"\n[{label}] {len(sp)} topik SPECTER2. Topik E5 berpasangan: "
          + ", ".join(f"batas {b}: {jumlah[b]}/{len(e5)}" for b in BATAS))
    baris = []
    for t in REKOMENDASI:
        if t not in e5:
            continue
        sp_t, jac = pas.get(t, (None, 0.0))
        # ke mana anggota topik E5 ini tersebar di SPECTER2 (dua terbesar)
        sebaran = sorted(((len(e5[t] & sp[y]) / len(e5[t]), y) for y in sp), reverse=True)[:2]
        teks_sebaran = "; ".join(f"T{y} {p:.0%}" for p, y in sebaran)
        status = "berpasangan" if jac >= 0.5 else "tidak berpasangan (batas 0,5)"
        if cetak_detail:
            print(f"  E5 T{t}: pasangan T{sp_t} {nama_sp.get(sp_t, '')[:45]} | Jaccard {jac:.3f} -> {status}"
                  f" | sebaran anggota: {teks_sebaran}")
        baris.append({"versi": label, "topik_e5": t, "pasangan_specter2": sp_t,
                      "nama_pasangan": nama_sp.get(sp_t, ""), "jaccard": round(jac, 3),
                      "berpasangan_0_5": jac >= 0.5, "sebaran_2_terbesar": teks_sebaran})
    return baris


def main():
    semua = []
    for hanya_riset in (True, False):
        judul = "PAPER RISET SAJA" if hanya_riset else "SEMUA PAPER (TERMASUK PkM TERTEMPEL)"
        print("\n" + "=" * 78 + f"\n{judul}\n" + "=" * 78)
        e5 = muat(SUMBER["E5"], hanya_riset)
        print(f"E5: {len(e5)} topik, {sum(map(len, e5.values()))} paper bertopik")
        for label in ("SPECTER2 cosine", "SPECTER2 euclidean"):
            sp = muat(SUMBER[label], hanya_riset)
            rows = bandingkan(e5, sp, nama_topik(SUMBER[label].parent), label, cetak_detail=True)
            for x in rows:
                x["dasar"] = judul
            semua += rows
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(semua).to_csv(OUT / "pasangan_specter2_euclidean.csv", index=False, encoding="utf-8-sig")
    print(f"\nTersimpan: {OUT / 'pasangan_specter2_euclidean.csv'}")
    print("Cek dulu: versi cosine harus 18/34 pada batas 0,5 (sama dengan buku). "
          "Pakai dasar (riset saja / semua) yang cocok dengan angka itu.")


if __name__ == "__main__":
    main()