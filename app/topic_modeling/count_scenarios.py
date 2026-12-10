"""
app/topic_modeling/hitung_skenario.py   v1.0 (18 Nov 2026)
(letakkan di folder mana saja di dalam proyek; membaca skor_topik.csv dan mutu_publikasi_per_topik.csv)

Skenario sensitivitas untuk subkriteria Angka Kredit Publikasi (subbab 4.7), dihitung dari persentil yang sudah ada:
  dasar : skor utama (harus cocok dengan skor_ahp; selisih maksimum dicetak sebagai pemeriksaan)
  a     : angka kredit RATA-RATA PER PAPER (kum / n_paper_riset_2021_2025) menggantikan jumlah angka kredit
  b     : porsi paper Scopus Q1-Q2 (pct_q1q2) menggantikan angka kredit
  c     : tanpa jurnal internal Petra (sdm, kum, sitasi versi *_tanpa_internal)
Bobot angka kredit dapat diubah:  python hitung_skenario.py bobot_ak=0.15
  -> bobot lain diskalakan proporsional: bobot_lain x (1 - bobot_ak) / (1 - 0.113).
     Ini PENYESUAIAN PROPORSIONAL, bukan hasil AHP baru; labelkan demikian di buku.

PERHATIAN: ini perhitungan ulang di luar pipeline skor. Bobot di bawah dibulatkan 3 desimal, sehingga skor dasar
bisa meleset <= 0,001 dari skor_ahp dan dua topik berskor hampir sama bisa tertukar urutannya. Untuk angka final di
buku, pindahkan logika yang sama ke skrip skor pipeline (yang memakai bobot dengan presisi penuh).

Jalankan:  python hitung_skenario.py
           python hitung_skenario.py bobot_ak=0.15 tandai=1,4,6
           python hitung_skenario.py skor=<path skor_topik.csv> mutu=<path mutu_publikasi_per_topik.csv>
Output: <folder skor_topik.csv>/skenario/skenario[_bobotXX].csv  (+ ringkasan di layar)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BOBOT = dict(p_sdm=0.438, p_kum=0.113, p_sitasi=0.049, p_keunikan=0.239, p_tren=0.118, p_prioritas=0.043)
BOBOT_AK_ASLI = BOBOT["p_kum"]
TANDAI = [1, 4, 6]


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}; beri path lewat skor= dan mutu=")


def cari(nama: str) -> Path:
    base = find_base_dir(Path(__file__).resolve())
    hit = [p for p in base.rglob(nama) if "_arsip" not in p.parts and "skenario" not in p.parts]
    if len(hit) != 1:
        raise SystemExit(f"{nama}: ditemukan {len(hit)} file ({[str(h) for h in hit[:4]]}); pakai argumen "
                         f"{'skor' if 'skor' in nama else 'mutu'}=<path>")
    return hit[0]


def pct(x: pd.Series) -> pd.Series:
    """Persentil 0-1 = (peringkat - 1) / (n - 1), peringkat rata-rata bila seri."""
    return (x.rank(method="average") - 1) / (len(x) - 1)


def skor(d: pd.DataFrame, w: dict) -> pd.Series:
    return sum(w[k] * d[k] for k in w)


def main():
    global TANDAI
    f_skor = f_mutu = None
    bobot_ak = None
    for x in sys.argv[1:]:
        if x.startswith("skor="):
            f_skor = Path(x[5:])
        elif x.startswith("mutu="):
            f_mutu = Path(x[5:])
        elif x.startswith("bobot_ak="):
            bobot_ak = float(x[9:])
        elif x.startswith("tandai="):
            TANDAI = [int(t) for t in x[7:].split(",") if t.strip()]
        else:
            raise SystemExit(f"Argumen tidak dikenal: {x}")
    f_skor = f_skor or cari("skor_topik.csv")
    f_mutu = f_mutu or cari("mutu_publikasi_per_topik.csv")
    s = pd.read_csv(f_skor, encoding="utf-8-sig")
    m = pd.read_csv(f_mutu, encoding="utf-8-sig")[["topik", "pct_q1q2"]]
    s = s.merge(m, on="topik", how="left")
    if s["pct_q1q2"].isna().any():
        raise SystemExit("pct_q1q2 kosong untuk beberapa topik; cek mutu_publikasi_per_topik.csv")

    w = dict(BOBOT)
    label = "dasar"
    if bobot_ak is not None:
        if not 0 < bobot_ak < 1:
            raise SystemExit("bobot_ak harus antara 0 dan 1")
        f = (1 - bobot_ak) / (1 - BOBOT_AK_ASLI)
        w = {k: (bobot_ak if k == "p_kum" else v * f) for k, v in BOBOT.items()}
        label = f"bobot{int(round(bobot_ak * 1000)):03d}"
        print(f"Bobot angka kredit {BOBOT_AK_ASLI} -> {bobot_ak} (penyesuaian proporsional): "
              + ", ".join(f"{k[2:]} {v:.3f}" for k, v in w.items()))

    # pemeriksaan: skor dasar dengan bobot ASLI harus cocok dengan skor_ahp
    selisih = (skor(s, BOBOT) - s["skor_ahp"]).abs().max()
    print(f"Pemeriksaan: selisih maksimum skor dasar vs skor_ahp = {selisih:.4f}"
          + ("  [!] terlalu besar -> cek bobot/kolom" if selisih > 0.001 else "  (wajar: pembulatan bobot)"))

    out = s[["topik", "nama", "peringkat", "skor_ahp"]].copy()
    out["skor_dasar"] = skor(s, w)
    skn = {}
    a = s.copy(); a["p_kum"] = pct(a["kum"] / a["n_paper_riset_2021_2025"]); skn["a"] = a
    b = s.copy(); b["p_kum"] = pct(b["pct_q1q2"]); skn["b"] = b
    c = s.copy()
    c["p_sdm"] = pct(c["sdm_tanpa_internal"])
    c["p_kum"] = pct(c["kum_tanpa_internal"])
    c["p_sitasi"] = pct(c["sitasi_tanpa_internal"].fillna(c["sitasi_tanpa_internal"].mean()))
    skn["c"] = c
    out["rk_dasar"] = out["skor_dasar"].rank(ascending=False, method="min").astype(int)
    for k, d in skn.items():
        out[f"skor_{k}"] = skor(d, w).round(4)
        out[f"rk_{k}"] = out[f"skor_{k}"].rank(ascending=False, method="min").astype(int)
    out["skor_dasar"] = out["skor_dasar"].round(4)
    out = out.sort_values("rk_dasar")

    d_out = f_skor.parent / "skenario"
    d_out.mkdir(exist_ok=True)
    f_out = d_out / ("skenario.csv" if label == "dasar" else f"skenario_{label}.csv")
    out.to_csv(f_out, index=False, encoding="utf-8-sig")

    nama = {"dasar": "dasar (bobot dipakai)", "a": "a: angka kredit per paper", "b": "b: porsi Q1-Q2",
            "c": "c: tanpa jurnal internal"}
    print(f"\n{'skenario':<28}{'lima besar':<28}" + "".join(f"T{t:<5}" for t in TANDAI))
    for k in ["dasar", "a", "b", "c"]:
        top5 = out.sort_values(f"rk_{k}").head(5)["topik"].astype(int).tolist()
        rk = [int(out.loc[out["topik"] == t, f"rk_{k}"].iloc[0]) for t in TANDAI]
        print(f"{nama[k]:<28}{','.join('T' + str(t) for t in top5):<28}" + "".join(f"{r:<6}" for r in rk))
    print(f"\nTersimpan: {f_out}")


if __name__ == "__main__":
    main()