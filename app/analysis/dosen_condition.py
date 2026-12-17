"""
app/analysis/kondisi_dosen.py   (READ ONLY: tidak mengubah file data apa pun)

KONDISI SDM DOSEN PER PRODI: berapa dosen aktif, berapa yang punya paper di korpus, berapa yang tidak,
dan berapa yang punya profil Google Scholar. Untuk slide "Kondisi data publikasi" (presentasi LPPM).

Definisi
  - Dosen aktif        : Dosen.csv (TA 2026/2027, diambil 18 Sep 2026).
  - Korpus analisis    : corpus_siap_topik.csv tanpa paper yang dikecualikan (tipe, jurnal mahasiswa,
                         atribusi) = 2.247 paper, terbit 2021 - Sep 2026, termasuk PkM.
  - Paper riset skor   : korpus analisis, bukan PkM, terbit 2021-2025 (basis Kriteria SDM & Publikasi).
  - Paper pecahan      : satu paper dibagi rata ke PRODI penulisnya (2 prodi -> 1/2 per prodi), sama dengan
                         cara buku (rasio representasi Bab 3), supaya paper lintas prodi tidak terhitung ganda.
  - Dosen teratas      : persen paper prodi yang melibatkan dosen paling produktif di prodi itu.
  - Profil Scholar     : dosen yang TIDAK ada di dosen_tanpa_scholar.csv.

Catatan privasi: di slide tampilkan ANGKA PER PRODI saja. Daftar nama (daftar_dosen.csv) hanya untuk
LPPM bila diminta, karena "tanpa paper di korpus" belum tentu berarti tidak menulis (nama tidak cocok,
publikasi di luar 3 sumber, dosen baru, atau paper sebelum bergabung dengan Petra).

Input : data/dosen/Dosen.csv, data/publikasi/final/corpus_siap_topik.csv, data/sitasi/dosen_tanpa_scholar.csv
Output: data/review/kondisi_dosen/per_prodi.csv, daftar_dosen.csv
Cara RUN: python app/analysis/kondisi_dosen.py
"""

import re
from pathlib import Path

import pandas as pd

TAHUN_SKOR = range(2021, 2026)


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE = find_base_dir(Path(__file__).resolve())
F_DOSEN = BASE / "data" / "dosen" / "Dosen.csv"
F_KORPUS = BASE / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
F_TANPA_GS = BASE / "data" / "sitasi" / "dosen_tanpa_scholar.csv"
F_GS = BASE / "data" / "sitasi" / "scholar_penulis.csv"
OUT = BASE / "data" / "review" / "kondisi_dosen"


def baca(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def benar(s):
    return s.astype(str).str.strip().str.lower().eq("true")


def bersih(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def singkat(u):
    return re.sub(r"^Program (Studi )?", "", u)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dosen = baca(F_DOSEN)
    dosen["Nama"] = dosen["Nama"].map(bersih)
    dosen["Unit"] = dosen["Unit"].map(bersih)
    if dosen["Nama"].duplicated().any():
        print(f"[!] nama dobel di Dosen.csv: {dosen.loc[dosen['Nama'].duplicated(), 'Nama'].tolist()}")

    k = baca(F_KORPUS)
    keluar = pd.Series(False, index=k.index)
    for kol in ("tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan"):
        if kol in k.columns:
            keluar |= benar(k[kol])
    k = k[~keluar].copy()
    pkm = benar(k["pkm"]) if "pkm" in k.columns else pd.Series(False, index=k.index)
    tahun = pd.to_numeric(k["tahun"], errors="coerce")
    k["riset_skor"] = ~pkm & tahun.isin(TAHUN_SKOR)
    print(f"Korpus analisis: {len(k)} paper | paper riset 2021-2025 (basis skor): {int(k['riset_skor'].sum())}")

    # satu baris per pasangan paper-dosen
    unit_of = dict(zip(dosen["Nama"], dosen["Unit"]))
    k["_dosen"] = k["dosen_cocok"].map(lambda s: [bersih(x) for x in re.split(r"[;|]", str(s)) if bersih(x)])
    pasang = k[["paper_id", "_dosen", "riset_skor"]].explode("_dosen").dropna(subset=["_dosen"])
    tak_dikenal = sorted(set(pasang["_dosen"]) - set(dosen["Nama"]))
    if tak_dikenal:
        print(f"[!] {len(tak_dikenal)} nama di dosen_cocok tidak ada di Dosen.csv (contoh: {tak_dikenal[:5]})")
    print(f"Paper tanpa dosen_cocok: {int((k['_dosen'].map(len) == 0).sum())}")
    pasang["Unit"] = pasang["_dosen"].map(unit_of)

    # pecahan per prodi: paper dibagi rata ke prodi-prodi penulisnya
    pu = pasang.dropna(subset=["Unit"]).drop_duplicates(["paper_id", "Unit"])
    pu["pecahan"] = 1 / pu.groupby("paper_id")["Unit"].transform("size")
    paper_unit = pu.groupby("Unit").agg(paper_pecahan=("pecahan", "sum"), paper_penuh=("paper_id", "nunique"))

    per_dosen = pasang.groupby("_dosen").agg(n_paper_korpus=("paper_id", "nunique"),
                                             n_riset_2021_2025=("riset_skor", "sum"))
    d = dosen.merge(per_dosen, left_on="Nama", right_index=True, how="left")
    for c in ("n_paper_korpus", "n_riset_2021_2025"):
        d[c] = d[c].fillna(0).astype(int)
    d["ada_paper"] = d["n_paper_korpus"] > 0

    if F_TANPA_GS.exists():
        tanpa = set(baca(F_TANPA_GS)["Nama"].map(bersih))
        d["profil_scholar"] = ~d["Nama"].isin(tanpa)
        print(f"Dosen dengan profil Scholar (325 - dosen_tanpa_scholar): {int(d['profil_scholar'].sum())} dari {len(d)}")
        if F_GS.exists():
            gs = baca(F_GS)
            print(f"  pembanding scholar_penulis.csv: status = {gs['status'].value_counts().to_dict()}")
            nama_gs = {bersih(x) for v in gs["nama_dosen"] for x in re.split(r"[;|]", str(v)) if bersih(x)}
            print(f"  dosen unik di kolom nama_dosen: {len(nama_gs & set(d['Nama']))}")
            beda = sorted(set(d.loc[d["profil_scholar"], "Nama"]) ^ (nama_gs & set(d["Nama"])))
            if beda:
                print(f"  beda antara dua cara hitung: {beda}")
    else:
        d["profil_scholar"] = pd.NA
        print(f"[!] {F_TANPA_GS.name} tidak ada; kolom profil_scholar dikosongkan")

    g = d.groupby("Unit")
    tab = pd.DataFrame({
        "dosen_aktif": g.size(),
        "dosen_ada_paper": g["ada_paper"].sum(),
        "dosen_tanpa_paper": g["ada_paper"].apply(lambda s: int((~s).sum())),
        "dosen_ada_riset_2021_2025": g["n_riset_2021_2025"].apply(lambda s: int((s > 0).sum())),
        "dosen_profil_scholar": g["profil_scholar"].sum() if d["profil_scholar"].notna().all() else pd.NA,
        "median_paper_per_dosen": g["n_paper_korpus"].median(),
        "maks_paper_satu_dosen": g["n_paper_korpus"].max(),
    }).join(paper_unit)
    tab[["paper_pecahan", "paper_penuh"]] = tab[["paper_pecahan", "paper_penuh"]].fillna(0)
    tab["pct_tanpa_paper"] = (100 * tab["dosen_tanpa_paper"] / tab["dosen_aktif"]).round(1)
    tab["porsi_paper_pct"] = (100 * tab["paper_pecahan"] / tab["paper_pecahan"].sum()).round(1)
    tab["porsi_dosen_pct"] = (100 * tab["dosen_aktif"] / tab["dosen_aktif"].sum()).round(1)
    tab["rasio_representasi"] = ((tab["paper_pecahan"] / tab["paper_pecahan"].sum())
                                 / (tab["dosen_aktif"] / tab["dosen_aktif"].sum())).round(2)
    # dosen paling produktif terlibat di berapa persen paper prodinya (rawan: rekam jejak prodi = 1 orang)
    tab["dosen_teratas_terlibat_pct"] = (100 * tab["maks_paper_satu_dosen"] / tab["paper_penuh"]).round(1)
    tab["paper_pecahan"] = tab["paper_pecahan"].round(1)
    tab = tab.sort_values("paper_pecahan", ascending=False)
    tab.index = tab.index.map(singkat)

    total = pd.Series({"dosen_aktif": len(d), "dosen_ada_paper": int(d["ada_paper"].sum()),
                       "dosen_tanpa_paper": int((~d["ada_paper"]).sum()),
                       "dosen_ada_riset_2021_2025": int((d["n_riset_2021_2025"] > 0).sum()),
                       "dosen_profil_scholar": d["profil_scholar"].sum() if d["profil_scholar"].notna().all() else pd.NA,
                       "paper_pecahan": round(paper_unit["paper_pecahan"].sum(), 1),
                       "paper_penuh": len(k),
                       "median_paper_per_dosen": d["n_paper_korpus"].median(),
                       "maks_paper_satu_dosen": d["n_paper_korpus"].max()}, name="TOTAL")
    tab.loc["TOTAL"] = total
    for c in ("dosen_aktif", "dosen_ada_paper", "dosen_tanpa_paper", "dosen_ada_riset_2021_2025",
              "dosen_profil_scholar", "maks_paper_satu_dosen", "paper_penuh"):
        tab[c] = pd.to_numeric(tab[c], errors="coerce").astype("Int64")

    tab.to_csv(OUT / "per_prodi.csv", encoding="utf-8-sig")
    d.sort_values(["Unit", "n_paper_korpus"], ascending=[True, False]).drop(columns=["ada_paper"]) \
        .to_csv(OUT / "daftar_dosen.csv", index=False, encoding="utf-8-sig")

    kol = ["dosen_aktif", "dosen_ada_paper", "dosen_tanpa_paper", "pct_tanpa_paper", "dosen_profil_scholar",
           "paper_pecahan", "porsi_paper_pct", "rasio_representasi", "median_paper_per_dosen",
           "dosen_teratas_terlibat_pct"]
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print("\n" + tab[kol].to_string())
    print(f"\nRingkas: {int(total['dosen_ada_paper'])} dari {len(d)} dosen aktif ({total['dosen_ada_paper'] / len(d):.1%}) "
          f"punya paper di korpus analisis; {int(total['dosen_tanpa_paper'])} tidak.")
    print(f"Output: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()