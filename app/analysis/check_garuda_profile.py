"""
app/analysis/cek_profil_garuda.py   (READ ONLY: tidak mengubah file data apa pun)

Paper Garuda yang DIBUANG karena afiliasi profil "Unknown" dan tidak terkonfirmasi Petra di OpenAlex (1.381
paper): berapa yang kemungkinan sebenarnya milik dosen Petra?

Sinyal: PROFIL GARUDA YANG SAMA (kolom penulis_id = ID profil di garuda.../author/view/<ID>).
  A1 kuat   : profil yang sama memuat paper LOLOS (PETRA / PETRA_OPENALEX) dan >= BATAS_RASIO paper profil lolos
              -> profil ini jelas milik dosen tsb, jadi paper lainnya kemungkinan juga miliknya.
  A2 curiga : profil memuat paper lolos, tetapi hanya sebagian kecil (< BATAS_RASIO), atau nama dosen 1 kata
              -> kemungkinan profil gabungan banyak orang bernama sama (mis. profil "Amelia" 75 paper, 1 lolos).
  B  sedang : profil ini tidak punya paper lolos, tetapi dosen yang sama punya profil LAIN yang lolos
              -> bisa profil ganda milik orang yang sama, bisa juga orang lain bernama sama.
  C  lemah  : dosen tsb tidak punya paper Garuda yang lolos di profil mana pun.
              Kolom dosen_tanpa_paper menandai dosen yang tidak punya paper sama sekali di korpus analisis
              (kalau profil itu memang miliknya, seluruh rekam jejaknya terlewat).
Sinyal tambahan untuk A2 dan B (tidak cukup bukti dari profil):
  rekan_penulis_sama : salah satu rekan penulis juga muncul di paper dosen tsb yang sudah ada di korpus analisis
  multi_dosen_petra  : penulisnya mencakup >= 2 dosen Petra (dua kebetulan nama sama sangat jarang)
  jurnal_sama        : terbit di jurnal yang juga dipakai dosen tsb di korpus analisis
  -> sinyal_kuat = rekan_penulis_sama atau multi_dosen_petra; sinyal_sedang = hanya jurnal_sama.
  File cek manual memuat: semua yang sinyal_kuat, sampel N_SAMPEL_SEDANG dari sinyal_sedang, dan sampel
  N_SAMPEL_LEMAH dari tanpa sinyal (untuk memperkirakan berapa yang terlewat di kelompok besar ini).
Peringatan: profil Garuda bisa TERCAMPUR paper orang lain (kasus 2 dosen di buku: 32 dan 22 paper), jadi
kelompok A tetap perlu dicek manual sebelum dianggap milik Petra.

Tambahan per paper:
  sudah_di_korpus      : judul+tahun yang sama sudah ada di corpus_gabungan (masuk lewat OpenAlex/Scopus)
                         -> tidak benar-benar hilang.
  jurnal_mahasiswa     : nama jurnalnya termasuk jurnal tugas akhir mahasiswa -> tetap akan dikecualikan.
  kandidat_hilang      : bukan dua kondisi di atas = paper yang benar-benar tidak terhitung kalau memang milik Petra.

Input : data/publikasi/garuda/garuda_openalex_verified.csv, data/publikasi/final/corpus_gabungan.csv,
        data/publikasi/final/corpus_siap_topik.csv
Output: data/review/rekap_data/garuda_unknown_per_profil.csv (1 baris per paper, urut A-B-C)
        data/review/rekap_data/garuda_unknown_ringkas.csv
        data/review/cek_manual_garuda.csv   <- FILE UNTUK DIISI MANUAL: hanya A1 (kandidat hilang) dan C
                                               (dosen tanpa paper). Kolom cek_manual: ya / ya_luar / bukan / ragu.
                                               Isian yang sudah ada TIDAK ditimpa saat skrip dijalankan ulang.
Cara RUN: python app/analysis/cek_profil_garuda.py
"""

import re
import shutil
from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE = find_base_dir(Path(__file__).resolve())
F_VERIF = BASE / "data" / "publikasi" / "garuda" / "garuda_openalex_verified.csv"
F_GAB = BASE / "data" / "publikasi" / "final" / "corpus_gabungan.csv"
F_KORPUS = BASE / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
OUT = BASE / "data" / "review" / "rekap_data"
F_CEK = BASE / "data" / "review" / "cek_manual_garuda.csv"
URL_PROFIL = "https://garuda.kemdiktisaintek.go.id/author/view/"
KOLOM_ISIAN = ["cek_manual", "bukti"]
F_DOSEN = BASE / "data" / "dosen" / "Dosen.csv"
LOLOS = {"PETRA", "PETRA_OPENALEX"}
BATAS_RASIO = 0.5     # A1 bila >= 50% paper di profil itu lolos
N_SAMPEL_SEDANG = 20  # sampel acak A2/B yang hanya punya sinyal jurnal_sama
N_SAMPEL_LEMAH = 30   # sampel acak A2/B tanpa sinyal
SEED = 42


def baca(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def kunci(judul, tahun):
    return re.sub(r"[^a-z0-9]", "", str(judul).lower())[:120] + "|" + str(tahun).strip()[:4]


def daftar(s):
    return [x.strip() for x in re.split(r"[;|]", str(s)) if x.strip()]


def token_nama(n):
    """Nama -> himpunan token (urutan bebas, 'Harjanti, Dhyah' = 'Dhyah Harjanti'); inisial dibuang."""
    return frozenset(t for t in re.sub(r"[^a-z ]", " ", str(n).lower()).split() if len(t) > 1)


def nama_sama(a, b):
    return len(a & b) >= 2 and (a <= b or b <= a)


def norm_jurnal(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = baca(F_VERIF)
    g["lolos"] = g["_status_final"].isin(LOLOS)

    # profil yang punya paper lolos, dan dosen yang punya profil lolos
    profil_lolos = set(g.loc[g["lolos"], "penulis_id"])
    dosen_lolos = {n for v in g.loc[g["lolos"], "dosen_cocok"] for n in daftar(v)}
    per_profil = g.groupby("penulis_id").agg(n_paper_profil=("judul", "size"), n_lolos_profil=("lolos", "sum"))
    per_profil["rasio_lolos_profil"] = (per_profil["n_lolos_profil"] / per_profil["n_paper_profil"]).round(2)
    dosen = baca(F_DOSEN)
    satu_kata = {n.strip() for n in dosen["Nama"] if len(n.split()) == 1}

    u = g[(g["_status"] == "REVIEW_UNKNOWN") & (g["_status_final"] == "BUANG")].copy()
    print(f"Paper Garuda dibuang, afiliasi Unknown: {len(u)} | dari {u['penulis_id'].nunique()} profil")

    u = u.join(per_profil, on="penulis_id")
    u["nama_1_kata"] = u["dosen_cocok"].map(lambda v: any(n in satu_kata for n in daftar(v)))

    def kelompok(r):
        if r["penulis_id"] in profil_lolos:
            if r["rasio_lolos_profil"] >= BATAS_RASIO and not r["nama_1_kata"]:
                return "A1 kuat: profil sama, mayoritas lolos"
            return "A2 curiga: profil sama, sedikit lolos / nama 1 kata"
        if any(n in dosen_lolos for n in daftar(r["dosen_cocok"])):
            return "B sedang: dosen punya profil lain yang lolos"
        return "C lemah: dosen tidak punya profil yang lolos"

    u["kelompok"] = u.apply(kelompok, axis=1)

    gab = baca(F_GAB)
    di_korpus = set(kunci(j, t) for j, t in zip(gab["judul"], gab["tahun"]))
    if "title_en" in gab.columns:
        di_korpus |= set(kunci(j, t) for j, t in zip(gab["title_en"], gab["tahun"]))
    u["sudah_di_korpus"] = [kunci(j, t) in di_korpus for j, t in zip(u["judul"], u["tahun"])]

    k = baca(F_KORPUS)
    if "jurnal_mahasiswa" in k.columns:
        jm = set(k.loc[k["jurnal_mahasiswa"].str.lower() == "true", "jurnal"].map(norm_jurnal)) - {""}
        u["jurnal_mahasiswa"] = u["jurnal"].map(norm_jurnal).isin(jm)
    else:
        u["jurnal_mahasiswa"] = False
    u["kandidat_hilang"] = ~u["sudah_di_korpus"] & ~u["jurnal_mahasiswa"]
    keluar = pd.Series(False, index=k.index)
    for kol in ("tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan"):
        if kol in k.columns:
            keluar |= k[kol].str.lower() == "true"
    punya = {n for v in k.loc[~keluar, "dosen_cocok"] for n in daftar(v)}
    u["dosen_tanpa_paper"] = u["dosen_cocok"].map(lambda v: all(n not in punya for n in daftar(v)))

    # --- sinyal untuk A2 dan B: rekan penulis, multi dosen Petra, jurnal ---
    ka = k.loc[~keluar]
    rekan, jurnal_dosen = {}, {}
    for v, pen, jr in zip(ka["dosen_cocok"], ka.get("penulis", pd.Series("", index=ka.index)), ka["jurnal"]):
        for dsn in daftar(v):
            td = token_nama(dsn)
            rekan.setdefault(dsn, set()).update(
                t for t in (token_nama(x) for x in daftar(pen)) if len(t) >= 2 and not nama_sama(t, td)
                and not (len(td) == 1 and td <= t))
            if norm_jurnal(jr):
                jurnal_dosen.setdefault(dsn, set()).add(norm_jurnal(jr))

    def sinyal_rekan(r):
        for dsn in daftar(r["dosen_cocok"]):
            td = token_nama(dsn)
            calon = [t for t in (token_nama(x) for x in daftar(r["penulis"])) if len(t) >= 2
                     and not nama_sama(t, td) and not (len(td) == 1 and td <= t)]
            if any(nama_sama(c, kr) for c in calon for kr in rekan.get(dsn, ())):
                return True
        return False

    u["rekan_penulis_sama"] = u.apply(sinyal_rekan, axis=1)
    u["multi_dosen_petra"] = u["dosen_cocok"].map(lambda v: len(daftar(v)) >= 2)
    u["jurnal_sama"] = [any(norm_jurnal(j) in jurnal_dosen.get(dsn, ()) for dsn in daftar(v))
                        for j, v in zip(u["jurnal"], u["dosen_cocok"])]
    u["sinyal"] = "tanpa sinyal"
    u.loc[u["jurnal_sama"], "sinyal"] = "sedang: jurnal sama"
    u.loc[u["rekan_penulis_sama"] | u["multi_dosen_petra"], "sinyal"] = "kuat: rekan penulis / dosen Petra lain"

    ringkas = (u.groupby("kelompok")
                .agg(paper=("judul", "size"), profil=("penulis_id", "nunique"),
                     sudah_di_korpus=("sudah_di_korpus", "sum"), jurnal_mahasiswa=("jurnal_mahasiswa", "sum"),
                     kandidat_hilang=("kandidat_hilang", "sum"), nama_1_kata=("nama_1_kata", "sum"),
                     dosen_tanpa_paper=("dosen_tanpa_paper", "sum")))
    ringkas.loc["TOTAL"] = ringkas.sum()
    ringkas.loc["TOTAL", "profil"] = u["penulis_id"].nunique()
    ringkas.to_csv(OUT / "garuda_unknown_ringkas.csv", encoding="utf-8-sig")
    with pd.option_context("display.width", 200):
        print("\n" + ringkas.to_string())

    ab = u[u["kelompok"].str[:2].isin(["A2", "B "]) & u["kandidat_hilang"]]
    if len(ab):
        t = pd.crosstab(ab["kelompok"].str[:2].str.strip(), ab["sinyal"], margins=True, margins_name="TOTAL")
        print("\nSinyal untuk A2 dan B (kandidat hilang saja):")
        print("  " + t.to_string().replace("\n", "\n  "))
        print(f"  rincian kuat: rekan penulis sama {int(ab['rekan_penulis_sama'].sum())}, "
              f">= 2 dosen Petra {int(ab['multi_dosen_petra'].sum())} (bisa tumpang tindih)")

    a = u[(u["kelompok"].str.startswith("A1")) & u["kandidat_hilang"]]
    if len(a):
        print(f"\nA1 yang benar-benar belum terhitung (prioritas cek manual): {len(a)} paper, "
              f"{a['penulis_id'].nunique()} profil, {a['dosen_cocok'].nunique()} dosen")
        top = (a.groupby(["penulis_id", "dosen_cocok"]).size().sort_values(ascending=False).head(15))
        print("Profil A1:")
        for (pid, dsn), n in top.items():
            info = per_profil.loc[pid]
            print(f"  profil {pid:>9} | {dsn[:45]:45} | {n:3} paper A | profil berisi "
                  f"{int(info['n_paper_profil'])} paper, {int(info['n_lolos_profil'])} lolos")
        print("Contoh judul A1:")
        for _, r in a.head(5).iterrows():
            print(f"  · {r['judul'][:90]} ({r['tahun']}) | {r['jurnal'][:40]}")

    for label, kel in (("B", "B"), ("C", "C")):
        x = u[u["kelompok"].str.startswith(kel) & u["kandidat_hilang"]]
        if len(x):
            top = x["dosen_cocok"].value_counts().head(8)
            print(f"\nKelompok {label}: dosen dengan paper terbanyak -> " +
                  "; ".join(f"{d} ({n})" for d, n in top.items()))
    c = u[u["kelompok"].str.startswith("C") & u["dosen_tanpa_paper"]]
    if len(c):
        print(f"C dengan dosen yang tidak punya paper di korpus: {len(c)} paper, {c['dosen_cocok'].nunique()} dosen: "
              + "; ".join(sorted(c["dosen_cocok"].unique())[:15]))

    kol = ["kelompok", "kandidat_hilang", "sudah_di_korpus", "jurnal_mahasiswa", "penulis_id", "n_paper_profil",
           "n_lolos_profil", "rasio_lolos_profil", "nama_1_kata", "dosen_tanpa_paper", "sinyal",
           "rekan_penulis_sama", "multi_dosen_petra", "jurnal_sama", "dosen_cocok", "prodi", "judul", "tahun", "jurnal", "penulis", "link_external"]
    u.sort_values(["kelompok", "penulis_id", "tahun"])[[c for c in kol if c in u.columns]] \
        .to_csv(OUT / "garuda_unknown_per_profil.csv", index=False, encoding="utf-8-sig")
    print(f"\nOutput: {(OUT / 'garuda_unknown_per_profil.csv').relative_to(BASE)}")
    tulis_file_cek(u)


def tulis_file_cek(u):
    """File isian manual. Jawaban lama dipertahankan (dicocokkan lewat penulis_id + judul + tahun)."""
    pilih = ((u["kelompok"].str.startswith("A1") & u["kandidat_hilang"])
             | (u["kelompok"].str.startswith("C") & u["dosen_tanpa_paper"]))
    c = u[pilih].copy()
    c["prioritas"] = c["kelompok"].str[:2].str.strip()

    ab = u[u["kelompok"].str[:2].isin(["A2", "B "]) & u["kandidat_hilang"]]
    kuat = ab[ab["sinyal"].str.startswith("kuat")].copy()
    kuat["prioritas"] = "AB-kuat"
    sed = ab[ab["sinyal"].str.startswith("sedang")]
    sed = sed.sample(min(N_SAMPEL_SEDANG, len(sed)), random_state=SEED).copy()
    sed["prioritas"] = "AB-sedang (sampel)"
    lem = ab[ab["sinyal"] == "tanpa sinyal"]
    lem = lem.sample(min(N_SAMPEL_LEMAH, len(lem)), random_state=SEED).copy()
    lem["prioritas"] = "AB-tanpa sinyal (sampel)"
    print(f"\nPopulasi A2+B untuk perkiraan: kuat {int(ab['sinyal'].str.startswith('kuat').sum())} (dicek semua), "
          f"sedang {int(ab['sinyal'].str.startswith('sedang').sum())} (sampel {len(sed)}), "
          f"tanpa sinyal {int((ab['sinyal'] == 'tanpa sinyal').sum())} (sampel {len(lem)})")
    c = pd.concat([c, kuat, sed, lem])
    c["url_profil_garuda"] = URL_PROFIL + c["penulis_id"]
    c["_k"] = c["penulis_id"] + "|" + [kunci(j, t) for j, t in zip(c["judul"], c["tahun"])]
    for kol in KOLOM_ISIAN:
        c[kol] = ""
    n_lama = 0
    if F_CEK.exists():
        lama = baca(F_CEK)
        if {"penulis_id", "judul", "tahun"}.issubset(lama.columns):
            lama["_k"] = lama["penulis_id"] + "|" + [kunci(j, t) for j, t in zip(lama["judul"], lama["tahun"])]
            isi = lama.set_index("_k")[[k for k in KOLOM_ISIAN if k in lama.columns]]
            isi = isi[(isi != "").any(axis=1)]
            for kol in isi.columns:
                c[kol] = c["_k"].map(isi[kol]).fillna("")
            n_lama = int((c[KOLOM_ISIAN] != "").any(axis=1).sum())
            hilang = set(isi.index) - set(c["_k"])
            if hilang:
                print(f"[!] {len(hilang)} isian lama tidak cocok lagi dengan baris mana pun (data berubah?)")
    kol = (KOLOM_ISIAN + ["prioritas", "sinyal", "dosen_cocok", "prodi", "judul", "tahun", "jurnal", "penulis",
                          "link_external", "url_profil_garuda", "penulis_id", "n_paper_profil", "n_lolos_profil"])
    c = c.sort_values(["prioritas", "dosen_cocok", "penulis_id", "tahun"])[kol]
    if F_CEK.exists():
        shutil.copy2(F_CEK, F_CEK.with_suffix(".BAK.csv"))     # cadangan sebelum ditulis ulang
    c.to_csv(F_CEK, index=False, encoding="utf-8-sig")
    print(f"File isian manual: {F_CEK.relative_to(BASE)} | {len(c)} baris "
          f"({c['prioritas'].value_counts().to_dict()}) | "
          f"isian lama dipertahankan: {n_lama}")


if __name__ == "__main__":
    main()