"""
app/preprocessing/cleaning_data/cek_profil_garuda.py   (HANYA MEMBACA, tidak mengubah apa pun)

Mencari dosen yang profil Garuda-nya kemungkinan TERCAMPUR dengan orang lain bernama sama
(kasus Rudy Setiawan & Meilinda: paper Garuda-nya ternyata milik orang dari kampus lain).

Ide: paper yang ada di OpenAlex/Scopus sudah terverifikasi afiliasinya (penulis tercatat berafiliasi Petra).
Paper yang HANYA ada di Garuda belum. Untuk tiap dosen:
  1. centroid SPECTER2 dari paper TERVERIFIKASI dosen itu (OpenAlex/Scopus)
  2. kemiripan tiap paper Garuda-saja ke centroid itu
  3. paper Garuda-saja dianggap 'jauh' kalau kemiripannya di bawah batas. Batas = persentil BATAS_PERSENTIL dari
     kemiripan paper terverifikasi ke centroid paper terverifikasi LAIN milik dosen yang sama (leave-one-out),
     dihitung dari semua dosen -> "sejauh apa paper yang PASTI milik seorang dosen bisa menyimpang dari
     paper-paper lainnya". Relatif, jadi aman walau cosine SPECTER2 terkompresi.
Dosen dicurigai kalau banyak paper Garuda-sajanya 'jauh'. Satu-dua paper jauh itu wajar (dosen menulis di luar
bidang, PkM), jadi yang dicari POLA: proporsi tinggi.

Dosen dengan < MIN_VERIF paper terverifikasi tidak bisa dibandingkan dgn dirinya sendiri -> dibandingkan dgn
centroid paper terverifikasi PRODI-nya (lebih lemah, ditandai terpisah).

Paper yang sudah dikecualikan (tipe / jurnal mahasiswa / atribusi) tidak dihitung.

Output: data/review/cek_profil_garuda_dosen.csv   (ringkasan per dosen, urut paling curiga)
        data/review/cek_profil_garuda_paper.csv   (semua paper Garuda-saja milik dosen yang dicurigai;
                                                   formatnya sama dgn keputusan_atribusi.csv -> baris yang
                                                   diputuskan bisa langsung disalin ke sana)
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

MIN_VERIF = 3              # minimal paper terverifikasi supaya dosen bisa dibandingkan dgn dirinya sendiri
BATAS_PERSENTIL = 5        # batas 'jauh' = persentil ke-5 kemiripan leave-one-out paper terverifikasi
CURIGA_MIN_JAUH = 3        # dosen dicurigai kalau paper Garuda-saja yang jauh >= 3 ...
CURIGA_MIN_PROPORSI = 0.3  # ... DAN proporsinya >= 30% dari paper Garuda-sajanya
SUDAH_DICEK = ["Meilinda", "Rudy Setiawan", "Willyanto", "Dewi Pertiwi", "Ratih Indriyani", "Evelyn", "Felecia",
               "Roy Setiawan"]


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
EMB_NPY = BASE_DIR / "data" / "embedding" / "specter2.npy"
META_CSV = BASE_DIR / "data" / "embedding" / "specter2_meta.csv"
OUT_DOSEN = BASE_DIR / "data" / "review" / "cek_profil_garuda_dosen.csv"
OUT_PAPER = BASE_DIR / "data" / "review" / "cek_profil_garuda_paper.csv"


def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


def pisah(s) -> list:
    return [re.sub(r"\s+", " ", x).strip() for x in re.split(r"[;|]", str(s)) if x.strip()]


def satuan(v: np.ndarray) -> np.ndarray:
    return v / max(np.linalg.norm(v), 1e-9)


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    for kol in ("tipe_dikecualikan", "jurnal_mahasiswa", "atribusi_dikecualikan"):
        if kol in df.columns:
            df = df[~df[kol].map(is_true)]
        elif kol == "atribusi_dikecualikan":
            print("[i] atribusi_dikecualikan belum ada -> paper Rudy Setiawan/Meilinda yang salah masih ikut dihitung.")
    df = df.reset_index(drop=True)

    E = np.load(EMB_NPY)
    meta = pd.read_csv(META_CSV, dtype=str, keep_default_na=False)
    pos = {p: i for i, p in enumerate(meta["paper_id"])}
    df = df[df["paper_id"].isin(pos)].reset_index(drop=True)
    En = E[[pos[p] for p in df["paper_id"]]].astype(np.float32)
    En /= np.maximum(np.linalg.norm(En, axis=1, keepdims=True), 1e-9)

    src = df["sumber"].str.lower()
    terverif = (src.str.contains("openalex") | src.str.contains("scopus")).to_numpy()
    garuda_saja = (src.str.strip() == "garuda").to_numpy()
    kol_doi = next((c for c in df.columns if c.lower() == "doi"), None)
    kol_afil = [c for c in df.columns if re.search(r"affil|afil|institu", c, re.I)]
    print(f"Paper: {len(df)} | terverifikasi (OpenAlex/Scopus): {int(terverif.sum())} | "
          f"Garuda saja: {int(garuda_saja.sum())}")

    per_dosen, per_prodi = {}, {}
    for i, (ds, ps) in enumerate(zip(df["dosen_cocok"].map(pisah), df["prodi"].map(pisah))):
        for d in ds:
            per_dosen.setdefault(d, []).append(i)
        if terverif[i]:
            for p in ps:
                per_prodi.setdefault(p, []).append(i)

    # ── batas 'jauh': leave-one-out paper terverifikasi ke paper terverifikasi lain milik dosen yang sama ──
    loo = []
    for d, idx in per_dosen.items():
        v = [i for i in idx if terverif[i]]
        if len(v) < MIN_VERIF + 1:
            continue
        s = En[v].sum(axis=0)
        for i in v:
            loo.append(float(En[i] @ satuan(s - En[i])))
    batas = float(np.percentile(loo, BATAS_PERSENTIL))
    print(f"Batas 'jauh' (persentil {BATAS_PERSENTIL} dari {len(loo)} kemiripan leave-one-out): {batas:.3f} "
          f"| median {np.median(loo):.3f}")

    # ── per dosen ──
    rows, kandidat = [], []
    c_prodi = {p: satuan(En[idx].sum(axis=0)) for p, idx in per_prodi.items() if len(idx) >= 5}
    for d, idx in per_dosen.items():
        g = [i for i in idx if garuda_saja[i]]
        if not g:
            continue
        v = [i for i in idx if terverif[i]]
        if len(v) >= MIN_VERIF:
            acuan = "paper terverifikasi dosen sendiri"
            c = satuan(En[v].sum(axis=0))
        else:
            ps = [p for p in pisah(df.at[g[0], "prodi"]) if p in c_prodi]
            if not ps:
                continue
            acuan = f"centroid prodi ({ps[0][:30]})"
            c = c_prodi[ps[0]]
        sims = En[g] @ c
        jauh = sims < batas
        r = {"dosen": d, "prodi": df.at[g[0], "prodi"][:60], "n_terverifikasi": len(v), "n_garuda_saja": len(g),
             "n_garuda_jauh": int(jauh.sum()), "proporsi_jauh": round(float(jauh.mean()), 2),
             "sim_median_garuda": round(float(np.median(sims)), 3), "acuan": acuan,
             "sudah_dicek": d in SUDAH_DICEK}
        r["curiga"] = (r["n_garuda_jauh"] >= CURIGA_MIN_JAUH and r["proporsi_jauh"] >= CURIGA_MIN_PROPORSI
                       and not r["sudah_dicek"])
        rows.append(r)
        if r["curiga"]:
            for i, s, j in zip(g, sims, jauh):
                kandidat.append({
                    "dosen_dicek": d, "keputusan": "",
                    "alasan": f"sim {s:.3f} {'JAUH' if j else 'dekat'} (batas {batas:.3f}; acuan: {acuan})",
                    "paper_id": df.at[i, "paper_id"], "dosen_cocok": df.at[i, "dosen_cocok"],
                    "prodi": df.at[i, "prodi"], "sumber": df.at[i, "sumber"], "tahun": df.at[i, "tahun"],
                    "jurnal": df.at[i, "jurnal"] if "jurnal" in df.columns else "",
                    "doi": df.at[i, kol_doi] if kol_doi else "",
                    "afiliasi": " | ".join(df.at[i, k] for k in kol_afil if df.at[i, k].strip()),
                    "judul": df.at[i, "judul"], "title_en": df.at[i, "title_en"], "_sim": s})

    tab = pd.DataFrame(rows).sort_values(["curiga", "n_garuda_jauh", "proporsi_jauh"], ascending=False)
    OUT_DOSEN.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_DOSEN, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 40)
    print(f"\nDosen yang punya paper Garuda-saja: {len(tab)} | dicurigai: {int(tab['curiga'].sum())} "
          f"(>= {CURIGA_MIN_JAUH} paper jauh DAN >= {CURIGA_MIN_PROPORSI:.0%})")
    kol = ["dosen", "prodi", "n_terverifikasi", "n_garuda_saja", "n_garuda_jauh", "proporsi_jauh",
           "sim_median_garuda", "acuan", "sudah_dicek"]
    print("\n25 dosen teratas (urut: dicurigai, jumlah paper jauh):")
    print(tab[kol].head(25).to_string(index=False))
    sudah = tab[tab["sudah_dicek"]]
    if len(sudah):
        print("\nPembanding, dosen yang SUDAH dicek manual (kalau Rudy Setiawan/Meilinda masih tinggi, berarti "
              "atribusi_dikecualikan belum diterapkan):")
        print(sudah[kol].to_string(index=False))

    kp = pd.DataFrame(kandidat)
    if kp.empty:
        print("\nTidak ada dosen yang dicurigai. Profil Garuda tampak bersih.")
        return
    kp = kp.sort_values(["dosen_dicek", "_sim"]).drop(columns="_sim")
    kp.to_csv(OUT_PAPER, index=False, encoding="utf-8-sig")
    print(f"\nPaper Garuda-saja milik dosen yang dicurigai ({len(kp)}): {OUT_PAPER}")
    for d, g in kp.groupby("dosen_dicek", sort=False):
        print(f"\n  {d} ({len(g)} paper Garuda-saja), 5 paling jauh:")
        for _, r in g.head(5).iterrows():
            print(f"     {r['alasan'][:15]:15s} | {r['jurnal'][:30]:30s} | {r['title_en'][:75]}")
    print("\nIsi kolom 'keputusan' (sah / salah_atribusi / ragu), lalu salin barisnya ke keputusan_atribusi.csv "
          "dan jalankan ulang tandai_atribusi.py.")


if __name__ == "__main__":
    main()