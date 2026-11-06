"""
app/analysis/check_single_source.py   (HANYA MEMBACA, tidak mengubah apa pun)

Kenapa ada paper yang cuma ada di 1 sumber (OpenAlex saja / Garuda saja / Scopus saja)?
  A. Profil  : jurnal, tipe, tahun, DOI, abstrak untuk tiap kelompok sumber tunggal
               -> wajar (cakupan indeks memang beda) atau mencurigakan?
  B. Duplikat yang LOLOS merge: paper yang sama tercatat 2x dari sumber berbeda karena
               judulnya beda bahasa (Garuda judul Indonesia, OpenAlex judul Inggris) dan DOI kosong.
               Dicek pakai embedding SPECTER2 (judul+abstrak versi Inggris) + kemiripan title_en,
               hanya untuk pasangan yang punya >= 1 dosen sama dan selisih tahun <= 1.

Output: data/review/eda/cek_duplikat_lintas_sumber.csv
"""

import difflib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

COS_DUPLIKAT = 0.95        # SPECTER2 cosine >= ini -> kemungkinan besar paper yang sama
COS_REVIEW = 0.90          # di antara REVIEW..DUPLIKAT -> perlu dilihat
JUDUL_DUPLIKAT = 0.85      # kemiripan title_en (difflib) >= ini DAN cosine >= COS_ISI_MIN -> kemungkinan sama
COS_ISI_MIN = 0.90


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
EMB_NPY = BASE_DIR / "data" / "embedding" / "specter2.npy"
META_CSV = BASE_DIR / "data" / "embedding" / "specter2_meta.csv"
OUT_CSV = BASE_DIR / "data" / "review" / "eda" / "cek_duplikat_lintas_sumber.csv"


def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


def pisah(s) -> list:
    return [re.sub(r"\s+", " ", x).strip().lower() for x in re.split(r"[;|]", str(s)) if x.strip()]


def norm_judul(s) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", str(s).lower())).strip()


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    if "tipe_dikecualikan" in df.columns:
        df = df[~df["tipe_dikecualikan"].map(is_true)].reset_index(drop=True)
    if "jurnal_mahasiswa" in df.columns:     # keputusan pembimbing: jurnal mahasiswa tidak dipakai
        df = df[~df["jurnal_mahasiswa"].map(is_true)].reset_index(drop=True)
    df["set_sumber"] = df["sumber"].str.lower().str.split("+").map(lambda x: frozenset(s.strip() for s in x))
    kol_j = next((c for c in ("jurnal", "nama_jurnal", "venue") if c in df.columns), None)
    kol_doi = next((c for c in df.columns if c.lower() == "doi"), None)
    tipe_kol = "tipe_norm" if "tipe_norm" in df.columns else "tipe_publikasi"
    pd.set_option("display.width", 200)

    # ── A. PROFIL SUMBER TUNGGAL ──
    print("=" * 90 + "\nA. PROFIL PAPER YANG HANYA ADA DI 1 SUMBER\n" + "=" * 90)
    for s in ("garuda", "openalex", "scopus"):
        g = df[df["set_sumber"] == frozenset([s])]
        if g.empty:
            continue
        ada_doi = (g[kol_doi].str.strip() != "").mean() * 100 if kol_doi else float("nan")
        ada_abs = (g["abstract"].str.strip() != "").mean() * 100
        print(f"\n[{s} saja] {len(g)} paper | ada DOI {ada_doi:.0f}% | ada abstrak {ada_abs:.0f}%")
        print("  tipe : " + ", ".join(f"{k} {v}" for k, v in g[tipe_kol].value_counts().head(4).items()))
        print("  tahun: " + ", ".join(f"{k}:{v}" for k, v in g["tahun"].str[:4].value_counts().sort_index().items()))
        if kol_j:
            print("  10 jurnal/venue teratas:")
            for j, n in g[kol_j].replace("", "(kosong)").value_counts().head(10).items():
                print(f"    {n:4d}  {j[:80]}")

    # ── B. DUPLIKAT LINTAS SUMBER YANG LOLOS MERGE ──
    print("\n" + "=" * 90 + "\nB. KEMUNGKINAN DUPLIKAT LINTAS SUMBER (lolos merge)\n" + "=" * 90)
    E = np.load(EMB_NPY)
    meta = pd.read_csv(META_CSV, dtype=str, keep_default_na=False)
    pos = {p: i for i, p in enumerate(meta["paper_id"])}
    df = df[df["paper_id"].isin(pos)].reset_index(drop=True)
    En = E[[pos[p] for p in df["paper_id"]]].astype(np.float32)
    En /= np.maximum(np.linalg.norm(En, axis=1, keepdims=True), 1e-9)
    tahun = pd.to_numeric(df["tahun"].str[:4], errors="coerce").to_numpy()
    judul_en = df["title_en"].where(df["title_en"].str.strip() != "", df["judul"]).map(norm_judul).tolist()

    per_dosen = defaultdict(list)
    for i, ds in enumerate(df["dosen_cocok"].map(pisah)):
        for d in ds:
            per_dosen[d].append(i)
    dicek, rows = set(), []
    for idx in per_dosen.values():
        for a_i, a in enumerate(idx):
            for b in idx[a_i + 1:]:
                k = (min(a, b), max(a, b))
                if k in dicek:
                    continue
                dicek.add(k)
                if df.at[a, "set_sumber"] & df.at[b, "set_sumber"]:
                    continue            # sumber sama -> sudah ditangani merge / bukan kasus lintas sumber
                if not (np.isnan(tahun[a]) or np.isnan(tahun[b])) and abs(tahun[a] - tahun[b]) > 1:
                    continue
                cos = float(En[a] @ En[b])
                jm = difflib.SequenceMatcher(None, judul_en[a], judul_en[b]).ratio()
                if cos >= COS_REVIEW or jm >= JUDUL_DUPLIKAT:
                    # judul mirip saja tidak cukup (judul generik bisa mirip) -> isi juga harus cukup dekat
                    yakin = cos >= COS_DUPLIKAT or (jm >= JUDUL_DUPLIKAT and cos >= COS_ISI_MIN)
                    status = "kemungkinan_duplikat" if yakin else "review"
                    r = {"status": status, "cos_specter2": round(cos, 4), "mirip_judul_en": round(jm, 3)}
                    for t, i in (("a", a), ("b", b)):
                        r.update({f"{t}_paper_id": df.at[i, "paper_id"], f"{t}_sumber": df.at[i, "sumber"],
                                  f"{t}_tahun": df.at[i, "tahun"], f"{t}_judul": df.at[i, "judul"][:150],
                                  f"{t}_judul_en": df.at[i, "title_en"][:150],
                                  f"{t}_jurnal": df.at[i, kol_j][:80] if kol_j else "",
                                  f"{t}_doi": df.at[i, kol_doi] if kol_doi else "",
                                  f"{t}_tier": f"{df.at[i, 'sinta_tier_historis']}/{df.at[i, 'scopus_tier_akhir']}"})
                    rows.append(r)
    out = pd.DataFrame(rows)
    out["keputusan"] = ""
    print(f"Pasangan dicek (dosen sama, sumber beda, selisih tahun <= 1): {len(dicek)}")
    if out.empty:
        print("Tidak ada kandidat duplikat. Merge aman.")
        return
    out = out.sort_values(["status", "cos_specter2"], ascending=[True, False])
    print(out["status"].value_counts().to_string())
    paper_terlibat = set(out.loc[out["status"] == "kemungkinan_duplikat", "a_paper_id"]) | \
        set(out.loc[out["status"] == "kemungkinan_duplikat", "b_paper_id"])
    print(f"Paper yang terlibat di 'kemungkinan_duplikat': {len(paper_terlibat)}")
    print("\nKombinasi sumber (semua kandidat, termasuk review):")
    print((out["a_sumber"] + "  <->  " + out["b_sumber"]).value_counts().head(8).to_string())
    print("\n15 kandidat teratas:")
    for _, r in out.head(15).iterrows():
        print(f"  [{r['status']}] cos {r['cos_specter2']} judul {r['mirip_judul_en']}")
        print(f"     A {r['a_sumber']:16s} {r['a_tahun']} | {r['a_judul'][:85]}")
        print(f"     B {r['b_sumber']:16s} {r['b_tahun']} | {r['b_judul'][:85]}")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSemua kandidat: {OUT_CSV}")


if __name__ == "__main__":
    main()