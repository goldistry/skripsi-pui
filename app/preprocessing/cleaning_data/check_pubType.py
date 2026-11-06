"""
app/preprocessing/cleaning_data/check_pubType.py   (HANYA MEMBACA, tidak mengubah apa pun)

Hitung tipe publikasi di corpus_siap_topik.csv dan tampilkan bahan untuk memutuskan:
  1. jumlah per tipe asli & per tipe dinormalisasi (huruf kecil, spasi -> '-')
  2. per tipe: berapa yang layak_topik_final, berapa punya tier (kolom *tier*/*quartile*), sumber data
  3. contoh judul utk tipe yang meragukan (erratum, peer-review, preprint, journal)
  4. erratum/preprint/peer-review: apakah judulnya KEMBAR dengan paper lain di korpus?
     (erratum biasanya 'Erratum: <judul paper asli>', preprint sering punya versi terbit)
Output rincian: data/review/cek_tipe_publikasi.csv
"""

import re
from pathlib import Path

import pandas as pd

TIPE_RAGU = ["erratum", "peer-review", "preprint", "journal"]


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
OUT_CSV = BASE_DIR / "data" / "review" / "cek_tipe_publikasi.csv"


def norm_tipe(t: str) -> str:
    return re.sub(r"[\s_]+", "-", str(t).strip().lower())


def norm_judul(t: str) -> str:
    t = re.sub(r"^\s*(erratum|corrigendum|correction)\s*(to|:|-)?\s*", "", str(t), flags=re.I)
    return re.sub(r"[^a-z0-9]", "", t.lower())


def cari_kolom_tipe(df: pd.DataFrame) -> str:
    """Kolom yang paling banyak berisi nilai seperti article/conference-paper/erratum."""
    kenal = {"article", "book-chapter", "conference-paper", "erratum", "journal", "peer-review", "preprint",
             "review", "book", "proceedings"}
    skor = {c: df[c].map(norm_tipe).isin(kenal).sum() for c in df.columns}
    kol = max(skor, key=skor.get)
    if skor[kol] == 0:
        raise SystemExit("Kolom tipe publikasi tidak ditemukan.")
    return kol


def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    kol = cari_kolom_tipe(df)
    df["_tipe"] = df[kol].map(norm_tipe).replace("", "(kosong)")
    print(f"Korpus: {len(df)} paper | kolom tipe: '{kol}'\n")

    print("=== Tipe ASLI ===")
    print(df[kol].replace("", "(kosong)").value_counts().to_string())

    # kolom pendukung (kalau ada)
    kol_tier = [c for c in df.columns if re.search(r"tier|quartile|kuartil", c, re.I)
                and not c.endswith(("_asli", "_catatan", "_via", "_sumber"))]
    kol_sumber = [c for c in df.columns if re.fullmatch(r"(sumber|source|sumber_data|asal)", c, re.I)]
    ring = df.groupby("_tipe").agg(jumlah=("paper_id", "size"),
                                   layak_topik_final=("layak_topik_final", lambda s: int(s.map(is_true).sum())))
    for c in kol_tier:
        punya = df[c].str.strip().ne("") & ~df[c].str.lower().isin(["unranked", "tidak ditemukan", "nan", "none"])
        ring[f"ada_{c}"] = punya.groupby(df["_tipe"]).sum().astype(int)
    print("\n=== Tipe DINORMALISASI (+ layak topik & punya tier) ===")
    print(ring.sort_values("jumlah", ascending=False).to_string())
    for c in kol_sumber:
        print(f"\n=== Tipe x {c} ===")
        print(pd.crosstab(df["_tipe"], df[c]).to_string())

    # judul kembar
    df["_nj"] = df["judul"].map(norm_judul)
    hitung = df["_nj"].value_counts()
    df["judul_kembar_lain"] = df["_nj"].map(lambda j: bool(j) and hitung.get(j, 0) > 1)
    tipe_kembar = {}
    for j, g in df[df["judul_kembar_lain"]].groupby("_nj"):
        for i in g.index:
            tipe_kembar[i] = "; ".join(f"{r['paper_id']}({r['_tipe']})" for k, r in g.iterrows() if k != i)
    df["kembar_dengan"] = pd.Series(tipe_kembar)

    rows = []
    for t in TIPE_RAGU:
        sub = df[df["_tipe"] == t]
        if sub.empty:
            continue
        n_k = int(sub["judul_kembar_lain"].sum())
        print(f"\n=== {t}: {len(sub)} paper | judul kembar dgn paper lain: {n_k} ===")
        for _, r in sub.head(15).iterrows():
            print(f"  {r['paper_id']} | {r['judul'][:95]}")
            if r["judul_kembar_lain"]:
                print(f"      -> kembar dengan: {r['kembar_dengan']}")
        if len(sub) > 15:
            print(f"  ... (+{len(sub) - 15}, lihat CSV)")
        for _, r in sub.iterrows():
            d = {"paper_id": r["paper_id"], "tipe": t, "judul": r["judul"],
                 "layak_topik_final": r["layak_topik_final"], "kembar_dengan": r["kembar_dengan"] or ""}
            for c in kol_tier + kol_sumber:
                d[c] = r[c]
            d["abstrak_awal"] = str(r.get("abstract", ""))[:200]
            rows.append(d)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nRincian tipe meragukan: {OUT_CSV}")


if __name__ == "__main__":
    main()