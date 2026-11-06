"""
app/preprocessing/cleaning_data/extract_garuda_petra.py

Ambil HANYA publikasi Garuda yang status finalnya Petra (PETRA atau
PETRA_OPENALEX) dari hasil verifikasi. Buang kolom kerja (_status dll),
TAPI pertahankan dosen_cocok / penulis_cocok / cocok_via / prodi / n_prodi
(dipakai untuk analisis per prodi dan merge dengan OpenAlex).

Input : data/publikasi/garuda_openalex_verified.csv (punya kolom _status_final)
Output: data/publikasi/garuda_petra_only_2.csv
"""

import hashlib
from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
DATA_DIR = BASE_DIR / "data" / "publikasi" / "garuda"

INPUT_CSV = DATA_DIR / "garuda_openalex_verified.csv"
OUTPUT_CSV = DATA_DIR / "garuda_petra_only_2.csv"   # nama sama dgn yg dipakai tahap merge-mu

KEEP_STATUS = ["PETRA", "PETRA_OPENALEX"]
DROP_COLS = ["_status", "_alasan", "_status_final", "openalex_petra", "_openalex_note",
             "_oa_dosen_cocok", "_oa_penulis_cocok", "_oa_cocok_via", "_oa_prodi", "_oa_n_prodi"]


def make_stable_id(row):
    """SAMA PERSIS dgn versi lama, supaya paper_id GRD_... tidak berubah
    (keputusan review/dedup yang merujuk paper_id tetap berlaku)."""
    pid = row.get("paper_id")
    if pd.notna(pid) and str(pid).strip() not in ("", "nan"):
        return pid
    basis = f"{str(row.get('judul', '')).lower()}_{row.get('tahun', '')}"
    return "GRD_" + hashlib.md5(basis.encode("utf-8")).hexdigest()[:12]


def main():
    print(f"INPUT : {INPUT_CSV}")
    print(f"OUTPUT: {OUTPUT_CSV}")
    if not INPUT_CSV.exists():
        raise SystemExit("INPUT tidak ada -> jalankan verify_unknown_openalex.py dulu.")

    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    if "_status_final" not in df.columns:
        raise SystemExit("Kolom _status_final tidak ada -> jalankan verify_unknown_openalex.py dulu.")

    df_petra = df[df["_status_final"].isin(KEEP_STATUS)].copy()

    print("=" * 60)
    print("EXTRACT GARUDA PETRA")
    print("=" * 60)
    print(f"Total Garuda       : {len(df)}")
    print(df["_status_final"].value_counts().to_string())
    print(f"\nDiambil (Petra)    : {len(df_petra)}")

    df_petra = df_petra.drop(columns=[c for c in DROP_COLS if c in df_petra.columns])
    df_petra["paper_id"] = df_petra.apply(make_stable_id, axis=1)
    if "n_prodi" in df_petra.columns:
        df_petra["n_prodi"] = pd.to_numeric(df_petra["n_prodi"], errors="coerce").fillna(0).astype(int)

    # paper_id kembar = judul (huruf kecil) + tahun sama -> paper yang sama dari 2 profil.
    # Simpan satu: utamakan yang ada abstrak, lalu yang ada DOI, lalu yang dosennya lebih banyak.
    dup = df_petra["paper_id"].duplicated(keep=False)
    if dup.any():
        filled = lambda c: df_petra[c].fillna("").astype(str).str.strip().ne("") if c in df_petra.columns else False
        df_petra["_rank"] = (filled("abstract").astype(int) * 4 + filled("doi").astype(int) * 2
                             + df_petra.get("n_prodi", 0))
        print(f"\n[i] {int(dup.sum())} baris punya paper_id kembar (paper sama dari 2 profil):")
        for pid, g in df_petra[dup].groupby("paper_id"):
            print(f"    {pid}: {str(g['judul'].iloc[0])[:70]}")
        df_petra = (df_petra.sort_values("_rank", ascending=False, kind="stable")
                            .drop_duplicates("paper_id", keep="first")
                            .sort_index()
                            .drop(columns=["_rank"]))
        print(f"    -> disisakan 1 per paper_id. Total sekarang: {len(df_petra)}")

    if "cocok_via" in df_petra.columns:
        print("\nKecocokan dosen di hasil akhir:")
        for via in ["nama_lengkap", "alias", "satu_kata"]:
            print(f"  - {via:12s}: {df_petra['cocok_via'].astype(str).str.contains(via).sum()}")

    df_petra.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nOutput: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()