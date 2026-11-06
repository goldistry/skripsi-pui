"""
app/preprocessing/cleaning_data/garuda/analisis_verify_garuda.py

Bedah hasil verify: kenapa baris Garuda berakhir BUANG, dan berapa yang sebenarnya
"TIDAK BISA DICEK" (tidak ada di OpenAlex) vs "TERBUKTI BUKAN Petra".
Lalu ambil sampel acak dari kelompok yang tidak bisa dicek untuk dicek manual,
supaya keputusan menerima/membuang kelompok itu berbasis angka.

Tidak mengubah data apa pun.
Output:
  data/review/garuda_verify_breakdown.csv
  data/review/sampel_garuda_tak_terverifikasi.csv   (isi kolom benar_petra: y / n / ?)
"""

from pathlib import Path

import pandas as pd

SAMPLE_PER_GROUP = 15   # 15 dengan sinyal jurnal Petra + 15 tanpa
SEED = 42


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CANDIDATES = [BASE_DIR / "data" / "publikasi" / "garuda" / "garuda_openalex_verified.csv",
              BASE_DIR / "data" / "publikasi" / "garuda_openalex_verified.csv"]
REVIEW_DIR = BASE_DIR / "data" / "review"


def reason(row) -> str:
    if row["_status"] == "PETRA":
        return "PETRA_langsung (afiliasi Petra)"
    note = str(row.get("_openalex_note", ""))
    if "author Petra cocok" in note:
        return "terkonfirmasi OpenAlex"
    if "tidak ditemukan" in note or "TIDAK cukup mirip" in note:
        return "TAK BISA DICEK (tak ada di OpenAlex)"
    if "afiliasinya bukan Petra" in note:
        return "TERBUKTI bukan Petra (OpenAlex)"
    if "tidak ada author" in note:
        return "OpenAlex: tak ada nama dosen"
    return "lainnya"


def main():
    src = next((p for p in CANDIDATES if p.exists()), None)
    if src is None:
        raise SystemExit("garuda_openalex_verified.csv tidak ditemukan di:\n  " + "\n  ".join(map(str, CANDIDATES)))
    print(f"INPUT: {src}\n")
    df = pd.read_csv(src, encoding="utf-8", dtype=str, keep_default_na=False)

    df["alasan_akhir"] = df.apply(reason, axis=1)
    df["jalur_nama"] = df["cocok_via"].replace("", "tak ada")
    df["sinyal_jurnal_petra"] = df["_alasan"].str.contains("sinyal jurnal Petra", na=False)
    sinta = df.get("sinta_tier_historis", pd.Series("", index=df.index)).str.upper()
    df["ber_sinta"] = sinta.str.match(r"^S[1-6]$")

    print("=" * 72)
    print("STATUS FILTER  x  ALASAN AKHIR")
    print("=" * 72)
    tab = pd.crosstab(df["_status"], df["alasan_akhir"], margins=True)
    print(tab.to_string())

    # Kelompok yang TIDAK BISA DICEK tapi nama LENGKAP/alias cocok -> abu-abu
    abu = df[(df["alasan_akhir"].str.startswith("TAK BISA DICEK"))
             & df["jalur_nama"].str.contains("nama_lengkap|alias")]
    print("\n" + "=" * 72)
    print("KELOMPOK ABU-ABU: tak ada di OpenAlex, tapi nama lengkap/alias dosen cocok")
    print("=" * 72)
    print(f"Jumlah                      : {len(abu)}")
    print(f"  - dgn sinyal jurnal Petra : {int(abu['sinyal_jurnal_petra'].sum())}")
    print(f"  - tanpa sinyal jurnal     : {int((~abu['sinyal_jurnal_petra']).sum())}")
    print(f"  - ber-SINTA S1-S6         : {int(abu['ber_sinta'].sum())}  <- yg dipertaruhkan utk Kriteria 1 (A4)")
    print("\nPer status filter:")
    print(abu["_status"].value_counts().to_string())

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    (df.groupby(["_status", "alasan_akhir", "jalur_nama", "sinyal_jurnal_petra"])
       .size().reset_index(name="n")
       .to_csv(REVIEW_DIR / "garuda_verify_breakdown.csv", index=False, encoding="utf-8-sig"))

    # Sampel acak bertingkat utk cek manual
    parts = []
    for flag, g in abu.groupby("sinyal_jurnal_petra"):
        parts.append(g.sample(n=min(SAMPLE_PER_GROUP, len(g)), random_state=SEED))
    if parts:
        s = pd.concat(parts)
        cols = [c for c in ["judul", "penulis", "afiliasi_garuda", "jurnal", "tahun", "link_external",
                            "dosen_cocok", "prodi", "sinyal_jurnal_petra", "_status"] if c in s.columns]
        s = s[cols].copy()
        s["benar_petra"] = ""   # isi: y / n / ?
        s["catatan"] = ""
        out = REVIEW_DIR / "sampel_garuda_tak_terverifikasi.csv"
        s.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\nSampel untuk dicek manual ({len(s)} baris): {out}")
    print(f"Rincian lengkap: {REVIEW_DIR / 'garuda_verify_breakdown.csv'}")


if __name__ == "__main__":
    main()