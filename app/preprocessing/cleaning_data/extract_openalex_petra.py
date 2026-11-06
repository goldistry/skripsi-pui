import pandas as pd
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3] if "__file__" in dir() else Path(r"C:\Users\ASUS\Downloads\TA_Jessica\pcu-research-topic-mapping-main")
DATA_DIR = BASE_DIR / "data" / "publikasi"

OPENALEX_CSV = DATA_DIR / "data_publikasi_terindeks_final.csv"
DOSEN_CSV = BASE_DIR / "data" / "dosen" / "Dosen.csv"
OUTPUT_CSV = DATA_DIR / "openalex_matched_dosen.csv"


def tokenize_name(nama):
    if not isinstance(nama, str):
        return set()
    nama = re.sub(r"[^a-zA-Z\s,]", " ", nama.lower()).replace(",", " ")
    return {k for k in nama.split() if len(k) > 1}


def load_lecturer_tokens():
    df = pd.read_csv(DOSEN_CSV)
    multi, single = [], set()
    for n in df["Nama"].dropna():
        t = tokenize_name(n)
        if len(t) >= 2:
            multi.append(t)
        elif len(t) == 1:
            single.add(next(iter(t)))
    return multi, single


def match_lecturer(penulis_str, multi, single) -> str:
    """Return nama author yg cocok dosen aktif, atau '' kalau tak ada."""
    for p in str(penulis_str).split(";"):
        at = tokenize_name(p)
        if not at:
            continue
        if len(at) >= 2:
            for dt in multi:
                if len(dt & at) >= 2:
                    return p.strip()
        if at & single:
            return p.strip()
    return ""


def main():
    df = pd.read_csv(OPENALEX_CSV, encoding="utf-8")
    multi, single = load_lecturer_tokens()
    print(f"Total publikasi OpenAlex: {len(df)}")
    print(f"Dosen aktif: {len(multi)} nama lengkap + {len(single)} nama 1-kata\n")

    df["_dosen_cocok"] = df["penulis"].apply(lambda p: match_lecturer(p, multi, single))
    cocok = df[df["_dosen_cocok"] != ""]
    tidak = df[df["_dosen_cocok"] == ""]

    print(f"Cocok dosen aktif (disimpan) : {len(cocok)}")
    print(f"TIDAK cocok (dibuang)        : {len(tidak)}")

    cocok.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nDisimpan: {OUTPUT_CSV}")

    # perbandingan dgn merged
    merged_path = DATA_DIR / "data_publikasi_merged.csv"
    if merged_path.exists():
        m = pd.read_csv(merged_path)
        print(f"\n--- PERBANDINGAN ---")
        print(f"OpenAlex cocok dosen : {len(cocok)}")
        print(f"Scopus+Garuda merged : {len(m)}")


if __name__ == "__main__":
    main()