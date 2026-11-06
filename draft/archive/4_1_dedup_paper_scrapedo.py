"""
Dedup Paper Scholar — merge kolaborasi dosen
=============================================
Jalankan SETELAH scraping selesai (papers_simple.csv sudah ada).

Input  : output/scholar/papers_simple.csv
Output : output/papers_dedup.csv
         output/scholar/papers_dedup.json

Logika dedup:
  - Key unik  : judul (case-insensitive + strip whitespace)
  - Kolaborasi: kalau judul sama muncul di 2+ dosen → merge jadi 1 baris
  - Kolom dosen_terlibat  : "Budi Santoso|Ani Wijaya"   (pipe-separated)
  - Kolom scholar_ids     : "ABC123|DEF456"
  - Kolom posisi_terlibat : "Lecturer|Assistant Professor"
  - Jurusan sengaja tidak disimpan di output ini

CARA PAKAI:
  python dedup_papers.py
  python dedup_papers.py --input output/scholar/papers_simple.csv
  python dedup_papers.py --input output/scholar/papers_simple.csv --output-csv output/papers_dedup.csv
"""

import argparse
import csv
import json
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)

SEP = "|"  # pemisah antar dosen dalam satu kolom

OUTPUT_COLUMNS = [
    "judul",
    "tahun",
    "jumlah_dosen_terlibat",
    "dosen_terlibat",       # "Budi|Ani"
    "scholar_ids",          # "ABC123|DEF456"
    "posisi_terlibat",      # "Lecturer|Lecturer"
    "is_kolaborasi",        # TRUE / FALSE
]


def normalize_title(title: str) -> str:
    """Lowercase + collapse whitespace — untuk key dedup saja, judul asli tetap disimpan."""
    return " ".join(title.lower().split())


def run(input_path: str, output_csv: str, output_json: str):
    # ──────────────────────────────────────────────────────────────
    # 1. Baca CSV
    # ──────────────────────────────────────────────────────────────
    src = Path(input_path)
    if not src.exists():
        log.error(f"File tidak ditemukan: {input_path}")
        return

    with open(src, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    log.info(f"Baris masuk       : {len(rows)}")

    # ──────────────────────────────────────────────────────────────
    # 2. Group by judul (normalized)
    # ──────────────────────────────────────────────────────────────
    # paper_map: normalized_title → akumulasi info
    paper_map: dict[str, dict] = {}

    for row in rows:
        judul_raw = row.get("judul", "").strip()
        if not judul_raw:
            continue

        key = normalize_title(judul_raw)

        if key not in paper_map:
            paper_map[key] = {
                "judul":        judul_raw,  # judul asli dari entri pertama
                "tahun":        row.get("tahun", "").strip(),
                "_dosen":       [],         # list nama dosen (urutan masuk)
                "_scholar_ids": [],         # list scholar_id, paralel dengan _dosen
                "_posisi":      [],         # list posisi, paralel dengan _dosen
            }

        entry = paper_map[key]
        scholar_id = row.get("scholar_id", "").strip()
        nama       = row.get("nama_dosen", "").strip()
        posisi     = row.get("posisi", "").strip()

        # Hindari duplikat dosen yang sama (pakai scholar_id sebagai unique key,
        # fallback ke nama kalau scholar_id kosong)
        unique_key = scholar_id if scholar_id else nama
        existing_keys = [
            sid if sid else dosen
            for sid, dosen in zip(entry["_scholar_ids"], entry["_dosen"])
        ]

        if unique_key not in existing_keys:
            entry["_dosen"].append(nama)
            entry["_scholar_ids"].append(scholar_id)
            entry["_posisi"].append(posisi)

    log.info(f"Judul unik        : {len(paper_map)}")

    # ──────────────────────────────────────────────────────────────
    # 3. Flatten ke format output
    # ──────────────────────────────────────────────────────────────
    deduped = []
    n_kolaborasi = 0

    for entry in paper_map.values():
        n      = len(entry["_dosen"])
        is_kol = n > 1
        if is_kol:
            n_kolaborasi += 1

        deduped.append({
            "judul":                 entry["judul"],
            "tahun":                 entry["tahun"],
            "jumlah_dosen_terlibat": n,
            "dosen_terlibat":        SEP.join(entry["_dosen"]),
            "scholar_ids":           SEP.join(entry["_scholar_ids"]),
            "posisi_terlibat":       SEP.join(entry["_posisi"]),
            "is_kolaborasi":         "TRUE" if is_kol else "FALSE",
        })

    # Sort: kolaborasi dulu, lalu by tahun desc, lalu judul
    deduped.sort(key=lambda x: (
        -int(x["is_kolaborasi"] == "TRUE"),
        -(int(x["tahun"]) if x["tahun"].isdigit() else 0),
        x["judul"].lower(),
    ))

    # ──────────────────────────────────────────────────────────────
    # 4. Simpan output
    # ──────────────────────────────────────────────────────────────
    Path(output_csv).parent.mkdir(exist_ok=True)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(deduped)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(deduped, f, ensure_ascii=False, indent=2)

    # ──────────────────────────────────────────────────────────────
    # 5. Ringkasan
    # ──────────────────────────────────────────────────────────────
    log.info(f"")
    log.info(f"=== Hasil Dedup ===")
    log.info(f"  Baris masuk (raw)     : {len(rows)}")
    log.info(f"  Paper unik            : {len(deduped)}")
    log.info(f"  Duplikat dihapus      : {len(rows) - len(deduped)}")
    log.info(f"  Paper kolaborasi      : {n_kolaborasi}")
    log.info(f"  Paper solo            : {len(deduped) - n_kolaborasi}")
    log.info(f"  Output CSV            : {output_csv}")
    log.info(f"  Output JSON           : {output_json}")


def main():
    parser = argparse.ArgumentParser(
        description="Dedup paper Scholar, merge dosen kolaborasi",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  python dedup_papers.py
  python dedup_papers.py --input output/scholar/papers_simple.csv
        """
    )
    parser.add_argument(
        "--input",
        default="output/scholar/papers_simple.csv",
        help="Path CSV hasil scraping (default: output/scholar/papers_simple.csv)",
    )
    parser.add_argument(
        "--output-csv",
        default="output/scholar/papers_dedup.csv",
        help="Path output CSV (default: output/scholar/papers_dedup.csv)",
    )
    parser.add_argument(
        "--output-json",
        default="output/scholar/papers_dedup.json",
        help="Path output JSON (default: output/scholar/papers_dedup.json)",
    )
    args = parser.parse_args()

    run(args.input, args.output_csv, args.output_json)


if __name__ == "__main__":
    main()