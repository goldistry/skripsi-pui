"""
app/preprocessing/cleaning_data/filter_garuda_petra.py

Filter publikasi Garuda untuk keterkaitan Petra (PENDING ACC pembimbing).

Pencocokan nama pakai modul bersama app/utils/dosen_matcher.py
(Dosen.csv + dosen_alias.csv, gelar dibuang, aturan nama 1 kata konsisten).

PRINSIP: pisahkan bukti KEPENULISAN vs bukti TEMPAT TERBIT.
  - Bukti kepenulisan (KUAT): afiliasi profil Garuda menyebut Petra.
  - Bukti venue (LEMAH): terbit di jurnal Petra (penerbit/ISSN/nama jurnal).
    Jurnal Petra menerima penulis luar, jadi ini BUKAN bukti penulisnya Petra.

Aturan cap:
  PETRA          : nama cocok (lengkap/alias/1 kata) + afiliasi Petra
  REVIEW_UNKNOWN : nama cocok + afiliasi Unknown/kosong      -> dicek OpenAlex (verify)
  REVIEW_LAIN    : nama lengkap/alias cocok + afiliasi non-Petra/ambigu -> dicek OpenAlex
                   ATAU nama 1 kata cocok + cuma sinyal jurnal Petra
  BUANG          : tak ada penulis cocok, ATAU nama 1 kata + afiliasi jelas bukan Petra

Kolom tambahan (supaya skema sama dgn OpenAlex): dosen_cocok, penulis_cocok,
cocok_via, prodi, n_prodi. Untuk baris REVIEW, isinya masih KANDIDAT;
verify_unknown_openalex yang memastikan.

Catatan kredit dosen: kalau paper punya kecocokan nama lengkap/alias, dosen
bernama 1 kata di paper yang sama TIDAK ikut dikreditkan (afiliasi profil Garuda
belum tentu milik penulis 1 kata itu -> rawan namesake).

Output: TIDAK menghapus. Menandai _status + _alasan, simpan per kategori.
"""

import re
import sys
from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    """Naik folder sampai ketemu data/dosen/Dosen.csv (root proyek)."""
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
DATA_DIR = BASE_DIR / "data" / "publikasi" / "garuda"
REVIEW_DIR = BASE_DIR / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

DOSEN_CSV = BASE_DIR / "data" / "dosen" / "Dosen.csv"
ALIAS_CSV = BASE_DIR / "data" / "dosen" / "dosen_alias.csv"
JURNAL_PETRA_CSV = DATA_DIR / "jurnal_internal_petra.csv"
OUTPUT_CSV = DATA_DIR / "garuda_filtered_status.csv"

# None = otomatis pakai MASTER_GARUDA_SINTA_FINAL_*.csv TERBARU di data/publikasi
# (jadi setelah scrape tambahan, tak perlu ganti nama file manual).
GARUDA_CSV = None

sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from dosen_matcher import DosenMatcher, is_petra_affiliation_text  # noqa: E402


# ── Utilitas ──────────────────────────────────────────────────────────────
def latest_master() -> Path:
    files = sorted(DATA_DIR.glob("MASTER_GARUDA_SINTA_FINAL_*.csv"))
    if not files:
        raise SystemExit(f"Tidak ada MASTER_GARUDA_SINTA_FINAL_*.csv di {DATA_DIR}")
    return files[-1]


def normalize(s) -> str:
    if not isinstance(s, str):
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]", " ", s.lower())).strip()


def issn_set_from(s) -> set:
    if not isinstance(s, str):
        return set()
    return {t.replace("-", "").lower() for t in re.findall(r"\d{4}-?\d{3}[\dxX]", s)}


def load_petra_journals():
    if not JURNAL_PETRA_CSV.exists():
        print(f"[!] {JURNAL_PETRA_CSV} tidak ada -> sinyal jurnal Petra dimatikan")
        return set(), set()
    df = pd.read_csv(JURNAL_PETRA_CSV)
    issn = set()
    for col in ["p_issn", "e_issn"]:
        if col in df.columns:
            for v in df[col].dropna():
                c = str(v).replace("-", "").lower().strip()
                if c and c not in ("0", "nan"):
                    issn.add(c)
    nama = set()
    if "nama_jurnal" in df.columns:
        nama = {normalize(n) for n in df["nama_jurnal"].dropna() if len(normalize(n)) >= 6}
    return issn, nama


def journal_name_match(jurnal, petra_journal_names) -> bool:
    """Nama jurnal (dinormalisasi) harus SAMA PERSIS dengan jurnal Petra."""
    j = normalize(jurnal)
    return len(j) >= 6 and j in petra_journal_names


# ── Klasifikasi ───────────────────────────────────────────────────────────
def classify(row, matcher, petra_issn, petra_journal_names):
    """Return (status, alasan, daftar_hit_yang_dikreditkan)."""
    afil = str(row.get("afiliasi_garuda", "") or "")
    afil_low = afil.lower().strip()

    # KUAT: bukti kepenulisan
    sig_authorship = is_petra_affiliation_text(afil)
    is_unknown = ("unknown" in afil_low) or afil_low in ("", "-", "nan")

    # LEMAH: bukti venue (tempat terbit) -- tidak dipakai untuk cap PETRA
    pen = str(row.get("penerbit", "") or "").lower()
    sig_venue = (("petra" in pen)
                 or bool(issn_set_from(row.get("issn_all", "")) & petra_issn)
                 or journal_name_match(row.get("jurnal", ""), petra_journal_names))
    venue_note = " [+sinyal jurnal Petra]" if sig_venue else ""

    hits = matcher.match_authors(row.get("penulis", ""))
    full = [h for h in hits if not h["perlu_afiliasi"]]   # nama lengkap / alias
    mono = [h for h in hits if h["perlu_afiliasi"]]       # nama 1 kata

    if full:
        if sig_authorship:
            return "PETRA", "nama lengkap/alias cocok + afiliasi Petra", full
        if is_unknown:
            return "REVIEW_UNKNOWN", "nama lengkap/alias cocok, afiliasi Unknown" + venue_note, full
        return ("REVIEW_LAIN",
                f"nama lengkap/alias cocok, afiliasi non-Petra/ambigu ({afil[:40]})" + venue_note, full)

    if mono:
        if sig_authorship:
            return "PETRA", "nama 1 kata cocok + afiliasi Petra", mono
        if is_unknown:
            return "REVIEW_UNKNOWN", "nama 1 kata cocok, afiliasi Unknown" + venue_note, mono
        if sig_venue:
            return "REVIEW_LAIN", "nama 1 kata cocok, hanya sinyal jurnal Petra (rawan namesake)", mono
        return "BUANG", f"nama 1 kata cocok, afiliasi bukan Petra ({afil[:40]})", []

    return "BUANG", "tidak ada penulis cocok Dosen.csv/alias", []


def hit_columns(hits) -> dict:
    prodi = sorted({h["unit"] for h in hits if h.get("unit")})
    return {
        "dosen_cocok": "; ".join(sorted({h["nama_dosen"] for h in hits})),
        "penulis_cocok": "; ".join(sorted({h["penulis"] for h in hits})),
        "cocok_via": "; ".join(sorted({h["via"] for h in hits})),
        "prodi": "; ".join(prodi),
        "n_prodi": len(prodi),
    }


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    garuda_csv = Path(GARUDA_CSV) if GARUDA_CSV else latest_master()
    print("=" * 60)
    print("FILTER GARUDA -> PETRA")
    print("=" * 60)
    print(f"INPUT : {garuda_csv}")
    print(f"OUTPUT: {OUTPUT_CSV}")

    df = pd.read_csv(garuda_csv, encoding="utf-8")
    matcher = DosenMatcher(DOSEN_CSV, ALIAS_CSV)
    petra_issn, petra_journal_names = load_petra_journals()
    print(f"Total publikasi Garuda : {len(df)}")
    print(f"ISSN jurnal Petra      : {len(petra_issn)} | nama jurnal Petra: {len(petra_journal_names)}")

    statuses, reasons, extra = [], [], []
    for _, row in df.iterrows():
        s, r, hits = classify(row, matcher, petra_issn, petra_journal_names)
        statuses.append(s)
        reasons.append(r)
        extra.append(hit_columns(hits))
    df["_status"] = statuses
    df["_alasan"] = reasons
    df = pd.concat([df.drop(columns=[c for c in extra[0] if c in df.columns]),
                    pd.DataFrame(extra, index=df.index)], axis=1)

    print("\n--- HASIL ---")
    print(df["_status"].value_counts().to_string())
    print("\nRingkasan:")
    print(f"  PETRA (afiliasi Petra) : {(df['_status'] == 'PETRA').sum()}")
    print(f"  REVIEW (cek OpenAlex)  : {df['_status'].isin(['REVIEW_UNKNOWN', 'REVIEW_LAIN']).sum()}")
    print(f"  BUANG                  : {(df['_status'] == 'BUANG').sum()}")

    petra = df[df["_status"] == "PETRA"]
    print("\nPETRA menurut jalur kecocokan:")
    for via in ["nama_lengkap", "alias", "satu_kata"]:
        print(f"  - {via:12s}: {petra['cocok_via'].str.contains(via, na=False).sum()}")
    dialihkan = df["_alasan"].str.contains("sinyal jurnal Petra", na=False)
    print(f"\n  -> Venue-only (dulu berpotensi salah-PETRA), kini di REVIEW: {int(dialihkan.sum())}")

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    cols = ["paper_id", "judul", "penulis", "afiliasi_garuda", "penerbit", "jurnal",
            "issn_all", "tahun", "dosen_cocok", "cocok_via", "prodi", "_status", "_alasan"]
    cols = [c for c in cols if c in df.columns]
    for status, fname in [
        ("PETRA", "garuda_status_petra.csv"),
        ("REVIEW_UNKNOWN", "garuda_status_review_unknown.csv"),
        ("REVIEW_LAIN", "garuda_status_review_lain.csv"),
        ("BUANG", "garuda_status_buang.csv"),
    ]:
        sub = df[df["_status"] == status]
        if not sub.empty:
            sub[cols].to_csv(REVIEW_DIR / fname, index=False, encoding="utf-8")

    print(f"\nOutput: {OUTPUT_CSV}")
    print(f"Per kategori: {REVIEW_DIR}/garuda_status_*.csv")


if __name__ == "__main__":
    main()