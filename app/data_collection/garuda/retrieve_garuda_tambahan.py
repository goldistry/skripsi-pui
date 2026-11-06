"""
retrieve_garuda_tambahan.py

Scrape Garuda TAMBAHAN saja, tanpa mengulang 325 dosen:
  (a) alias nama publikasi dari data/dosen/dosen_alias.csv (mis. 'Willyanto Anggono')
  (b) [opsional] dosen bernama 1 kata, untuk menangkap profil bernama dobel
      ('Yulia Yulia', 'Meilinda Meilinda') yang dulu terlewat karena filter nama
      waktu itu wajib persis sama.

- Profil Garuda yang ID-nya SUDAH ada di data lama dilewati (tidak di-fetch ulang).
- Hasil baru digabung ke master lama -> file master BARU. Master lama tidak diubah.
- Auto-resume: target yang sudah selesai dicatat di log, jadi aman kalau terputus.

Profil yang terambil di sini masih luas(bs jd masih bkn dosene petra). Penentuan Petra/bukan tetap
dilakukan di filter_garuda_petra -> verify_unknown_openalex -> extract (seperti biasa).
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrieve_garudaData as rg          # noqa: E402  (fungsi scraping yang sama, versi diperbaiki)

if not hasattr(rg, "name_tokens"):
    raise SystemExit(
        f"retrieve_garudaData.py yang terbaca masih VERSI LAMA:\n  {rg.__file__}\n"
        "Ganti dengan versi yang sudah diperbaiki (ada baris 'from dosen_matcher import name_tokens')."
    )

UTILS_DIR = rg.BASE_DIR / "app" / "utils"
sys.path.insert(0, str(UTILS_DIR))
try:
    from dosen_matcher import name_tokens  # noqa: E402
except ModuleNotFoundError:
    raise SystemExit(f"dosen_matcher.py tidak ada di {UTILS_DIR}")

BASE_DIR = rg.BASE_DIR
OUT_DIR = rg.OUTPUT_DIR
ALIAS_CSV = BASE_DIR / "data" / "dosen" / "dosen_alias.csv"

MASTER_LAMA = OUT_DIR / "MASTER_GARUDA_SINTA_FINAL_20260928_1346.csv"   # <-- sesuaikan kalau beda
TEMP_LAMA = OUT_DIR / "master_garuda_temp.csv"                          # data mentah run lama (kalau masih ada)
TAMBAHAN_CSV = OUT_DIR / "garuda_tambahan_temp.csv"
LOG_TAMBAHAN = OUT_DIR / "log_garuda_tambahan.txt"

SCAN_ULANG_NAMA_1_KATA = False   # False = cuma alias (jauh lebih cepat)

COLUMN_ORDER = [
    "paper_id", "judul", "penulis", "penulis_id", "afiliasi_garuda",
    "tahun", "tgl_publikasi", "total_kutipan", "abstract", "doi",
    "link_external", "jurnal", "penerbit", "scopus_tier_akhir",
    "scopus_rata_rata_q", "scopus_detail_bidang", "sinta_tier_historis",
    "tipe_publikasi", "tipe_sumber", "issn_l", "issn_all",
    "volume", "issue", "category_bahasa", "scraped_at",
]


def paper_key(df):
    """Kunci duplikat: judul dinormalisasi + tahun (4 digit)."""
    judul = (df["judul"].astype(str).str.lower()
             .str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip())
    tahun = df["tahun"].astype(str).str.extract(r"(\d{4})")[0].fillna("")
    return judul + "|" + tahun


def existing_profile_ids():
    ids = set()
    for f in [MASTER_LAMA, TEMP_LAMA, TAMBAHAN_CSV]:
        if f.exists():
            s = pd.read_csv(f, usecols=["penulis_id"], dtype=str)["penulis_id"].dropna()
            ids |= set(s.str.strip())
    return ids


def build_targets():
    targets = []
    if ALIAS_CSV.exists():
        al = pd.read_csv(ALIAS_CSV)
        for alias in al["alias_publikasi"].dropna().astype(str).str.strip():
            targets.append({"label": f"alias:{alias}",
                            "search": rg.format_nama_pencarian(alias),
                            "target": alias})
    else:
        print(f"[!] {ALIAS_CSV} tidak ada -> tidak ada alias yang dicari")

    if SCAN_ULANG_NAMA_1_KATA:
        dosen = pd.read_csv(rg.DOSEN_FILE_PATH)
        for nama in dosen["Nama"].dropna().astype(str).str.strip():
            if len(name_tokens(nama)) == 1:
                targets.append({"label": f"1kata:{nama}", "search": nama, "target": nama})
    return targets


def scrape_tambahan():
    print(f"[*] BASE_DIR    : {BASE_DIR}")
    print(f"[*] Master lama : {MASTER_LAMA}")
    if not MASTER_LAMA.exists():
        # Tanpa master lama, semua profil dianggap baru -> scraping ulang besar-besaran + dobel.
        raise SystemExit("Master lama tidak ditemukan di path di atas. Cek nama file / folder dulu.")

    done = set()
    if LOG_TAMBAHAN.exists():
        done = {l.strip() for l in LOG_TAMBAHAN.read_text(encoding="utf-8").splitlines() if l.strip()}

    known = existing_profile_ids()
    targets = build_targets()
    print(f"[*] Profil Garuda yang sudah dikenal: {len(known)}")
    print(f"[*] Target pencarian: {len(targets)} ({sum(t['label'].startswith('alias') for t in targets)} alias)")

    for i, t in enumerate(targets, start=1):
        if t["label"] in done:
            print(f"[{i}/{len(targets)}] SKIP (sudah): {t['label']}")
            continue

        print(f"\n[{i}/{len(targets)}] {t['label']}  (query: '{t['search']}')")
        profiles = rg.fetch_all_garuda_ids_broad(t["search"], t["target"])
        baru = [p for p in profiles if str(p["id"]).strip() not in known]
        print(f"  -> {len(profiles)} profil lolos filter, {len(baru)} BARU")

        rows = []
        for p in baru:
            docs = rg.fetch_garuda_documents(p)
            rows.extend(docs)
            known.add(str(p["id"]).strip())
            print(f"  -> {len(docs)} dokumen dari profil {p['id']} ({str(p['afiliasi_tercatat'])[:30]})")
            time.sleep(1)

        if rows:
            df = pd.DataFrame(rows).reindex(columns=COLUMN_ORDER)
            df.to_csv(TAMBAHAN_CSV, mode="a", header=not TAMBAHAN_CSV.exists(),
                      index=False, encoding="utf-8")

        with open(LOG_TAMBAHAN, "a", encoding="utf-8") as f:
            f.write(t["label"] + "\n")


def gabung_ke_master(master_lama=MASTER_LAMA, tambahan=TAMBAHAN_CSV, out_dir=OUT_DIR):
    if not tambahan.exists():
        print("\nTidak ada dokumen tambahan. Master lama tetap dipakai.")
        return None

    lama = pd.read_csv(master_lama, dtype=str, keep_default_na=False)
    baru = pd.read_csv(tambahan, dtype=str, keep_default_na=False)

    baru["_key"] = paper_key(baru)
    baru["_petra"] = baru["afiliasi_garuda"].str.lower().str.contains("petra|pcu")
    baru = (baru.sort_values("_petra", ascending=False, kind="stable")
                .drop_duplicates("_key", keep="first"))

    kunci_lama = set(paper_key(lama))
    tambah = baru[~baru["_key"].isin(kunci_lama)].drop(columns=["_key", "_petra"])
    n_sudah_ada = len(baru) - len(tambah)

    hasil = pd.concat([lama, tambah], ignore_index=True)
    out = out_dir / f"MASTER_GARUDA_SINTA_FINAL_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    hasil.to_csv(out, index=False, encoding="utf-8")

    print("\n" + "=" * 60)
    print("GABUNG KE MASTER")
    print("=" * 60)
    print(f"Master lama                 : {len(lama)}")
    print(f"Dokumen tambahan (unik)     : {len(baru)}")
    print(f"  - sudah ada di master lama: {n_sudah_ada}")
    print(f"  - benar-benar baru        : {len(tambah)}")
    print(f"Master baru                 : {len(hasil)}")
    print(f"File: {out}")
    print("Berikutnya: arahkan GARUDA_CSV di filter_garuda_petra.py ke file ini.")
    return out


if __name__ == "__main__":
    scrape_tambahan()
    gabung_ke_master()