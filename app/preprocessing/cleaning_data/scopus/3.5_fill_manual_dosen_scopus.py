"""
app/preprocessing/cleaning_data/scopus/fill_manual_dosen_scopus.py

Isi dosen/prodi untuk baris Scopus PETRA yang dosennya belum teridentifikasi
(hasil review manual yang penulis lengkapnya tidak ada di OpenAlex).

Cara pakai (2 kali jalan):
  1) Jalan pertama  -> membuat template data/review/scopus_manual_dosen.csv
                       berisi baris-baris yang perlu diisi.
  2) Isi kolom 'dosen_cocok' di template:
       - nama dosen seperti tertulis di paper juga boleh ('Flora D. Floris',
         'Togar W. S. PANJAITAN', 'Prabowo Yudha Erik'); dicocokkan otomatis ke Dosen.csv
         (minimal 2 kata sama, inisial & gelar diabaikan, urutan bebas, alias ikut dipakai)
       - lebih dari satu dosen: pisahkan dengan ';' atau ','
       - tulis BUANG kalau ternyata tidak ada dosen aktif Petra yang bisa disebut
       - kosongkan kalau belum sempat (baris itu dibiarkan apa adanya)
  3) Jalan kedua    -> mengisi dosen_cocok / prodi di scopus_final_status.csv
                       (backup dibuat dulu). Setelah itu jalankan extract_scopus_petra.py.
"""

import re
import sys
from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CANDIDATES = [BASE_DIR / "data" / "publikasi" / "scopus" / "scopus_final_status.csv",
              BASE_DIR / "data" / "publikasi" / "scopus_final_status.csv"]
FINAL_CSV = next((p for p in CANDIDATES if p.exists()), None)
TEMPLATE_CSV = BASE_DIR / "data" / "review" / "scopus_manual_dosen.csv"
DOSEN_CSV = BASE_DIR / "data" / "dosen" / "Dosen.csv"
ALIAS_CSV = BASE_DIR / "data" / "dosen" / "dosen_alias.csv"

sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from dosen_matcher import DosenMatcher  # noqa: E402


def resolve_one(nama, matcher, unit_of):
    """Satu nama ketikan -> list (nama_dosen, unit) yang cocok."""
    exact = unit_of.get(nama.strip().lower())
    if exact:
        return [exact]
    return [(h["nama_dosen"], h["unit"]) for h in matcher.match_author(nama)]


def resolve_isian(isian, matcher, unit_of):
    """Isian 'A, B; C' -> (list (nama_dosen, unit), list pesan_error).
    Dipisah per ';' atau ','. Kalau satu potongan gagal, dicoba digabung dgn
    potongan berikutnya (untuk nama yg memang mengandung koma, mis. 'Ong, Lu Ki')."""
    pieces = [x.strip() for x in re.split(r"[;,]", isian) if x.strip()]
    hasil, err, i = [], [], 0
    while i < len(pieces):
        hits = resolve_one(pieces[i], matcher, unit_of)
        if len(hits) == 1:
            hasil.append(hits[0])
            i += 1
            continue
        if not hits and i + 1 < len(pieces):
            hits2 = resolve_one(pieces[i] + " " + pieces[i + 1], matcher, unit_of)
            if len(hits2) == 1:
                hasil.append(hits2[0])
                i += 2
                continue
        if hits:
            err.append(f"'{pieces[i]}' ambigu -> {[h[0] for h in hits]} (tulis lebih lengkap)")
        else:
            err.append(f"'{pieces[i]}' tidak cocok dengan dosen mana pun")
        i += 1
    return hasil, err


def _blank(v) -> bool:
    return pd.isna(v) or str(v).strip() in ("", "nan")


def main():
    if FINAL_CSV is None:
        raise SystemExit("scopus_final_status.csv tidak ditemukan di:\n  " + "\n  ".join(map(str, CANDIDATES)))
    print(f"FILE FINAL: {FINAL_CSV}")
    df = pd.read_csv(FINAL_CSV, encoding="utf-8")
    for c in ["dosen_cocok", "penulis_cocok", "cocok_via", "prodi", "n_prodi", "_reclass_note"]:
        df[c] = df[c].astype(object) if c in df.columns else pd.Series(pd.NA, index=df.index, dtype=object)

    perlu = df[(df["_status_final"] == "PETRA") & df["dosen_cocok"].apply(_blank)]
    print(f"Baris PETRA tanpa dosen: {len(perlu)}")

    # ── Jalan pertama: buat template ─────────────────────────────────────
    if not TEMPLATE_CSV.exists():
        cols = [c for c in ["paper_id", "judul", "penulis", "penulis_openalex", "doi",
                            "link_external", "tahun", "jurnal"] if c in df.columns]
        t = perlu[cols].copy()
        t["dosen_cocok"] = ""
        t["catatan"] = ""
        TEMPLATE_CSV.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(TEMPLATE_CSV, index=False, encoding="utf-8-sig")
        print(f"\nTemplate dibuat: {TEMPLATE_CSV}")
        print("Isi kolom 'dosen_cocok' (nama persis Dosen.csv, pisah ';' kalau >1, atau BUANG),")
        print("lalu jalankan script ini lagi.")
        return

    # ── Jalan kedua: terapkan isian ─────────────────────────────────────
    dosen = pd.read_csv(DOSEN_CSV)
    dosen["Nama"] = dosen["Nama"].astype(str).str.strip()
    unit_of = {n.lower(): (n, str(u).strip()) for n, u in zip(dosen["Nama"], dosen["Unit"])}
    matcher = DosenMatcher(DOSEN_CSV, ALIAS_CSV, verbose=False)
    pemetaan = []

    t = pd.read_csv(TEMPLATE_CSV, dtype=str, keep_default_na=False)
    idx_of = {str(p): i for i, p in zip(df.index, df["paper_id"].astype(str))}

    n_isi, n_buang, n_kosong, salah = 0, 0, 0, []
    for _, r in t.iterrows():
        pid, isian = str(r["paper_id"]), str(r.get("dosen_cocok", "")).strip()
        if pid not in idx_of:
            salah.append(f"{pid}: paper_id tidak ada di file final")
            continue
        i = idx_of[pid]
        if not isian:
            n_kosong += 1
            continue
        if isian.upper() == "BUANG":
            df.at[i, "_status_final"] = "BUANG"
            df.at[i, "_reclass_note"] = "manual: tidak ada dosen aktif Petra yang teridentifikasi"
            n_buang += 1
            continue

        hasil, bad = resolve_isian(isian, matcher, unit_of)
        if bad:
            salah.append(f"{pid}: " + "; ".join(bad))
            continue
        names = [h[0] for h in hasil]
        units = [h[1] for h in hasil]
        pemetaan.append(f"{pid}: {isian}  ->  {'; '.join(names)}")
        prodi = sorted(set(u for u in units if u))
        df.at[i, "dosen_cocok"] = "; ".join(sorted(set(names)))
        df.at[i, "penulis_cocok"] = "(diisi manual)"
        df.at[i, "cocok_via"] = "manual"
        df.at[i, "prodi"] = "; ".join(prodi)
        df.at[i, "n_prodi"] = len(prodi)
        df.at[i, "_reclass_note"] = "review manual; dosen diisi manual"
        n_isi += 1

    if pemetaan:
        print("\nPemetaan isian -> Dosen.csv (cek sekilas):")
        for m in pemetaan:
            print("  ", m)

    if salah:
        print("\n[!] Ada isian yang salah, TIDAK ADA yang disimpan. Perbaiki dulu:")
        for s in salah:
            print("   -", s)
        return

    backup = FINAL_CSV.with_name(FINAL_CSV.stem + ".BAK_manual.csv")
    if not backup.exists():
        pd.read_csv(FINAL_CSV, encoding="utf-8").to_csv(backup, index=False, encoding="utf-8")
        print(f"Backup: {backup}")
    df.to_csv(FINAL_CSV, index=False, encoding="utf-8")
    print(f"\nDiisi dosen: {n_isi} | dijadikan BUANG: {n_buang} | dibiarkan (kosong): {n_kosong}")
    print("Berikutnya: jalankan extract_scopus_petra.py")


if __name__ == "__main__":
    main()