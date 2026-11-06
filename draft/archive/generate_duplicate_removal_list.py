"""
app/preprocessing/cleaning_data/generate_duplicate_removal_list.py

Alat SEKALI-PAKAI: proses content_duplicate_candidates.csv jadi daftar
paper_id yang dibuang, siap tempel ke CONTENT_DUPLICATE_TO_REMOVE di
clean_corpus.py.

- abstract_sim >= 0.99  -> OTOMATIS tentukan yang dibuang (aturan di bawah)
- 0.90 <= sim < 0.99    -> disiapkan barisnya, keputusan DIKOSONGKAN utk diisi manual
- sim < 0.90            -> diabaikan (kemungkinan besar BUKAN duplikat)

Menangani kasus transitif (paper sama muncul di >1 pasang, mis. 1 jurnal +
2 Zenodo) via graph connected-components: tiap kelompok pertahankan 1, buang sisanya.

Aturan pilih yang DIPERTAHANKAN dalam satu kelompok:
  1. sitasi tertinggi
  2. kalau sama: BUKAN Zenodo/preprint (jurnal lebih diutamakan)
  3. kalau sama: judul lebih panjang (tidak terpotong)

TIDAK menghapus apa pun -- cuma menghasilkan daftar utk direview & ditempel.
"""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
CANDIDATES_CSV = BASE_DIR / "data" / "review" / "content_duplicate_candidates.csv"
CORPUS_CSV = BASE_DIR / "data" / "publikasi" / "data_publikasi_terindeks_final.csv"
OUTPUT_AUTO = BASE_DIR / "data" / "review" / "duplicate_removal_auto.csv"
OUTPUT_MANUAL = BASE_DIR / "data" / "review" / "duplicate_removal_manual.csv"

# paper_id yang SUDAH ditangani daftar lain -- jangan diproses ulang di sini
ALREADY_HANDLED = {
    "W4310905342", "W3130942144", "W4200372869",   # preprint list
    "W3132498017", "W3130711278", "W4255899644", "W4319758749",  # pasangan preprint
    "W4212847986", "W3193946900",                   # smart door (dedup DOI)
}

SIM_PASTI = 0.99
SIM_MANUAL_BAWAH = 0.90


def build_metadata(corpus):
    """Lookup metadata per paper_id utk aturan pemilihan keeper."""
    meta = {}
    for _, r in corpus.iterrows():
        doi = str(r.get("doi", "")).lower()

        # Tanggal utk time decay: pakai tgl_publikasi (YYYY-MM-DD); kalau
        # kosong, fallback ke tahun (jadikan 1 Januari tahun itu). Disimpan
        # sbg string YYYY-MM-DD supaya bisa dibandingkan langsung (urut leksikal
        # = urut kronologis utk format ini). Kalau dua-duanya kosong -> "0000".
        tgl = str(r.get("tgl_publikasi", "")).strip()
        if not tgl or tgl.lower() == "nan":
            tahun = r.get("tahun")
            tgl = f"{int(tahun)}-01-01" if pd.notna(tahun) else "0000-00-00"

        meta[r["paper_id"]] = {
            "sitasi": r.get("total_kutipan", 0) or 0,
            "tanggal": tgl,
            "is_repo": ("zenodo" in doi) or (str(r.get("tipe_sumber", "")).lower() == "repository")
                       or (str(r.get("tipe_publikasi", "")).lower() == "preprint"),
            "judul_len": len(str(r.get("judul", ""))),
        }
    return meta


def pick_keeper(group_ids, meta):
    """
    Pilih 1 paper_id yang DIPERTAHANKAN dari satu kelompok duplikat.

    Urutan prioritas:
      1. sitasi tertinggi          (kualitas/dampak)
      2. tanggal publikasi TERBARU (utk time decay Kriteria 1 -- versi
         issue resmi biasanya lebih baru dari versi online-first)
      3. bukan repo/preprint       (jurnal > Zenodo)
      4. judul lebih panjang       (tidak terpotong)
    """
    def sort_key(pid):
        m = meta.get(pid, {"sitasi": 0, "tanggal": "0000-00-00", "is_repo": True, "judul_len": 0})
        return (
            -m["sitasi"],        # sitasi tinggi 
            _neg_date(m["tanggal"]),  # tanggal terbaru 
            m["is_repo"],        # bukan-repo (False) 
            -m["judul_len"],     # judul panjang 
        )
    return sorted(group_ids, key=sort_key)[0]


def _neg_date(date_str):
    """
    Kunci sort utk "tanggal terbaru dulu". String tanggal tidak bisa
    di-negatif-kan langsung, jadi dibalik jadi angka: YYYYMMDD lalu dinegasikan.
    Tanggal tak valid -> 0 (dianggap paling tua).
    """
    digits = "".join(ch for ch in str(date_str) if ch.isdigit())
    return -int(digits) if digits else 0

def connected_components(pairs):
    """Kelompokkan pasangan jadi grup transitif (union-find sederhana)."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        parent[find(a)] = find(b)
    for a, b in pairs:
        union(a, b)
    groups = {}
    for node in parent:
        root = find(node)
        groups.setdefault(root, set()).add(node)
    return list(groups.values())


def main():
    df = pd.read_csv(CANDIDATES_CSV, encoding="utf-8")
    corpus = pd.read_csv(CORPUS_CSV, encoding="utf-8")
    meta = build_metadata(corpus)

    # --- OTOMATIS: sim >= 0.99, exclude yang sudah ditangani ---
    df_auto = df[df["abstract_sim"] >= SIM_PASTI].copy()
    pairs = []
    for _, r in df_auto.iterrows():
        p1, p2 = r["paper_id_1"], r["paper_id_2"]
        if p1 in ALREADY_HANDLED or p2 in ALREADY_HANDLED:
            continue
        pairs.append((p1, p2))

    groups = connected_components(pairs)
    auto_rows = []
    for grp in groups:
        grp = list(grp)
        keeper = pick_keeper(grp, meta)
        for pid in grp:
            if pid != keeper:
                auto_rows.append({
                    "paper_id_dibuang": pid,
                    "paper_id_dipertahankan": keeper,
                    "sitasi_dibuang": meta.get(pid, {}).get("sitasi"),
                    "sitasi_dipertahankan": meta.get(keeper, {}).get("sitasi"),
                    "alasan": "duplikat konten (abstract_sim>=0.99)",
                })

    pd.DataFrame(auto_rows).to_csv(OUTPUT_AUTO, index=False, encoding="utf-8")
    print(f"OTOMATIS: {len(auto_rows)} paper dibuang dari {len(groups)} kelompok duplikat")
    print(f"  -> {OUTPUT_AUTO}")

    # --- MANUAL: 0.90 <= sim < 0.99 ---
    df_manual = df[(df["abstract_sim"] >= SIM_MANUAL_BAWAH) & (df["abstract_sim"] < SIM_PASTI)].copy()
    df_manual = df_manual[~df_manual.apply(
        lambda r: r["paper_id_1"] in ALREADY_HANDLED or r["paper_id_2"] in ALREADY_HANDLED, axis=1)]
    # kolom kosong utk Anda isi keputusan
    df_manual["paper_id_dibuang"] = ""   # ISI: paper_id yg mau dibuang, atau "SKIP" kalau bukan duplikat
    df_manual["catatan"] = ""
    kolom = ["paper_id_1", "paper_id_2", "title_sim", "abstract_sim", "penulis_sama",
             "sitasi_1", "sitasi_2", "judul_1", "judul_2", "paper_id_dibuang", "catatan"]
    df_manual[kolom].to_csv(OUTPUT_MANUAL, index=False, encoding="utf-8")
    print(f"\nMANUAL: {len(df_manual)} pasang perlu keputusan Anda")
    print(f"  -> {OUTPUT_MANUAL}")
    print("  Buka file ini, isi kolom 'paper_id_dibuang' (atau 'SKIP' kalau bukan duplikat)")


if __name__ == "__main__":
    main()