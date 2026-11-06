"""
app/preprocessing/merge/sampel_cek_garuda_sinta.py

Estimasi tingkat kesalahan tier SINTA pada paper GARUDA-SAJA yang terakreditasi (S1-S6) dan
hanya bisa diverifikasi lewat NAMA jurnal (tidak ada ISSN dari OpenAlex/Scopus) -> jenis kasus 'Agora'.

Jalankan SETELAH perbaiki_sinta_garuda.py (DRY_RUN=False). Tidak mengubah data.
Output: data/review/sampel_cek_garuda_sinta.csv
  Yang dicek BUKAN apakah penulisnya dosen Petra (itu sudah dijamin filter), tapi apakah
  TIER SINTA-nya milik jurnal yang benar. Bandingkan halaman Garuda dengan kolom
  jurnal_sinta_dipakai (jurnal SINTA yang tier-nya kita pakai):
    jurnal_di_garuda   : nama jurnal LENGKAP di halaman Garuda (mis. 'Agora, Jurnal Mahasiswa Business Management')
    penerbit_di_garuda : institusi/penerbit di halaman Garuda (mis. 'Universitas Kristen Petra')
    cocok              : y = jurnal & institusi di Garuda sama dgn jurnal_sinta_dipakai
                         n = beda (kasus Agora: Garuda 'Agora ... UK Petra' vs SINTA 'AGORA ... Usakti')
                         ? = tidak bisa dipastikan
  Kalau file sudah pernah diisi, isian lama DIPERTAHANKAN (dicocokkan lewat paper_id).
"""

import re
from pathlib import Path

import pandas as pd

from enrich_tier_corpus import SINTA_CACHE, issns_of, load_cache

N_SAMPEL = 30
SEED = 42


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
TIER_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_gabungan_tier.csv"
OUT_CSV = BASE_DIR / "data" / "review" / "sampel_cek_garuda_sinta.csv"


def main():
    df = pd.read_csv(TIER_CSV, dtype=str, keep_default_na=False)
    if "sinta_ragu" not in df.columns:
        raise SystemExit("Kolom sinta_ragu tidak ada -> jalankan perbaiki_sinta_garuda.py dgn DRY_RUN=False dulu.")
    akred = df["sinta_tier_historis"].str.upper().str.match(r"^S[1-6]$")
    populasi = df[akred & (df["sumber"] == "garuda")
                  & df["sinta_sumber"].isin(["garuda", "garuda_dikoreksi"])
                  & (df["sinta_ragu"].str.lower() != "true")]
    print(f"Populasi (Garuda-saja, S1-S6, verifikasi hanya lewat nama): {len(populasi)} paper, "
          f"{populasi['jurnal'].nunique()} jurnal")

    # Sampel per JURNAL (1 paper per jurnal) supaya jurnal besar tidak mendominasi,
    # lalu bobot = jumlah paper jurnal itu untuk estimasi jumlah paper terdampak.
    per_jurnal = populasi.groupby("jurnal").size().rename("n_paper_jurnal")
    wakil = populasi.drop_duplicates("jurnal").set_index("jurnal").join(per_jurnal).reset_index()
    sampel = wakil.sample(n=min(N_SAMPEL, len(wakil)), random_state=SEED)
    print(f"Sampel: {len(sampel)} jurnal, mewakili {int(sampel['n_paper_jurnal'].sum())} paper")

    link_col = next((c for c in ["link_external", "link", "url"] if c in sampel.columns), None)
    out = pd.DataFrame({
        "paper_id": sampel["paper_id"], "judul": sampel["judul"], "tahun": sampel["tahun"],
        "jurnal": sampel["jurnal"], "issn_dipakai": sampel.get("issn_all", ""),
        "tier_sinta": sampel["sinta_tier_historis"], "sinta_catatan": sampel.get("sinta_catatan", ""),
        "prodi": sampel.get("prodi", ""), "n_paper_jurnal": sampel["n_paper_jurnal"],
        "link_garuda": sampel[link_col] if link_col else "",
        "jurnal_di_garuda": "", "penerbit_di_garuda": "", "cocok": "",
    }).sort_values("n_paper_jurnal", ascending=False)
    # Jurnal SINTA yang tier-nya dipakai (dari cache lookup; tidak ada request baru)
    cache = load_cache(SINTA_CACHE)

    def sinta_dipakai(r):
        key = re.sub(r"\s+", " ", str(r["jurnal"]).lower().strip()) + "|" + ",".join(sorted(issns_of(r)))
        h = cache.get(key) or {}
        return pd.Series({"jurnal_sinta_dipakai": h.get("nama", "(tidak ada di cache)"),
                          "issn_sinta": ", ".join(h.get("issn", []))})

    out = pd.concat([out, sampel.apply(sinta_dipakai, axis=1)], axis=1)
    urut = ["paper_id", "judul", "tahun", "jurnal", "jurnal_sinta_dipakai", "issn_sinta", "issn_dipakai",
            "tier_sinta", "prodi", "n_paper_jurnal", "link_garuda", "jurnal_di_garuda", "penerbit_di_garuda",
            "cocok", "sinta_catatan"]
    out = out[[c for c in urut if c in out.columns]]

    # Pertahankan isian lama
    if OUT_CSV.exists():
        lama = pd.read_csv(OUT_CSV, dtype=str, keep_default_na=False).set_index("paper_id")
        for c in ["jurnal_di_garuda", "penerbit_di_garuda", "cocok"]:
            if c in lama.columns:
                out[c] = out["paper_id"].map(lama[c]).fillna(out[c])
        print(f"Isian lama dipertahankan untuk {int(out['cocok'].astype(str).str.strip().ne('').sum())} baris")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nIsi kolom jurnal_di_garuda / penerbit_di_garuda / cocok di:\n  {OUT_CSV}")


if __name__ == "__main__":
    main()