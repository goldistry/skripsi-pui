"""
app/preprocessing/merge/ambil_institusi_sinta.py

Tambah kolom `institusi_sinta` (institusi pengelola jurnal menurut profil SINTA) ke
data/review/sampel_cek_garuda_sinta.csv, supaya bisa dibandingkan dengan `penerbit_di_garuda`.
Isian manual yang sudah ada TIDAK diubah. ~30 jurnal x 2 request, jeda 1 detik (+-1-2 menit).
"""

import time
from urllib.parse import quote

import pandas as pd

from enrich_tier_corpus import BASE_DIR, ambil_issn, sinta_get

SAMPEL_CSV = BASE_DIR / "data" / "review" / "sampel_cek_garuda_sinta.csv"
JEDA = 1.0


def institusi_dari_profil(url: str):
    """Return (issn_list, institusi) dari halaman profil jurnal SINTA; None kalau gagal."""
    time.sleep(JEDA)
    prof = sinta_get(url)
    if prof is None:
        return None
    code = prof.find("a", class_="affil-code")
    issn = ambil_issn(code.text) if code else []
    inst = ""
    for a in prof.find_all("a", href=True):
        if "/affiliations/profile/" in a["href"] and a.get_text(strip=True):
            inst = a.get_text(" ", strip=True)
            break
    return issn, inst


def cari_institusi(issn_sinta: str) -> str:
    issns = ambil_issn(issn_sinta)
    if not issns:
        return "(tidak ada ISSN SINTA)"
    for q in issns:
        time.sleep(JEDA)
        soup = sinta_get(f"https://sinta.kemdiktisaintek.go.id/journals?q={quote(q)}")
        if soup is None:
            return "(gagal koneksi)"
        for div in soup.find_all("div", class_="affil-name"):
            a = div.find("a")
            if not (a and a.get("href")):
                continue
            hasil = institusi_dari_profil(a["href"])
            if hasil is None:
                return "(gagal koneksi)"
            issn, inst = hasil
            if set(issn) & set(issns):
                return inst or "(institusi tidak terbaca di profil)"
    return "(jurnal tidak ditemukan)"


def main():
    if not SAMPEL_CSV.exists():
        raise SystemExit(f"{SAMPEL_CSV} belum ada -> jalankan sampel_cek_garuda_sinta.py dulu.")
    df = pd.read_csv(SAMPEL_CSV, dtype=str, keep_default_na=False)
    if "institusi_sinta" not in df.columns:
        df["institusi_sinta"] = ""
    for i, r in df.iterrows():
        if r["institusi_sinta"].strip() and not r["institusi_sinta"].startswith("(gagal"):
            continue
        df.at[i, "institusi_sinta"] = cari_institusi(r.get("issn_sinta", ""))
        print(f"  {r['jurnal'][:40]:40s} -> {df.at[i, 'institusi_sinta'][:50]:50s} | Garuda: {r.get('penerbit_di_garuda', '')[:40]}")

    # taruh institusi_sinta tepat di sebelah penerbit_di_garuda
    cols = [c for c in df.columns if c != "institusi_sinta"]
    pos = cols.index("penerbit_di_garuda") + 1 if "penerbit_di_garuda" in cols else len(cols)
    df = df[cols[:pos] + ["institusi_sinta"] + cols[pos:]]
    df.to_csv(SAMPEL_CSV, index=False, encoding="utf-8-sig")
    print(f"\nKolom institusi_sinta ditambahkan: {SAMPEL_CSV}")


if __name__ == "__main__":
    main()