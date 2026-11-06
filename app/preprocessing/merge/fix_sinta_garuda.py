"""
app/preprocessing/merge/perbaiki_sinta_garuda.py

MASALAH: scraper Garuda (retrieve_garudaData.fetch_historical_sinta_tier) mengisi ISSN DAN tier
SINTA dengan mencari NAMA jurnal di SINTA lalu mengambil hasil PERTAMA yang namanya memuat kata
itu, tanpa cek ISSN. Nama umum bertabrakan:
    'Agora'                  -> AGORA Univ. Trisakti (arsitektur), padahal papernya manajemen
    'Jurnal Teknik Industri' -> JTI Univ. Pelita Bangsa, padahal DOI-nya JTI Petra (10.9744)
Jadi sebagian tier warisan Garuda milik jurnal LAIN.

PERBAIKAN (konservatif, tidak menghapus baris):
  A. Baris gabungan (Garuda + OpenAlex/Scopus) yang punya ISSN dari sumber lain yang BEDA dari
     ISSN Garuda -> lookup ulang pakai ISSN sumber lain saja.
       ketemu     -> pakai tier hasil lookup
       tak ketemu -> Unranked + sinta_ragu=True  (tier Garuda milik jurnal lain)
     Kalau ISSN sumber lain tak ketemu di SINTA (mis. ISSN lama), tebakan Garuda dipertahankan
     HANYA jika lolos verifikasi ketat (lihat tebakan_valid); kalau tidak -> Unranked + sinta_ragu.
  B. Baris Garuda-saja (punya ISSN tebakan) -> verifikasi KETAT: judul utama jurnal SINTA harus sama
     dgn nama jurnal paper ('Agora' vs 'AGORA Jurnal ... Usakti' DITOLAK; 'Jurnal Teknik Elektro' vs
     'Jurnal ELTIKOM: Jurnal Teknik Elektro, ...' DITOLAK), atau penerbit Petra + ISSN jurnal Petra.
       S1..S6 tapi gagal verifikasi -> Unranked + sinta_ragu
  C. Lolos verifikasi & tier menurut riwayat SINTA beda -> pakai tier SINTA (bisa naik dari Unranked).
     Baris Garuda tanpa ISSN sama sekali TIDAK diubah (nama umum tanpa ISSN tak bisa dipastikan).

Urutan jalan: enrich_tier_corpus.py -> perbaiki_sinta_garuda.py -> tandai_jurnal_internal.py
DRY_RUN=True: hanya laporan. Set False untuk menulis (backup .BAK_sintagaruda.csv dibuat).
Semua perubahan dicatat di data/review/koreksi_sinta_garuda.csv
"""

import re
import shutil
import time

import pandas as pd

from enrich_tier_corpus import (BASE_DIR, SINTA_CACHE, issns_of, load_cache, lookup_cached, norm_nama_jurnal,
                                save_cache, sinta_tier_tahun)

DRY_RUN = False

PUB_DIR = BASE_DIR / "data" / "publikasi"
TIER_CSV = PUB_DIR / "final" / "corpus_gabungan_tier.csv"
JURNAL_PETRA_CSV = PUB_DIR / "garuda" / "jurnal_internal_petra.csv"
LOG_CSV = BASE_DIR / "data" / "review" / "koreksi_sinta_garuda.csv"
MANUAL_CSV = BASE_DIR / "data" / "review" / "koreksi_manual_sinta.csv"

# Kasus yang TIDAK bisa ditangkap otomatis: dua jurnal bernama sama, hanya satu yang ada di SINTA.
# Dibuat otomatis sekali; harus tambah baris manual lg di sini kalau ketemu kasus yg sama.
MANUAL_AWAL = [{
    "jurnal": "Agora", "issn_memuat": "1411-9722", "tier_baru": "Unranked", "ragu": "True",
    "alasan": ("Garuda detail/3109348: 'Agora, Jurnal Mahasiswa Business Management' (UK Petra), "
               "BUKAN AGORA Univ. Trisakti (arsitektur). Tebakan Garuda salah jurnal; "
               "status SINTA jurnal mahasiswa Petra belum terverifikasi."),
}]
AKRED = re.compile(r"^S[1-6]$")


def garuda_issn_map() -> dict:
    """paper_id Garuda (GRD_...) -> set ISSN versi Garuda (hasil tebakan nama)."""
    hits = sorted(PUB_DIR.rglob("garuda_petra_only_2.csv")) or sorted(PUB_DIR.rglob("garuda_petra_only.csv"))
    if not hits:
        raise SystemExit("garuda_petra_only_2.csv tidak ditemukan di data/publikasi")
    g = pd.read_csv(hits[0], dtype=str, keep_default_na=False)
    print(f"ISSN Garuda dari: {hits[0]}")
    return {r["paper_id"]: set(issns_of(r)) for _, r in g.iterrows()}


def petra_issn_set() -> dict:
    """ISSN jurnal Petra -> nama di daftar jurnal_internal_petra.csv (dipakai juga sbg tabel alias nama).
    File dicari di seluruh data/ ; kolom ISSN dikenali dari namanya (p_issn, e_issn, P-ISSN, issn, ...).
    BERHENTI kalau file tak ada / 0 ISSN terbaca (jangan diam-diam jalan tanpa daftar)."""
    cands = [JURNAL_PETRA_CSV] if JURNAL_PETRA_CSV.exists() else []
    cands += [p for p in sorted((BASE_DIR / "data").rglob("jurnal_internal_petra.csv")) if p not in cands]
    if not cands:
        raise SystemExit("jurnal_internal_petra.csv tidak ditemukan di bawah data/")
    jp = pd.read_csv(cands[0], dtype=str, keep_default_na=False)
    norm = {c: re.sub(r"[^a-z]", "", c.lower()) for c in jp.columns}
    kol_issn = [c for c, n in norm.items() if "issn" in n]
    kol_nama = next((c for c, n in norm.items() if n in ("namajurnal", "nama", "jurnal", "journal")), None)
    out = {}
    for _, r in jp.iterrows():
        for col in kol_issn:
            for t in re.findall(r"\d{4}-?\d{3}[\dxX]", str(r[col])):
                out[t.replace("-", "").upper()] = r[kol_nama] if kol_nama else ""
    print(f"Daftar jurnal Petra: {cands[0]} | {len(jp)} jurnal | kolom ISSN {kol_issn} | {len(out)} ISSN")
    if not out:
        raise SystemExit(f"0 ISSN terbaca dari {cands[0]}. Kolom yang ada: {list(jp.columns)}")
    return out


def judul_utama(nama: str) -> set:
    """Bentuk 'judul utama' nama jurnal: utuh (dgn/tanpa kurung), bagian sebelum ':' / ' - ' / '(',
    dan isi kurung. 'DIMENSI: Journal of Architecture' -> {'dimensi', 'dimensi journal of architecture'}."""
    s = str(nama)
    out = {norm_nama_jurnal(s, True), norm_nama_jurnal(s, False),
           norm_nama_jurnal(re.split(r"\s*:\s*|\s+-\s+|\(", s)[0])}
    out |= {norm_nama_jurnal(x) for x in re.findall(r"\(([^)]*)\)", s)}
    return {x for x in out if len(x) >= 3}


def nama_utama_cocok(nama_data: str, nama_sinta: str) -> bool:
    """KETAT: judul utama harus sama. Menolak 'Jurnal Teknik Elektro' vs
    'Jurnal ELTIKOM: Jurnal Teknik Elektro, ...' dan 'Agora' vs 'AGORA Jurnal ... Usakti'."""
    return bool(judul_utama(nama_data) & judul_utama(nama_sinta))


def cek_petra(row, issn_set, p_issn) -> bool:
    """False kalau penerbit Petra tapi ISSN yang dipakai bukan ISSN jurnal Petra."""
    if "petra" not in str(row.get("penerbit", "")).lower() or not p_issn:
        return True
    return bool(set(issn_set) & set(p_issn))


def tebakan_valid(row, issn_set, hasil, p_issn) -> bool:
    """Jurnal SINTA hasil tebakan dianggap benar kalau:
       - judul utamanya sama dgn nama jurnal paper (dan lolos cek penerbit Petra), ATAU
       - jurnal SINTA-nya jurnal Petra (ISSN ada di daftar) DAN (penerbit paper Petra, ATAU nama paper
         cocok dgn nama di daftar jurnal Petra). Untuk 'Nirmana' vs 'Jurnal Desain Komunikasi Visual
         Nirmana', 'SHARE SHaring...' vs 'Share: Journal of Service Learning'."""
    if not hasil:
        return False
    if nama_utama_cocok(row["jurnal"], hasil.get("nama", "")) and cek_petra(row, issn_set, p_issn):
        return True
    issn_sinta_petra = set(hasil.get("issn", [])) & set(p_issn)
    if not issn_sinta_petra:
        return False
    # Jurnal SINTA-nya jurnal Petra: terima kalau penerbit paper Petra ...
    if "petra" in str(row.get("penerbit", "")).lower() and (set(issn_set) & set(p_issn)):
        return True
    # ... atau nama jurnal paper cocok dgn nama di daftar jurnal Petra ('Nirmana' == 'Nirmana')
    return any(nama_utama_cocok(row["jurnal"], p_issn[i]) for i in issn_sinta_petra if p_issn.get(i))


def row_dgn_issn(row, issns):
    r2 = row.copy()
    r2["issn_l"], r2["issn_all"] = "", "; ".join(sorted(issns))
    return r2


def load_manual() -> pd.DataFrame:
    if not MANUAL_CSV.exists():
        MANUAL_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(MANUAL_AWAL).to_csv(MANUAL_CSV, index=False, encoding="utf-8-sig")
        print(f"[i] File koreksi manual dibuat: {MANUAL_CSV}")
    m = pd.read_csv(MANUAL_CSV, dtype=str, keep_default_na=False)
    print(f"Koreksi manual: {len(m)} aturan dari {MANUAL_CSV.name}")
    return m


def tahun_of(row) -> str:
    m = re.search(r"\d{4}", str(row.get("tahun", "")))
    return m.group(0) if m else ""


def main():
    df = pd.read_csv(TIER_CSV, dtype=str, keep_default_na=False).astype(object)
    for c in ["sinta_ragu", "sinta_tier_garuda_asli"]:
        if c not in df.columns:
            df[c] = ""
    g_issn = garuda_issn_map()
    p_issn = petra_issn_set()
    cache = load_cache(SINTA_CACHE)

    target = df[df["sinta_sumber"] == "garuda"]
    print(f"Baris dgn tier warisan Garuda: {len(target)}  (S1-S6: "
          f"{int(target['sinta_tier_historis'].str.upper().str.match(AKRED).sum())})\n")

    log, gagal = [], []
    for n, (i, row) in enumerate(target.iterrows(), start=1):
        lama = str(row["sinta_tier_historis"]).upper()
        tahun = tahun_of(row)
        semua = set(issns_of(row))
        gids = re.findall(r"GRD_[0-9a-f]{12}", f"{row.get('id_garuda', '')} {row.get('paper_id', '')}")
        garuda = set().union(*[g_issn.get(x, set()) for x in gids]) if gids else set()
        lain = semua - garuda
        baru, jalur, ragu, ket = lama, "", False, ""

        if lain and "garuda" != row.get("sumber", ""):
            # A. ada ISSN dari OpenAlex/Scopus yang tidak ada di tebakan Garuda
            hasil, _ = lookup_cached(row_dgn_issn(row, lain), cache)
            if hasil is None:
                ket = "gagal koneksi (baris dilewati)"
            elif hasil and garuda and (set(hasil.get("issn", [])) & garuda):
                jalur, ket = "A_sama", "ISSN sumber lain & Garuda jurnal yang sama"
                baru = sinta_tier_tahun(hasil, tahun)
            elif hasil:
                jalur, ket = "A_ganti", f"tier dari jurnal ber-ISSN sumber lain: {hasil.get('nama', '')}"
                baru = sinta_tier_tahun(hasil, tahun)
            elif garuda:
                # ISSN sumber lain tak ketemu di SINTA (mis. ISSN lama jurnal). Periksa tebakan Garuda:
                # kalau judul utama jurnal SINTA-nya sama dgn nama paper -> tebakan Garuda benar, pertahankan.
                hg, _ = lookup_cached(row_dgn_issn(row, garuda), cache)
                if tebakan_valid(row, garuda, hg, p_issn):
                    jalur, ket = "A_garuda_ok", f"tebakan Garuda cocok: {hg.get('nama', '')}"
                    baru = sinta_tier_tahun(hg, tahun)
                elif AKRED.match(lama):
                    jalur, ragu, baru = "A_ragu", True, "Unranked"
                    ket = f"ISSN Garuda milik '{hg.get('nama', '?') if hg else '?'}', ISSN sumber lain tak ditemukan"
        elif AKRED.match(lama) or garuda:
            # B/C. Garuda saja (atau ISSN sama): verifikasi tebakan Garuda dengan nama KETAT + penerbit
            hasil, _ = lookup_cached(row, cache) if str(row.get("jurnal", "")).strip() else ({}, True)
            if hasil is None:
                ket = "gagal koneksi (baris dilewati)"
            elif tebakan_valid(row, semua, hasil, p_issn):
                t = sinta_tier_tahun(hasil, tahun)
                if t != lama:
                    jalur, baru = ("C_naik" if AKRED.match(t) and not AKRED.match(lama) else "B_tier_beda"), t
                    ket = f"cocok: {hasil.get('nama', '')}"
            elif AKRED.match(lama):
                jalur, ragu, baru = "B_ragu", True, "Unranked"
                if not hasil:
                    ket = "jurnal tidak ditemukan di SINTA"
                elif not cek_petra(row, semua, p_issn):
                    ket = f"penerbit Petra tapi ISSN milik '{hasil.get('nama', '')}'"
                else:
                    ket = f"'{row['jurnal']}' vs SINTA '{hasil.get('nama', '')}' (judul utama beda)"

        if ket.startswith("gagal koneksi"):
            gagal.append(row["jurnal"])
        if jalur and (baru != lama or ragu):
            log.append({"paper_id": row["paper_id"], "jurnal": row["jurnal"], "tahun": tahun,
                        "sumber": row.get("sumber", ""), "penerbit": row.get("penerbit", ""),
                        "issn_garuda": "; ".join(sorted(garuda)), "issn_lain": "; ".join(sorted(lain)),
                        "tier_lama": lama, "tier_baru": baru, "jalur": jalur, "ragu": ragu, "keterangan": ket,
                        "prodi": row.get("prodi", "")})
            if not DRY_RUN:
                df.at[i, "sinta_tier_garuda_asli"] = lama
                df.at[i, "sinta_tier_historis"] = baru
                df.at[i, "sinta_sumber"] = "garuda_dikoreksi"
                df.at[i, "sinta_ragu"] = "True" if ragu else ""
                df.at[i, "sinta_catatan"] = f"[{jalur}] {ket}"
        if n % 50 == 0:
            print(f"   {n}/{len(target)}  (perubahan sejauh ini: {len(log)})")
            save_cache(SINTA_CACHE, cache)
    save_cache(SINTA_CACHE, cache)

    # ── Koreksi manual (menang atas hasil otomatis) ──
    for _, m in load_manual().iterrows():
        mask = (df["jurnal"].astype(str).str.strip().str.lower() == m["jurnal"].strip().lower()) \
               & (df["sinta_sumber"].isin(["garuda", "garuda_dikoreksi"]))
        if m.get("issn_memuat", "").strip():
            mask &= df["issn_all"].astype(str).str.contains(m["issn_memuat"].strip(), regex=False)
        ids = set(df.loc[mask, "paper_id"])
        log = [x for x in log if x["paper_id"] not in ids]
        ragu_m = str(m.get("ragu", "")).lower() == "true"
        for i in df.index[mask]:
            row = df.loc[i]
            lama = str(row.get("sinta_tier_garuda_asli") or row["sinta_tier_historis"]).upper()
            log.append({"paper_id": row["paper_id"], "jurnal": row["jurnal"], "tahun": tahun_of(row),
                        "sumber": row.get("sumber", ""), "penerbit": row.get("penerbit", ""),
                        "issn_garuda": "", "issn_lain": "", "tier_lama": lama, "tier_baru": m["tier_baru"],
                        "jalur": "MANUAL", "ragu": ragu_m, "keterangan": m["alasan"], "prodi": row.get("prodi", "")})
            if not DRY_RUN:
                df.at[i, "sinta_tier_garuda_asli"] = lama
                df.at[i, "sinta_tier_historis"] = m["tier_baru"]
                df.at[i, "sinta_sumber"] = "garuda_dikoreksi"
                df.at[i, "sinta_ragu"] = "True" if ragu_m else ""
                df.at[i, "sinta_catatan"] = f"[MANUAL] {m['alasan']}"
        print(f"   aturan manual '{m['jurnal']}': {len(ids)} paper")

    if gagal:
        print(f"\n[!] {len(gagal)} baris DILEWATI karena SINTA gagal/menolak (tier-nya belum diperiksa):")
        print(pd.Series(gagal).value_counts().head(15).to_string())
        print("    -> jalankan ulang skrip ini (yang sudah sukses diambil dari cache).")
    else:
        print("\nSemua baris berhasil diperiksa (0 gagal koneksi).")

    lg = pd.DataFrame(log)
    print("\n" + "=" * 70)
    print(f"RINGKASAN {'(DRY RUN - belum ditulis)' if DRY_RUN else '(DITULIS)'}")
    print("=" * 70)
    if lg.empty:
        print("Tidak ada perubahan.")
        return
    lg["a4_lama"] = lg["tier_lama"].str.match(AKRED)
    lg["a4_baru"] = lg["tier_baru"].str.match(AKRED)
    print(pd.crosstab(lg["jalur"], [lg["a4_lama"].map({True: "lama S1-6", False: "lama Unr"}),
                                    lg["a4_baru"].map({True: "baru S1-6", False: "baru Unr"})]).to_string())
    a4_awal = int(df["sinta_tier_historis"].astype(str).str.upper().str.match(AKRED).sum()) if not DRY_RUN else None
    delta = int(lg["a4_baru"].sum() - lg["a4_lama"].sum())
    print(f"\nPerubahan jumlah A4: {delta:+d}")
    print("\nJurnal dgn perubahan terbanyak:")
    print(lg.groupby(["jurnal", "jalur"]).size().sort_values(ascending=False).head(20).to_string())

    ragu = lg[lg["ragu"] == True]  # noqa: E712
    if len(ragu):
        print(f"\nBaris RAGU ({len(ragu)}) -> jadi Unranked. Cek apakah alasannya masuk akal:")
        for (jr, jl, kt), g in ragu.groupby(["jurnal", "jalur", "keterangan"]):
            print(f"  [{len(g):2d}] {jl:7s} | {jr[:40]:40s} | {kt[:90]}")

    LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    lg.to_csv(LOG_CSV, index=False, encoding="utf-8-sig")
    print(f"\nLog: {LOG_CSV}")
    if not DRY_RUN:
        shutil.copy2(TIER_CSV, TIER_CSV.with_suffix(".BAK_sintagaruda.csv"))
        df.to_csv(TIER_CSV, index=False, encoding="utf-8")
        print(f"Ditulis: {TIER_CSV}  | A4 sekarang: {a4_awal}")
        print("-> Jalankan ulang tandai_jurnal_internal.py")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nSelesai dalam {time.time() - t0:.0f} detik")