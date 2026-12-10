"""
app/uniqueness/embed_pui.py

Embedding profil 85 PUI-PT dengan SPECTER2 yang SAMA PERSIS dengan korpus UKP
(memakai ulang Specter2Embedder dari app/topic_modeling/embed_specter2.py:
specter2_base + adapter proximity, token [CLS], max 512 token).

Input : data/pui/profil_gemini.csv            (hasil build_pui_profile.py)
Output: data/pui/embedding/pui_specter2_profil.npy   nama_en [SEP] bidang_fokus_en  (utama)
        data/pui/embedding/pui_specter2_nama.npy     nama_en saja                     (uji sensitivitas)
        data/pui/embedding/pui_specter2_meta.csv     urutan baris kedua .npy + hash + info
        data/pui/embedding/pasangan_pui_terdekat.csv cek kewajaran: pasangan PUI paling mirip

Koreksi nama (opsional): data/pui/koreksi_nama_en.csv (no, nama_en_koreksi, alasan).
nama_en dari Gemini yang belum diterjemahkan / memuat nama institusi / label program PUI
diganti di sini, BUKAN di profil_gemini.csv (file itu ditimpa build_pui_profile.py).
Nama asli Gemini tetap disimpan di meta (nama_en_gemini).

Format teks mengikuti konvensi paper UKP: nama_en diperlakukan sebagai "judul",
bidang_fokus_en sebagai "abstrak" (digabung dengan sep token, BUKAN titik).
Versi "nama saja" = sama seperti paper tanpa abstrak (judul saja).
kata_kunci_en tidak di-embed (keputusan metode no. 7).

Cache: vektor lama dipakai ulang kalau teks + model + adapter sama (hash).
Cek konsistensi: setiap kali model dimuat, CEK_N paper UKP di-embed ulang dan dibandingkan
dengan data/embedding/specter2.npy. Cosine < 0,999 -> lingkungan/model berbeda dari saat
korpus di-embed -> cosine PUI vs topik TIDAK sebanding; script berhenti.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "topic_modeling"))
from embed_specter2 import (ADAPTER_NAME, MAX_LENGTH, MODEL_NAME, Specter2Embedder,  # noqa: E402
                            find_base_dir, hash_teks, is_true, rapikan)

# ===================== SETELAN =====================
CEK_N = 5                 # jumlah paper UKP untuk cek konsistensi (0 = lewati, tidak disarankan)
AMBANG_KONSISTENSI = 0.999
SEED_CEK = 42
N_PASANGAN = 15           # jumlah pasangan PUI terdekat yang dicetak
# ===================================================

BASE_DIR = find_base_dir(Path(__file__).resolve())
PROFIL_CSV = BASE_DIR / "data" / "pui" / "profil_gemini.csv"
KOREKSI_CSV = BASE_DIR / "data" / "pui" / "koreksi_nama_en.csv"
OUT_DIR = BASE_DIR / "data" / "pui" / "embedding"
NPY_PROFIL = OUT_DIR / "pui_specter2_profil.npy"
NPY_NAMA = OUT_DIR / "pui_specter2_nama.npy"
META_CSV = OUT_DIR / "pui_specter2_meta.csv"
PASANGAN_CSV = OUT_DIR / "pasangan_pui_terdekat.csv"

KORPUS_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
KORPUS_NPY = BASE_DIR / "data" / "embedding" / "specter2.npy"
KORPUS_META = BASE_DIR / "data" / "embedding" / "specter2_meta.csv"

SIDIK_MODEL = f"{MODEL_NAME}|{ADAPTER_NAME}|{MAX_LENGTH}"


def hash_pui(judul: str, abstrak: str) -> str:
    return hash_teks(f"{SIDIK_MODEL}\n{judul}\n{abstrak}")


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def cek_konsistensi(emb: Specter2Embedder):
    """Embed ulang beberapa paper UKP; harus identik dengan specter2.npy."""
    if CEK_N <= 0:
        print("[!] Cek konsistensi dilewati (CEK_N = 0).")
        return
    for p in (KORPUS_CSV, KORPUS_NPY, KORPUS_META):
        if not p.exists():
            raise SystemExit(f"{p} tidak ada -> cek konsistensi tidak bisa dilakukan.")
    df = pd.read_csv(KORPUS_CSV, dtype=str, keep_default_na=False)
    meta = pd.read_csv(KORPUS_META, dtype=str, keep_default_na=False)
    E = np.load(KORPUS_NPY)
    idx_meta = {pid: i for i, pid in enumerate(meta["paper_id"])}

    calon = df[df["layak_topik_final"].apply(is_true)].sample(frac=1, random_state=SEED_CEK)
    dipilih = []
    for _, r in calon.iterrows():
        j, a = rapikan(r["title_en"]), rapikan(r["abstract_en_bersih"])
        i = idx_meta.get(r["paper_id"])
        # hanya paper yang teksnya masih sama dengan saat di-embed
        if i is not None and meta.loc[i, "hash_teks"] == hash_teks(j + "\n" + a):
            dipilih.append((r["paper_id"], j, a, i))
        if len(dipilih) == CEK_N:
            break
    if not dipilih:
        raise SystemExit("Tidak ada paper yang hash-nya cocok dengan specter2_meta.csv -> "
                         "jalankan embed_specter2.py dulu.")

    baru = emb.embed([emb.gabung(j, a) for _, j, a, _ in dipilih])
    hasil = [cos(baru[k], E[i]) for k, (_, _, _, i) in enumerate(dipilih)]
    print("Cek konsistensi (cosine embed ulang vs specter2.npy): "
          + ", ".join(f"{c:.5f}" for c in hasil))
    if min(hasil) < AMBANG_KONSISTENSI:
        raise SystemExit(
            f"[STOP] Cosine minimum {min(hasil):.5f} < {AMBANG_KONSISTENSI}. Model/adapter/versi pustaka "
            "berbeda dari saat korpus di-embed -> vektor PUI tidak sebanding dengan centroid topik. "
            "Samakan lingkungan (versi transformers/adapters, adapter yang sama) atau embed ulang korpus.")
    print("  OK: model sama dengan yang dipakai korpus UKP.")


def main():
    if not PROFIL_CSV.exists():
        raise SystemExit(f"{PROFIL_CSV} belum ada -> jalankan build_pui_profile.py dulu.")
    df = pd.read_csv(PROFIL_CSV, dtype=str, keep_default_na=False)
    df["no"] = df["no"].astype(int)
    df = df.sort_values("no").reset_index(drop=True)

    if df["no"].duplicated().any():
        raise SystemExit(f"Nomor PUI duplikat: {df.loc[df['no'].duplicated(), 'no'].tolist()}")
    kosong = df[(df["nama_en"].map(rapikan) == "") | (df["bidang_fokus_en"].map(rapikan) == "")]
    if len(kosong):
        raise SystemExit(f"nama_en/bidang_fokus_en kosong untuk no. {kosong['no'].tolist()} -> "
                         "perbaiki profil dulu.")
    belum_sukses = df[df["status_gemini"] != "sukses"]
    if len(belum_sukses):
        print(f"[!] status_gemini bukan 'sukses': no. {belum_sukses['no'].tolist()}")
    dicek = df[df["perlu_dicek"].map(rapikan) != ""]
    if len(dicek):
        print(f"[i] perlu_dicek terisi (pastikan sudah direview): "
              + ", ".join(f"{r.no} ({r.perlu_dicek})" for r in dicek.itertuples()))

    nama_gemini = [rapikan(x) for x in df["nama_en"]]
    nama = list(nama_gemini)
    alasan_koreksi = [""] * len(df)
    if KOREKSI_CSV.exists():
        k = pd.read_csv(KOREKSI_CSV, dtype=str, keep_default_na=False)
        k["no"] = k["no"].astype(int)
        if k["no"].duplicated().any():
            raise SystemExit(f"koreksi_nama_en.csv: nomor ganda {k.loc[k['no'].duplicated(), 'no'].tolist()}")
        tak_ada = sorted(set(k["no"]) - set(df["no"]))
        if tak_ada:
            raise SystemExit(f"koreksi_nama_en.csv: nomor tidak ada di profil: {tak_ada}")
        posisi = {n: i for i, n in enumerate(df["no"])}
        print(f"Koreksi nama_en ({len(k)} baris, {KOREKSI_CSV.name}):")
        for r in k.itertuples():
            baru = rapikan(r.nama_en_koreksi)
            if not baru:
                raise SystemExit(f"koreksi_nama_en.csv: nama_en_koreksi kosong untuk no. {r.no}")
            i = posisi[r.no]
            print(f"  {r.no:>2}: {nama[i]}  ->  {baru}")
            nama[i], alasan_koreksi[i] = baru, rapikan(r.alasan)
    else:
        print(f"[i] {KOREKSI_CSV.name} tidak ada -> nama_en dari Gemini dipakai apa adanya.")
    fokus = [rapikan(x) for x in df["bidang_fokus_en"]]
    h_profil = [hash_pui(n, f) for n, f in zip(nama, fokus)]
    h_nama = [hash_pui(n, "") for n in nama]
    print(f"{len(df)} PUI | teks profil + teks nama saja = {2 * len(df)} teks")

    # ---------- cache ----------
    cache = {}
    if META_CSV.exists() and NPY_PROFIL.exists() and NPY_NAMA.exists():
        m = pd.read_csv(META_CSV, dtype=str, keep_default_na=False)
        Ep, En = np.load(NPY_PROFIL), np.load(NPY_NAMA)
        for i in range(min(len(m), len(Ep), len(En))):
            cache[m.loc[i, "hash_profil"]] = Ep[i]
            cache[m.loc[i, "hash_nama"]] = En[i]
        print(f"Cache: {len(cache)} vektor lama")

    tugas = {}   # hash -> (judul, abstrak)
    for n, f, hp, hn in zip(nama, fokus, h_profil, h_nama):
        if hp not in cache:
            tugas[hp] = (n, f)
        if hn not in cache:
            tugas[hn] = (n, "")
    print(f"Perlu di-embed: {len(tugas)}")

    if tugas:
        emb = Specter2Embedder()
        cek_konsistensi(emb)
        kunci = list(tugas)
        teks = [emb.gabung(*tugas[k]) for k in kunci]
        n_tok = [len(emb.tokenizer(t, truncation=False)["input_ids"]) for t in teks]
        lewat = [k for k, n in zip(kunci, n_tok) if n > MAX_LENGTH]
        if lewat:
            print(f"[!] {len(lewat)} teks > {MAX_LENGTH} token (terpotong).")
        print(f"Panjang token: min {min(n_tok)}, median {int(np.median(n_tok))}, maks {max(n_tok)}")
        baru = emb.embed(teks)
        for k, v in zip(kunci, baru):
            cache[k] = v

    Ep = np.vstack([cache[h] for h in h_profil]).astype(np.float32)
    En = np.vstack([cache[h] for h in h_nama]).astype(np.float32)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(NPY_PROFIL, Ep)
    np.save(NPY_NAMA, En)
    meta = pd.DataFrame({
        "baris": range(len(df)), "no": df["no"], "nama_pui": df["nama_pui"],
        "perguruan_tinggi": df["perguruan_tinggi"], "tingkat": df.get("tingkat", ""),
        "nama_en": nama, "nama_en_gemini": nama_gemini, "alasan_koreksi_nama": alasan_koreksi,
        "kata_bidang_fokus": [len(f.split()) for f in fokus],
        "hash_profil": h_profil, "hash_nama": h_nama,
        "model": MODEL_NAME, "adapter": ADAPTER_NAME,
        "cos_nama_vs_profil": [cos(a, b) for a, b in zip(Ep, En)],
    })
    meta.to_csv(META_CSV, index=False, encoding="utf-8")
    print(f"\nProfil   : {Ep.shape} -> {NPY_PROFIL}")
    print(f"Nama saja: {En.shape} -> {NPY_NAMA}")
    print(f"Meta     : {META_CSV}")

    # ---------- cek kewajaran ----------
    c = meta["cos_nama_vs_profil"]
    print(f"\nCosine nama-saja vs profil: median {c.median():.3f}, min {c.min():.3f} "
          f"(no. {meta.loc[c.idxmin(), 'no']}), maks {c.max():.3f}")
    print("  (nilai rendah = nama kurang mewakili isi profil -> uji sensitivitas paling berpengaruh di sini)")

    Z = Ep / np.linalg.norm(Ep, axis=1, keepdims=True)
    S = Z @ Z.T
    iu = np.triu_indices(len(S), k=1)
    urut = np.argsort(-S[iu])
    pasangan = pd.DataFrame([{
        "no_a": meta.loc[iu[0][k], "no"], "nama_a": meta.loc[iu[0][k], "nama_en"],
        "no_b": meta.loc[iu[1][k], "no"], "nama_b": meta.loc[iu[1][k], "nama_en"],
        "cosine": round(float(S[iu][k]), 4),
    } for k in urut])
    pasangan.to_csv(PASANGAN_CSV, index=False, encoding="utf-8")
    print(f"\nCosine antar-PUI: median {np.median(S[iu]):.3f}, P95 {np.percentile(S[iu], 95):.3f}")
    print(f"{N_PASANGAN} pasangan PUI paling mirip (cek: masuk akal secara bidang?):")
    for r in pasangan.head(N_PASANGAN).itertuples():
        print(f"  {r.cosine:.3f}  {r.no_a:>2} {r.nama_a[:45]:<45} | {r.no_b:>2} {r.nama_b[:45]}")
    print(f"Daftar lengkap: {PASANGAN_CSV}")


if __name__ == "__main__":
    main()