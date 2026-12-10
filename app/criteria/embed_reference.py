"""
embed_reference.py   v2.0 (11 Nov 2026: embed_pui.py digabung ke sini)
Taruh di: app/criteria/embed_reference.py   (embed_pui.py boleh dihapus)

Embedding TEKS ACUAN dua kriteria AHP dengan DUA model sekaligus (SPECTER2 dan E5), supaya skor
langsung bisa dihitung dengan model FINAL tanpa embed ulang.
  1. Prioritas nasional : data/prioritas_nasional/prioritas_nasional.csv (329 topik, teks Inggris Gemini)
  2. Profil 85 PUI-PT   : data/pui/profil_gemini.csv (hasil build_pui_profile.py)
                          + koreksi nama (opsional) data/pui/koreksi_nama_en.csv (no, nama_en_koreksi, alasan)
     nama_en Gemini yang belum diterjemahkan / memuat nama institusi diganti lewat file koreksi,
     BUKAN di profil_gemini.csv (file itu ditimpa build_pui_profile.py). Nama asli tetap di meta.

ATURAN (ditetapkan SEBELUM skor dilihat):
  Model untuk skor = model embedding topic modeling FINAL (centroid topik harus satu ruang dengan teks acuan).
  Model lain HANYA uji sensitivitas (korelasi peringkat), BUKAN untuk memilih skor yang "lebih bagus".

FORMAT TEKS (konvensi paper UKP: judul + abstrak)
  prioritas : judul = topik_en, abstrak = "bidang_en. tema_en"   -> utama
              judul = topik_en saja                               -> uji sensitivitas (_topik)
  PUI       : judul = nama_en, abstrak = bidang_fokus_en          -> utama (_profil)
              judul = nama_en saja                                -> uji sensitivitas (_nama)
              kata_kunci_en tidak di-embed (keputusan metode no. 7)
  SPECTER2  : Specter2Embedder dari embed_specter2.py (judul [SEP] abstrak, [CLS], adapter proximity, maks 512)
  E5        : intfloat/e5-base-v2, "query: judul. abstrak", mean pooling, maks 512 (sama dgn compare_embedding.py)

CEK KONSISTENSI: tiap model, 5 paper UKP di-embed ulang dan dibandingkan dengan embedding korpus.
  Cosine < 0,999 -> lingkungan berbeda dari saat korpus di-embed -> berhenti.

OUTPUT
  data/prioritas_nasional/embedding/prioritas_{model}.npy, prioritas_{model}_topik.npy, prioritas_meta.csv
  data/pui/embedding/pui_{model}_profil.npy, pui_{model}_nama.npy, pui_{model}_meta.csv,
                     pasangan_pui_terdekat_{model}.csv   (cek kewajaran: pasangan PUI paling mirip)
  {model} = specter2 | e5q

PAKAI
  python embed_reference.py                      -> semua acuan, dua model
  python embed_reference.py acuan=pui            -> PUI saja       (acuan= pui | prioritas | semua)
  python embed_reference.py model=e5q            -> satu model     (model= specter2 | e5q | semua)
"""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "topic_modeling"))
from embed_specter2 import (ADAPTER_NAME, MAX_LENGTH, MODEL_NAME, Specter2Embedder,  # noqa: E402
                            find_base_dir, hash_teks, is_true, rapikan)

# ─────────────────────────────────────────────
# PENGATURAN
# ─────────────────────────────────────────────
CEK_N = 5
AMBANG = 0.999
SEED_CEK = 42
N_PASANGAN = 10           # pasangan PUI terdekat yang dicetak per model
E5 = dict(hf="intfloat/e5-base-v2", awalan="query: ", maks=512, batch=16)
SIDIK = {"specter2": f"{MODEL_NAME}|{ADAPTER_NAME}|{MAX_LENGTH}",
         "e5q": f"{E5['hf']}|{E5['awalan'].strip()}|{E5['maks']}"}

BASE_DIR = find_base_dir(Path(__file__).resolve())
PRIO_CSV = BASE_DIR / "data" / "prioritas_nasional" / "prioritas_nasional.csv"
PRIO_DIR = BASE_DIR / "data" / "prioritas_nasional" / "embedding"
PROFIL_CSV = BASE_DIR / "data" / "pui" / "profil_gemini.csv"
KOREKSI_CSV = BASE_DIR / "data" / "pui" / "koreksi_nama_en.csv"
PUI_DIR = BASE_DIR / "data" / "pui" / "embedding"
KORPUS_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
S2_NPY = BASE_DIR / "data" / "embedding" / "specter2.npy"
S2_META = BASE_DIR / "data" / "embedding" / "specter2_meta.csv"
E5_NPY = BASE_DIR / "data" / "embedding" / "banding" / "e5q.npy"
E5_HASH = BASE_DIR / "data" / "embedding" / "banding" / "e5q_hash.csv"


def cos(a, b) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def hash_acuan(model: str, judul: str, abstrak: str) -> str:
    """Sidik teks + model (untuk SPECTER2 sama dengan hash_pui lama di embed_pui.py)."""
    return hash_teks(f"{SIDIK[model]}\n{judul}\n{abstrak}")


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
class E5Embedder:
    """Sama dengan hitung_embedding() + teks_model() di compare_embedding.py untuk kode e5q."""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(E5["hf"])
        self.model = AutoModel.from_pretrained(E5["hf"]).to(self.dev).eval()
        print(f"  {E5['hf']} dimuat di {self.dev}")

    @staticmethod
    def gabung(judul: str, abstrak: str) -> str:
        j, a = rapikan(judul).rstrip("."), rapikan(abstrak)
        return E5["awalan"] + (j + ". " + a if a else j)

    def embed(self, teks: list) -> np.ndarray:
        out = []
        for i in range(0, len(teks), E5["batch"]):
            x = self.tokenizer(teks[i:i + E5["batch"]], padding=True, truncation=True, max_length=E5["maks"],
                               return_tensors="pt").to(self.dev)
            with self.torch.no_grad():
                h = self.model(**x).last_hidden_state
            m = x["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy().astype(np.float32))
        return np.vstack(out)


def muat(model: str):
    return Specter2Embedder() if model == "specter2" else E5Embedder()


# ─────────────────────────────────────────────
# CEK KONSISTENSI
# ─────────────────────────────────────────────
def cek_konsistensi(emb, model: str):
    df = pd.read_csv(KORPUS_CSV, dtype=str, keep_default_na=False)
    calon = df[df["layak_topik_final"].apply(is_true)].sample(frac=1, random_state=SEED_CEK)
    pilih = []
    if model == "specter2":
        meta = pd.read_csv(S2_META, dtype=str, keep_default_na=False)
        E = np.load(S2_NPY)
        idx = {p: i for i, p in enumerate(meta["paper_id"])}
        for r in calon.itertuples():
            j, a = rapikan(r.title_en), rapikan(r.abstract_en_bersih)
            i = idx.get(r.paper_id)
            if i is not None and meta.loc[i, "hash_teks"] == hash_teks(j + "\n" + a):
                pilih.append((emb.gabung(j, a), i))
            if len(pilih) == CEK_N:
                break
    else:
        E = np.load(E5_NPY)
        idx = {h: i for i, h in enumerate(pd.read_csv(E5_HASH, dtype=str)["hash"])}
        for r in calon.itertuples():
            t = emb.gabung(r.title_en, r.abstract_en_bersih)
            i = idx.get(hashlib.md5(t.encode("utf-8")).hexdigest())
            if i is not None:
                pilih.append((t, i))
            if len(pilih) == CEK_N:
                break
    if not pilih:
        raise SystemExit(f"[{model}] tidak ada paper korpus yang teksnya cocok dengan cache embedding -> cek file korpus.")
    baru = emb.embed([t for t, _ in pilih])
    c = [cos(baru[k], E[i]) for k, (_, i) in enumerate(pilih)]
    print(f"  cek konsistensi {model}: " + ", ".join(f"{x:.5f}" for x in c))
    if min(c) < AMBANG:
        raise SystemExit(f"[STOP] {model}: cosine {min(c):.5f} < {AMBANG} -> model/pustaka beda dengan saat korpus "
                         "di-embed; vektor acuan tidak sebanding dengan centroid topik.")


def embed_teks(emb, pasangan: list, label: str) -> np.ndarray:
    teks = [emb.gabung(j, a) for j, a in pasangan]
    n_tok = [len(emb.tokenizer(t, truncation=False)["input_ids"]) for t in teks]
    lewat = sum(n > 512 for n in n_tok)
    t0 = time.time()
    E = emb.embed(teks).astype(np.float32)
    print(f"  {label}: {E.shape} | token median {int(np.median(n_tok))}, maks {max(n_tok)}"
          f"{f', {lewat} TERPOTONG' if lewat else ''} | {time.time() - t0:.0f} dtk")
    return E


# ─────────────────────────────────────────────
# DATA ACUAN
# ─────────────────────────────────────────────
def data_prioritas() -> pd.DataFrame:
    if not PRIO_CSV.exists():
        raise SystemExit(f"{PRIO_CSV} belum ada.")
    p = pd.read_csv(PRIO_CSV, dtype=str, keep_default_na=False)
    if (p[["topik_en", "bidang_en", "tema_en"]].apply(lambda c: c.map(rapikan)) == "").any().any():
        raise SystemExit("prioritas_nasional.csv: ada topik_en/bidang_en/tema_en kosong.")
    bintang = p[p["topik_en"].str.contains(r"\*", regex=True)]
    if len(bintang):
        print(f"[!] topik_en masih memuat tanda '*': {bintang['id_topik'].tolist()}")
    return p


def data_pui() -> pd.DataFrame:
    """Profil PUI + koreksi nama_en (logika sama dengan embed_pui.py lama)."""
    if not PROFIL_CSV.exists():
        raise SystemExit(f"{PROFIL_CSV} belum ada -> jalankan build_pui_profile.py dulu.")
    df = pd.read_csv(PROFIL_CSV, dtype=str, keep_default_na=False)
    df["no"] = df["no"].astype(int)
    df = df.sort_values("no").reset_index(drop=True)
    if df["no"].duplicated().any():
        raise SystemExit(f"Nomor PUI duplikat: {df.loc[df['no'].duplicated(), 'no'].tolist()}")
    kosong = df[(df["nama_en"].map(rapikan) == "") | (df["bidang_fokus_en"].map(rapikan) == "")]
    if len(kosong):
        raise SystemExit(f"nama_en/bidang_fokus_en kosong untuk no. {kosong['no'].tolist()} -> perbaiki profil dulu.")
    if "status_gemini" in df:
        belum = df[df["status_gemini"] != "sukses"]
        if len(belum):
            print(f"[!] status_gemini bukan 'sukses': no. {belum['no'].tolist()}")
    if "perlu_dicek" in df:
        dicek = df[df["perlu_dicek"].map(rapikan) != ""]
        if len(dicek):
            print("[i] perlu_dicek terisi (pastikan sudah direview): "
                  + ", ".join(f"{r.no} ({r.perlu_dicek})" for r in dicek.itertuples()))

    df["nama_en_gemini"] = df["nama_en"].map(rapikan)
    df["nama_en"] = df["nama_en_gemini"]
    df["alasan_koreksi_nama"] = ""
    df["bidang_fokus_en"] = df["bidang_fokus_en"].map(rapikan)
    if KOREKSI_CSV.exists():
        k = pd.read_csv(KOREKSI_CSV, dtype=str, keep_default_na=False)
        k["no"] = k["no"].astype(int)
        if k["no"].duplicated().any():
            raise SystemExit(f"koreksi_nama_en.csv: nomor ganda {k.loc[k['no'].duplicated(), 'no'].tolist()}")
        tak_ada = sorted(set(k["no"]) - set(df["no"]))
        if tak_ada:
            raise SystemExit(f"koreksi_nama_en.csv: nomor tidak ada di profil: {tak_ada}")
        posisi = {n: i for i, n in enumerate(df["no"])}
        print(f"Koreksi nama_en: {len(k)} baris ({KOREKSI_CSV.name})")
        for r in k.itertuples():
            baru = rapikan(r.nama_en_koreksi)
            if not baru:
                raise SystemExit(f"koreksi_nama_en.csv: nama_en_koreksi kosong untuk no. {r.no}")
            i = posisi[r.no]
            df.loc[i, "nama_en"] = baru
            df.loc[i, "alasan_koreksi_nama"] = rapikan(r.alasan)
    else:
        print(f"[i] {KOREKSI_CSV.name} tidak ada -> nama_en dari Gemini dipakai apa adanya.")
    return df


# ─────────────────────────────────────────────
# SIMPAN
# ─────────────────────────────────────────────
def simpan_pui(model: str, pui: pd.DataFrame, Ep: np.ndarray, En: np.ndarray):
    PUI_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PUI_DIR / f"pui_{model}_profil.npy", Ep)
    np.save(PUI_DIR / f"pui_{model}_nama.npy", En)
    meta = pd.DataFrame({
        "baris": range(len(pui)), "no": pui["no"], "nama_pui": pui["nama_pui"],
        "perguruan_tinggi": pui["perguruan_tinggi"], "tingkat": pui.get("tingkat", ""),
        "nama_en": pui["nama_en"], "nama_en_gemini": pui["nama_en_gemini"],
        "alasan_koreksi_nama": pui["alasan_koreksi_nama"],
        "kata_bidang_fokus": [len(f.split()) for f in pui["bidang_fokus_en"]],
        "hash_profil": [hash_acuan(model, n, f) for n, f in zip(pui["nama_en"], pui["bidang_fokus_en"])],
        "hash_nama": [hash_acuan(model, n, "") for n in pui["nama_en"]],
        "model": SIDIK[model],
        "cos_nama_vs_profil": [round(cos(a, b), 4) for a, b in zip(Ep, En)],
    })
    meta.to_csv(PUI_DIR / f"pui_{model}_meta.csv", index=False, encoding="utf-8")

    c = meta["cos_nama_vs_profil"]
    print(f"  cosine nama-saja vs profil: median {c.median():.3f}, min {c.min():.3f} "
          f"(no. {meta.loc[c.idxmin(), 'no']})")
    Z = Ep / np.linalg.norm(Ep, axis=1, keepdims=True)
    S = Z @ Z.T
    iu = np.triu_indices(len(S), k=1)
    urut = np.argsort(-S[iu])
    pas = pd.DataFrame([{
        "no_a": meta.loc[iu[0][k], "no"], "nama_a": meta.loc[iu[0][k], "nama_en"],
        "no_b": meta.loc[iu[1][k], "no"], "nama_b": meta.loc[iu[1][k], "nama_en"],
        "cosine": round(float(S[iu][k]), 4),
    } for k in urut])
    pas.to_csv(PUI_DIR / f"pasangan_pui_terdekat_{model}.csv", index=False, encoding="utf-8")
    print(f"  cosine antar-PUI: median {np.median(S[iu]):.3f}, P95 {np.percentile(S[iu], 95):.3f}; "
          f"{N_PASANGAN} pasangan paling mirip (cek: masuk akal secara bidang?):")
    for r in pas.head(N_PASANGAN).itertuples():
        print(f"    {r.cosine:.3f}  {r.no_a:>2} {r.nama_a[:42]:<42} | {r.no_b:>2} {r.nama_b[:42]}")


def jalankan(model: str, p, pui):
    print(f"\n=== {model} ===")
    emb = muat(model)
    cek_konsistensi(emb, model)
    if p is not None:
        PRIO_DIR.mkdir(parents=True, exist_ok=True)
        utama = [(r.topik_en, f"{rapikan(r.bidang_en)}. {rapikan(r.tema_en)}") for r in p.itertuples()]
        np.save(PRIO_DIR / f"prioritas_{model}.npy", embed_teks(emb, utama, "prioritas (topik + bidang/tema)"))
        np.save(PRIO_DIR / f"prioritas_{model}_topik.npy",
                embed_teks(emb, [(r.topik_en, "") for r in p.itertuples()], "prioritas (topik saja)"))
    if pui is not None:
        Ep = embed_teks(emb, list(zip(pui["nama_en"], pui["bidang_fokus_en"])), "PUI profil")
        En = embed_teks(emb, [(n, "") for n in pui["nama_en"]], "PUI nama saja")
        simpan_pui(model, pui, Ep, En)


def main():
    arg = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    pilihan = {"semua": ["specter2", "e5q"], "specter2": ["specter2"], "e5q": ["e5q"]}
    model = arg.get("model", "semua")
    if model not in pilihan:
        raise SystemExit("model= specter2 | e5q | semua")
    acuan = arg.get("acuan", "semua")
    if acuan not in ("semua", "pui", "prioritas"):
        raise SystemExit("acuan= pui | prioritas | semua")
    p = data_prioritas() if acuan in ("semua", "prioritas") else None
    pui = data_pui() if acuan in ("semua", "pui") else None
    print(f"Prioritas nasional: {len(p) if p is not None else '(dilewati)'} | "
          f"PUI: {len(pui) if pui is not None else '(dilewati)'}")
    print("ATURAN: skor memakai model topic modeling FINAL; model lain hanya uji sensitivitas.")
    for m in pilihan[model]:
        jalankan(m, p, pui)
    if p is not None:
        cols = [c for c in ["id_topik", "no_bidang", "bidang", "tema", "topik", "topik_en", "translate_model"]
                if c in p.columns]
        p[cols].to_csv(PRIO_DIR / "prioritas_meta.csv", index=False, encoding="utf-8")
    print(f"\nSelesai -> {PRIO_DIR}  dan  {PUI_DIR}")


if __name__ == "__main__":
    main()