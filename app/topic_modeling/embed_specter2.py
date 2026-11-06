"""
app/topic_modeling/embed_specter2.py

Tahap 1: embedding dokumen dengan SPECTER2 (allenai/specter2_base + adapter 'proximity').

Input : data/publikasi/final/corpus_siap_topik.csv   (hasil clean_text.py)
Output: data/embedding/specter2.npy                  (float32, 1 baris = 1 paper, urut sama dgn meta)
        data/embedding/specter2_meta.csv             (paper_id, jenis_teks, hash_teks, layak_topik_final)

Teks yang di-embed (konvensi resmi SPECTER2: judul + [SEP] + abstrak):
  - layak_topik_final = True  -> title_en [SEP] abstract_en_bersih        (dipakai membentuk topik)
  - lainnya (tanpa abstrak/abstrak rusak) -> judul saja                   (TIDAK ikut membentuk topik;
    nanti hanya ditempelkan ke topik terdekat supaya tetap terhitung di Kriteria 1)
Cache: embedding lama dipakai ulang kalau teksnya sama (hash) -> aman dijalankan ulang / dilanjutkan.

Butuh: pip install torch transformers adapters pandas numpy
"""

import hashlib
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from adapters import AutoAdapterModel
from transformers import AutoTokenizer

MODEL_NAME = "allenai/specter2_base"
ADAPTER_NAME = "allenai/specter2"          # adapter 'proximity' -> utk kemiripan/klaster dokumen
BATCH_SIZE = 16
MAX_LENGTH = 512


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
INPUT_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
EMB_DIR = BASE_DIR / "data" / "embedding"
EMB_NPY = EMB_DIR / "specter2.npy"
META_CSV = EMB_DIR / "specter2_meta.csv"


def is_true(v) -> bool:
    return str(v).strip().lower() == "true"


def rapikan(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def hash_teks(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


class Specter2Embedder:
    def __init__(self, device=None):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoAdapterModel.from_pretrained(MODEL_NAME)
        self.model.load_adapter(ADAPTER_NAME, source="hf", load_as="proximity", set_active=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        print(f"SPECTER2 dimuat di device: {self.device}")

    def gabung(self, judul: str, abstrak: str) -> str:
        return judul + self.tokenizer.sep_token + abstrak if abstrak else judul

    def embed(self, teks: list) -> np.ndarray:
        hasil = []
        t0 = time.time()
        for i in range(0, len(teks), BATCH_SIZE):
            batch = teks[i:i + BATCH_SIZE]
            inputs = self.tokenizer(batch, padding=True, truncation=True, return_tensors="pt",
                                    return_token_type_ids=False, max_length=MAX_LENGTH).to(self.device)
            with torch.no_grad():
                out = self.model(**inputs)
            hasil.append(out.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32))   # token [CLS]
            selesai = min(i + BATCH_SIZE, len(teks))
            if selesai % (BATCH_SIZE * 10) == 0 or selesai == len(teks):
                print(f"  {selesai}/{len(teks)}  ({time.time() - t0:.0f} dtk)")
        return np.vstack(hasil) if hasil else np.zeros((0, 768), dtype=np.float32)


def main():
    if not INPUT_CSV.exists():
        raise SystemExit(f"{INPUT_CSV} belum ada -> jalankan clean_text.py dulu.")
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    if df["paper_id"].duplicated().any():
        raise SystemExit("paper_id duplikat -> perbaiki dulu.")
    layak = df["layak_topik_final"].apply(is_true)
    print(f"Total {len(df)} paper | layak_topik_final {int(layak.sum())} | judul saja {int((~layak).sum())}")

    emb_model = None
    teks, jenis = [], []
    for _, r in df.iterrows():
        if is_true(r["layak_topik_final"]):
            teks.append((rapikan(r["title_en"]), rapikan(r["abstract_en_bersih"])))
            jenis.append("judul+abstrak")
        else:
            judul = rapikan(r.get("title_en", "")) or rapikan(r.get("judul", ""))
            teks.append((judul, ""))
            jenis.append("judul_en" if rapikan(r.get("title_en", "")) else "judul_asli")

    # hash dihitung dari teks polos (tanpa sep token) supaya tak perlu memuat model utk cek cache
    hashes = [hash_teks(j + "\n" + a) for j, a in teks]
    lama = {}
    if EMB_NPY.exists() and META_CSV.exists():
        e_lama = np.load(EMB_NPY)
        m_lama = pd.read_csv(META_CSV, dtype=str, keep_default_na=False)
        lama = {h: e_lama[i] for i, h in enumerate(m_lama["hash_teks"]) if i < len(e_lama)}
        print(f"Cache: {len(lama)} embedding lama")

    perlu = [i for i, h in enumerate(hashes) if h not in lama]
    print(f"Perlu di-embed: {len(perlu)}")
    if perlu:
        emb_model = Specter2Embedder()
        baru = emb_model.embed([emb_model.gabung(*teks[i]) for i in perlu])
        for k, i in enumerate(perlu):
            lama[hashes[i]] = baru[k]

    E = np.vstack([lama[h] for h in hashes]).astype(np.float32)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_NPY, E)
    pd.DataFrame({"paper_id": df["paper_id"], "jenis_teks": jenis, "hash_teks": hashes,
                  "layak_topik_final": layak.map({True: "True", False: "False"})}).to_csv(
        META_CSV, index=False, encoding="utf-8")
    print(f"\nEmbedding: {E.shape} -> {EMB_NPY}")
    print(pd.Series(jenis).value_counts().to_string())
    n_asli = jenis.count("judul_asli")
    if n_asli:
        print(f"[i] {n_asli} paper hanya punya judul BELUM diterjemahkan (mungkin bahasa Indonesia) -> "
              "penempelan topiknya kurang andal (ditandai di tahap topic modeling).")


if __name__ == "__main__":
    main()