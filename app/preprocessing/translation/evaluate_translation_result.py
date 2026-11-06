"""
app/preprocessing/translation/evaluasi_terjemahan.py

Evaluasi OTOMATIS kualitas terjemahan Gemini (ID -> EN), tanpa terjemahan referensi:
  1. COMET-Kiwi (Unbabel/wmt22-cometkiwi-da)  : quality estimation (QE) per kalimat
  2. LaBSE cosine similarity (multibahasa)     : apakah makna sumber & terjemahan tetap sama

Yang dievaluasi HANYA teks yang benar-benar diterjemahkan Gemini (dari translate_notes):
  - judul : "judul diterjemahkan" (termasuk judul paper tanpa abstrak)
  - abstrak: "abstrak diterjemahkan" (TIDAK termasuk ekstraksi bilingual / split marker, karena itu
             terjemahan buatan penulis sendiri; juga tidak termasuk '1 versi dari 2 bahasa non-EN'
             dan abstrak yang sumbernya berisi sisa format Word/HTML -> dicatat sebagai 'dilewati')
  - yang dinilai: output Gemini MENTAH (title_en / abstract_en), BUKAN versi setelah clean_text

Kenapa per kalimat: COMET-Kiwi dirancang utk kalimat; sumber+terjemahan digabung dgn batas ~512 token,
abstrak panjang akan terpotong diam-diam. Jadi abstrak dipecah per kalimat, lalu kalimat sumber
dipasangkan dgn kalimat terjemahan:
  - jumlah kalimat sama  -> dipasangkan 1-1 (dicek dgn LaBSE)
  - jumlah beda          -> penyelarasan monoton berbasis LaBSE (pasangan 1-1, 1-2, 2-1, 2-2)
  - tidak bisa diselaraskan (rasio jumlah kalimat > 2) -> seluruh abstrak jadi 1 pasangan, ditandai

Output:
  data/review/eval_terjemahan_segmen.csv   (1 baris = 1 pasangan kalimat)
  data/review/eval_terjemahan_dokumen.csv  (1 baris = 1 judul / 1 abstrak; skor rata2 & minimum)
  data/cache/eval_terjemahan/              (cache embedding & skor -> aman dijalankan ulang / dilanjutkan)

Instalasi (DISARANKAN env terpisah: unbabel-comet butuh numpy < 2, bisa bentrok dgn env BERTopic):
  conda create -n evalterjemah python=3.11 -y
  conda activate evalterjemah
  pip install torch --index-url https://download.pytorch.org/whl/cpu      (versi CPU, lebih kecil)
  pip install unbabel-comet sentence-transformers pandas python-dotenv
Model COMET-Kiwi bersifat gated: login huggingface.co, buka halaman Unbabel/wmt22-cometkiwi-da,
setujui lisensinya, buat Access Token (Read), lalu isi HF_TOKEN=... di .env (atau `huggingface-cli login`).
"""

import gc
import hashlib
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

PAKAI_GPU = False          # True kalau GPU laptop kuat (>= 6 GB VRAM); default CPU
BATCH_KIWI = 8             # CPU: 8 cukup; GPU: 16-32
BATCH_LABSE = 32
MODEL_KIWI = "Unbabel/wmt22-cometkiwi-da"
MODEL_LABSE = "sentence-transformers/LaBSE"
MAKS_SPAN = 2              # penyelarasan: gabungan maksimal 2 kalimat per sisi
SIM_RAGU = 0.5             # pasangan kalimat dgn LaBSE < ini ditandai (kemungkinan salah pasang / terjemahan meleset)
SIMPAN_TIAP = 400          # simpan cache skor Kiwi tiap N segmen
BATAS_UJI = None           # mis. 20 -> hanya 20 judul + 20 abstrak (uji coba cepat); None = semua


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
INPUT_CSV = BASE_DIR / "data" / "publikasi" / "final" / "corpus_translated.csv"
OUT_SEG = BASE_DIR / "data" / "review" / "eval_terjemahan_segmen.csv"
OUT_DOK = BASE_DIR / "data" / "review" / "eval_terjemahan_dokumen.csv"
CACHE_DIR = BASE_DIR / "data" / "cache" / "eval_terjemahan"
CACHE_EMB = CACHE_DIR / "labse_emb.npz"
CACHE_KIWI = CACHE_DIR / "kiwi_skor.csv"

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # Windows tanpa Developer Mode: cache tetap jalan

try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass


def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def rapikan(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


# ─────────────────────────────────────────────
# 1. PEMECAH KALIMAT (ID & EN), paham singkatan
# ─────────────────────────────────────────────
SINGKATAN = {"no", "vol", "pt", "cv", "tbk", "al", "dll", "dsb", "dkk", "tsb", "yth", "sdr", "fig", "tab", "eq",
             "e.g", "i.e", "etc", "vs", "dr", "prof", "ir", "st", "mr", "mrs", "ms", "jl", "hal", "ed", "eds",
             "approx", "ca", "cf", "resp", "min", "max", "kg", "km", "mm", "cm", "sec", "jan", "feb", "mar",
             "apr", "jun", "jul", "aug", "agu", "sep", "sept", "oct", "okt", "nov", "dec", "des"}
CALON_BATAS = re.compile(r"[.!?](?:[\"'”’)\]]*)\s+(?=[\"'“‘(\[]?[A-Z0-9])")


def pecah_kalimat(teks: str) -> list:
    teks = rapikan(teks)
    if not teks:
        return []
    hasil, awal = [], 0
    for m in CALON_BATAS.finditer(teks):
        sebelum = teks[awal:m.start() + 1]
        kata = re.findall(r"([A-Za-z][A-Za-z.]*)\.$", sebelum)
        k = kata[0].lower().rstrip(".") if kata else ""
        if k in SINGKATAN or (len(k) == 1 and k.isalpha()):      # singkatan / inisial -> bukan akhir kalimat
            continue
        potong = teks[awal:m.end()].strip()
        if len(re.findall(r"[A-Za-z]", potong)) >= 3:
            hasil.append(potong)
            awal = m.end()
    sisa = teks[awal:].strip()
    if sisa:
        if hasil and len(re.findall(r"[A-Za-z]", sisa)) < 3:
            hasil[-1] += " " + sisa
        else:
            hasil.append(sisa)
    return hasil


# ─────────────────────────────────────────────
# 2. PILIH TEKS YANG DIEVALUASI
# ─────────────────────────────────────────────
def pilih_dokumen(df: pd.DataFrame) -> tuple:
    dok, lewat = [], []
    kol_prodi = "prodi" if "prodi" in df.columns else None
    for _, r in df.iterrows():
        notes = str(r.get("translate_notes", ""))
        status = str(r.get("translate_status", ""))
        if not status.startswith("success"):
            continue
        prodi = r[kol_prodi] if kol_prodi else ""
        if "judul diterjemahkan" in notes and rapikan(r["judul"]) and rapikan(r["title_en"]):
            dok.append({"paper_id": r["paper_id"], "jenis": "judul", "src": rapikan(r["judul"]),
                        "mt": rapikan(r["title_en"]), "prodi": prodi})
        if "abstrak diterjemahkan" in notes:
            if "1 versi" in notes or "Word/HTML" in notes:
                lewat.append({"paper_id": r["paper_id"], "alasan": notes})
                continue
            if rapikan(r["abstract"]) and rapikan(r["abstract_en"]):
                dok.append({"paper_id": r["paper_id"], "jenis": "abstrak", "src": rapikan(r["abstract"]),
                            "mt": rapikan(r["abstract_en"]), "prodi": prodi})
    dok = pd.DataFrame(dok)
    if BATAS_UJI:
        dok = pd.concat([dok[dok["jenis"] == j].head(BATAS_UJI) for j in ("judul", "abstrak")])
    return dok.reset_index(drop=True), pd.DataFrame(lewat)


# ─────────────────────────────────────────────
# 3. LaBSE (dgn cache)
# ─────────────────────────────────────────────
class Labse:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        dev = "cuda" if PAKAI_GPU else "cpu"
        self.model = SentenceTransformer(MODEL_LABSE, device=dev)
        self.cache = {}
        if CACHE_EMB.exists():
            z = np.load(CACHE_EMB)
            self.cache = dict(zip(z["kunci"].tolist(), z["vektor"]))
            print(f"Cache LaBSE: {len(self.cache)} teks")

    def siapkan(self, teks: list):
        baru = sorted({t for t in teks if md5(t) not in self.cache})
        if baru:
            print(f"LaBSE: meng-embed {len(baru)} teks baru ...")
            v = self.model.encode(baru, batch_size=BATCH_LABSE, show_progress_bar=True,
                                  normalize_embeddings=True, convert_to_numpy=True)
            for t, x in zip(baru, v):
                self.cache[md5(t)] = x.astype(np.float32)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(CACHE_EMB, kunci=np.array(list(self.cache.keys())), vektor=np.vstack(list(self.cache.values())))

    def sim(self, a: str, b: str) -> float:
        return float(self.cache[md5(a)] @ self.cache[md5(b)])


# ─────────────────────────────────────────────
# 4. PENYELARASAN KALIMAT (monoton, DP)
# ─────────────────────────────────────────────
LANGKAH = [(1, 1), (1, 2), (2, 1), (2, 2)]


def span_teks(kal: list) -> list:
    return [" ".join(kal[i:i + k]) for k in range(1, MAKS_SPAN + 1) for i in range(len(kal) - k + 1)]


def selaraskan(src: list, mt: list, labse: Labse) -> tuple:
    """Return (daftar pasangan (src_teks, mt_teks, tipe), status)."""
    n, m = len(src), len(mt)
    if n == 0 or m == 0:
        return [], "kosong"
    if n == m:
        return [(src[i], mt[i], "1-1") for i in range(n)], "sama_jumlah"
    if max(n, m) > 2 * min(n, m):
        return [(" ".join(src), " ".join(mt), "utuh")], "tidak_selaras"
    NEG = -1e9
    dp = np.full((n + 1, m + 1), NEG)
    dari = {}
    dp[0, 0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if dp[i, j] == NEG:
                continue
            for a, b in LANGKAH:
                if i + a > n or j + b > m:
                    continue
                s = labse.sim(" ".join(src[i:i + a]), " ".join(mt[j:j + b]))
                if dp[i, j] + s > dp[i + a, j + b]:
                    dp[i + a, j + b] = dp[i, j] + s
                    dari[(i + a, j + b)] = (i, j, a, b)
    if dp[n, m] == NEG:
        return [(" ".join(src), " ".join(mt), "utuh")], "tidak_selaras"
    pasangan, (i, j) = [], (n, m)
    while (i, j) != (0, 0):
        pi, pj, a, b = dari[(i, j)]
        pasangan.append((" ".join(src[pi:i]), " ".join(mt[pj:j]), f"{a}-{b}"))
        i, j = pi, pj
    return pasangan[::-1], "diselaraskan"


# ─────────────────────────────────────────────
# 5. COMET-Kiwi (dgn cache)
# ─────────────────────────────────────────────
def muat_cache_kiwi() -> dict:
    if CACHE_KIWI.exists():
        c = pd.read_csv(CACHE_KIWI, dtype={"kunci": str})
        return dict(zip(c["kunci"], c["kiwi"]))
    return {}


def simpan_cache_kiwi(cache: dict):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"kunci": list(cache.keys()), "kiwi": list(cache.values())}).to_csv(CACHE_KIWI, index=False)


def unduh_kiwi() -> str:
    """Unduh model lewat huggingface_hub LANGSUNG (download_model milik COMET menelan pesan error aslinya
    dan selalu bilang 'not supported'). Return path checkpoints/model.ckpt."""
    from huggingface_hub import snapshot_download
    token = os.environ.get("HF_TOKEN") or None
    print(f"HF_TOKEN terbaca: {'ya (' + token[:5] + '...)' if token else 'TIDAK'}")
    for coba in range(1, 4):
        try:
            repo = snapshot_download(repo_id=MODEL_KIWI, token=token)
            break
        except Exception as e:  # noqa: BLE001
            nama, pesan = type(e).__name__, str(e)
            print(f"\n[x] Percobaan {coba}: {nama}: {pesan[:400]}")
            if "Gated" in nama or "gated" in pesan.lower() or "403" in pesan:
                raise SystemExit(
                    "-> Akses model DITOLAK. Cek:\n"
                    "   1. Sudah klik setujui lisensi di https://huggingface.co/Unbabel/wmt22-cometkiwi-da "
                    "(login dgn akun yg sama dgn token)?\n"
                    "   2. Kalau token jenis 'Fine-grained': centang 'Read access to contents of all public gated "
                    "repos you can access', atau buat token jenis 'Read' saja.")
            if "401" in pesan or "Unauthorized" in pesan or "RepositoryNotFound" in nama:
                raise SystemExit("-> Token tidak valid / tidak terbaca. Cek baris HF_TOKEN=... di .env "
                                 "(tanpa tanda kutip & spasi).")
            if coba == 3:
                raise SystemExit("-> Gagal 3x (kemungkinan koneksi putus / disk penuh). Jalankan ulang; bagian yang "
                                 "sudah terunduh dilanjutkan.")
            time.sleep(10)
    path = Path(repo) / "checkpoints" / "model.ckpt"
    if not path.exists():
        raise SystemExit(f"Unduhan selesai tapi {path} tidak ada -> hapus folder cache model lalu ulangi.")
    return str(path)


def jalankan_kiwi(seg: pd.DataFrame) -> list:
    cache = muat_cache_kiwi()
    kunci = [md5(s + "\n||\n" + t) for s, t in zip(seg["src"], seg["mt"])]
    perlu = [i for i, k in enumerate(kunci) if k not in cache]
    print(f"COMET-Kiwi: {len(seg)} segmen | dari cache {len(seg) - len(perlu)} | perlu dihitung {len(perlu)}")
    if perlu:
        from comet import load_from_checkpoint
        path = unduh_kiwi()
        model = load_from_checkpoint(path)
        gpus = 1 if PAKAI_GPU else 0
        t0 = time.time()
        for awal in range(0, len(perlu), SIMPAN_TIAP):
            blok = perlu[awal:awal + SIMPAN_TIAP]
            data = [{"src": seg.at[i, "src"], "mt": seg.at[i, "mt"]} for i in blok]
            out = model.predict(data, batch_size=BATCH_KIWI, gpus=gpus, progress_bar=True)
            for i, s in zip(blok, out.scores):
                cache[kunci[i]] = float(s)
            simpan_cache_kiwi(cache)
            print(f"  {min(awal + SIMPAN_TIAP, len(perlu))}/{len(perlu)} segmen ({time.time() - t0:.0f} dtk)")
    return [cache[k] for k in kunci]


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    dok, lewat = pilih_dokumen(df)
    print(f"Dievaluasi: judul {int((dok['jenis'] == 'judul').sum())} | abstrak {int((dok['jenis'] == 'abstrak').sum())}"
          f" | abstrak dilewati {len(lewat)}")

    # pecah kalimat (judul = 1 segmen utuh)
    dok["kal_src"] = [[s] if j == "judul" else pecah_kalimat(s) for j, s in zip(dok["jenis"], dok["src"])]
    dok["kal_mt"] = [[t] if j == "judul" else pecah_kalimat(t) for j, t in zip(dok["jenis"], dok["mt"])]

    # LaBSE: embed semua potongan yang mungkin dibutuhkan
    labse = Labse()
    teks = []
    for ks, km in zip(dok["kal_src"], dok["kal_mt"]):
        if len(ks) == len(km):
            teks += ks + km
        else:
            teks += span_teks(ks) + span_teks(km) + [" ".join(ks), " ".join(km)]
    labse.siapkan(teks)

    # selaraskan
    seg_rows, status_dok = [], []
    for d, r in dok.iterrows():
        pasangan, status = selaraskan(r["kal_src"], r["kal_mt"], labse)
        status_dok.append(status)
        for k, (s, t, tipe) in enumerate(pasangan):
            seg_rows.append({"paper_id": r["paper_id"], "jenis": r["jenis"], "prodi": r["prodi"], "seg": k,
                             "tipe_pasangan": tipe, "src": s, "mt": t, "labse_sim": round(labse.sim(s, t), 4),
                             "n_karakter_src": len(s)})
    dok["status_selaras"] = status_dok
    seg = pd.DataFrame(seg_rows)
    print("\nStatus penyelarasan abstrak:")
    print(dok.loc[dok["jenis"] == "abstrak", "status_selaras"].value_counts().to_string())

    # bebaskan memori LaBSE sebelum memuat COMET-Kiwi
    del labse
    gc.collect()

    seg["kiwi"] = np.round(jalankan_kiwi(seg), 4)
    seg["labse_ragu"] = seg["labse_sim"] < SIM_RAGU
    OUT_SEG.parent.mkdir(parents=True, exist_ok=True)
    seg.to_csv(OUT_SEG, index=False, encoding="utf-8-sig")

    # agregasi per dokumen (rata-rata tertimbang panjang kalimat sumber + nilai minimum)
    def agregat(g):
        w = g["n_karakter_src"].clip(lower=1)
        return pd.Series({"n_segmen": len(g),
                          "kiwi_rata2": round(float(np.average(g["kiwi"], weights=w)), 4),
                          "kiwi_min": g["kiwi"].min(),
                          "labse_rata2": round(float(np.average(g["labse_sim"], weights=w)), 4),
                          "labse_min": g["labse_sim"].min(),
                          "n_segmen_labse_ragu": int(g["labse_ragu"].sum())})
    agg = seg.groupby(["paper_id", "jenis"]).apply(agregat).reset_index()
    out = dok[["paper_id", "jenis", "prodi", "status_selaras", "src", "mt"]].merge(agg, on=["paper_id", "jenis"])
    out.to_csv(OUT_DOK, index=False, encoding="utf-8-sig")

    # ── ringkasan ──
    print("\n" + "=" * 80 + "\nRINGKASAN\n" + "=" * 80)
    for j in ("judul", "abstrak"):
        o = out[out["jenis"] == j]
        if o.empty:
            continue
        print(f"\n[{j}] n={len(o)}")
        print("  COMET-Kiwi : " + " | ".join(f"p{p}={np.percentile(o['kiwi_rata2'], p):.3f}" for p in (5, 25, 50, 75, 95)))
        print("  LaBSE sim  : " + " | ".join(f"p{p}={np.percentile(o['labse_rata2'], p):.3f}" for p in (5, 25, 50, 75, 95)))
        print(f"  korelasi Spearman Kiwi vs LaBSE: {o['kiwi_rata2'].corr(o['labse_rata2'], method='spearman'):.3f}")
        print(f"  10 skor Kiwi terendah:")
        for _, r in o.nsmallest(10, "kiwi_rata2").iterrows():
            print(f"    {r['paper_id']} kiwi {r['kiwi_rata2']:.3f} labse {r['labse_rata2']:.3f} | {r['src'][:70]}")
    n_ragu = int(seg["labse_ragu"].sum())
    print(f"\nPasangan kalimat dgn LaBSE < {SIM_RAGU}: {n_ragu} dari {len(seg)} (cek: salah pasang atau terjemahan meleset)")
    print(f"\nOutput:\n  {OUT_SEG}\n  {OUT_DOK}")
    if len(lewat):
        print(f"  ({len(lewat)} abstrak dilewati: sumbernya 2 bahasa non-EN atau berisi sisa format Word/HTML)")


if __name__ == "__main__":
    main()