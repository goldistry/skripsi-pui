"""
app/topic_modeling/nilai_ai.py   v1.3 (10 Nov 2026: + folder=tahapC_e5 (tahap C di ruang E5); v1.2: + folder=tahapE;
                                  v1.1 3 Nov 2026)
(sefolder dengan analisis_embedding.py; jalankan SETELAH  python analisis_embedding.py sendiri)

v1.1: argumen folder=tahapC -> menilai file buta tahap C (HDBSCAN vs K-Means; dibuat  python tahap_c.py jalankan).
      Tanpa argumen folder = uji embedding seperti v1.0 (tidak berubah).
      Contoh:  python nilai_ai.py folder=tahapC
               python nilai_ai.py folder=tahapC model=<nama-model-lain>

Penilai AI untuk penilaian manual uji embedding (desain gabungan buta). Membaca file BUTA
seleksi/sendiri/sesi1/nilai_topik (semua topik semua kandidat dicampur acak, tanpa kode kandidat, tanpa jumlah
paper) dan meminta Gemini menilai SETIAP topik dengan rubrik 1/2/3 yang sama dengan penilai manusia.

DESAIN
  - Satu panggilan API per topik: model hanya melihat satu topik -> tidak bisa membandingkan antar-topik atau
    menebak kandidat. Kunci kandidat (_kunci_sendiri) tidak pernah dibaca skrip ini.
  - Setiap topik dinilai ULANGAN kali (panggilan terpisah). Nilai yang dipakai rekap = ulangan 1 (ditetapkan di
    depan); ulangan 2 hanya untuk mengukur konsistensi model (kolom nilai_ulang).
  - Temperature: bawaan model. Google menyarankan temperature 1.0 untuk Gemini 3 (di bawah 1 bisa berulang/looping),
    jadi hasil tidak 100% sama kalau diulang -> konsistensi diukur, bukan diasumsikan.
  - Penilai kedua: jalankan lagi dengan model lain ->  python nilai_ai.py model=<nama-model>
    Hasil tiap model di folder sendiri: seleksi/sendiri/penilai_<model>/
  - Lanjut (resume): topik yang sudah punya nilai valid TIDAK dinilai ulang. Jangan menghapus hasil untuk
    "mencoba lagi" -> itu memilih hasil, bukan menguji (lihat aturan_tambahan_ai.txt).

Output (seleksi/sendiri/):
  penilai_<model>/nilai_topik.csv   id, kolom isi, nilai, catatan, nilai_ulang, catatan_ulang
  penilai_<model>/log_respons.jsonl jawaban mentah setiap panggilan (untuk lampiran)
  penilai_<model>/info.json         model, thinking, temperature, prompt, waktu, sidik file input
  aturan_tambahan_ai.txt            aturan desain penilai AI, ditulis SEBELUM hasil pertama keluar
Setelah selesai: python analisis_embedding.py validasi -> isi sampel validasi -> cek -> rekap.

API KEY: dibaca dari .env / terminal: GEMINI_API_KEY, GEMINI_API_KEY_2, ... (sama dengan translate.py).
  Kena limit (429) -> pindah key; semua kena limit per-menit -> tunggu 65 dtk; limit harian habis / server sibuk
  terus -> berhenti rapi, progres tersimpan, jalankan ulang nanti.
"""

import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
load_dotenv(dotenv_path=BASE_DIR / ".env")

FOLDER_PENILAIAN = {
    "embedding": BASE_DIR / "data" / "topik" / "grid_embedding" / "seleksi" / "sendiri",   # uji embedding (v1.0)
    "tahapC": BASE_DIR / "data" / "topik" / "tahapC",                                     # HDBSCAN vs K-Means
    "tahapE": BASE_DIR / "data" / "topik" / "tahapE",                                     # SPECTER2 vs E5 (v1.2)
    "tahapC_e5": BASE_DIR / "data" / "topik" / "tahapC_e5",                               # tahap C ruang E5 (v1.3)
}
FOLDER = "embedding"                   # diganti lewat argumen folder=...
DIR_SENDIRI = FOLDER_PENILAIAN[FOLDER]
DIR_SESI1 = DIR_SENDIRI / "sesi1"
SKRIP_ASAL = {"embedding": "analisis_embedding.py", "tahapC": "tahap_c.py", "tahapE": "tahap_c.py banding=embedding",
              "tahapC_e5": "tahap_c.py ruang=e5"}

MODEL_NAME = "gemini-3.5-flash-lite"   # penilai 1; penilai 2 lewat argumen model=...
THINKING_LEVEL = "medium"              # None = tanpa thinking_config (kalau model menolak, otomatis dimatikan)
TEMPERATURE = None                     # None = bawaan model (disarankan Google untuk Gemini 3)
ULANGAN = 2                            # 1 = sekali; 2 = dinilai dua kali (ulangan 2 hanya untuk konsistensi)
SLEEP_BETWEEN_CALLS = 4.5
SAVE_EVERY_N = 10
TUNGGU_LIMIT_MENIT = 65
MAKS_PUTARAN_LIMIT = 5
MAKS_SIBUK = 10
KOLOM_ISI = ["kata_kunci", "prodi_teratas", "judul_khas", "judul_acak"]

SYSTEM_PROMPT = """Kamu menilai kualitas topik riset hasil pengelompokan otomatis publikasi dosen sebuah universitas.
Kamu akan menerima SATU topik dengan kolom:
- kata_kunci: 10 kata paling khas topik
- prodi_teratas: 3 program studi penulis terbanyak
- judul_khas: 3 judul paling dekat dengan pusat topik (contoh terbaik, cenderung rapi)
- judul_acak: judul anggota yang diambil acak (gambaran isi topik yang SEBENARNYA; beri bobot lebih pada kolom ini)

Beri nilai 1, 2, atau 3:
3 = satu fokus riset yang jelas dan bisa diberi nama singkat
2 = sebagian besar nyambung, tetapi ada campuran
1 = campur aduk / tidak bisa diberi nama
Kalau judul acak tidak nyambung dengan kata kunci, topiknya campuran. Judul acak hanya sampel kecil; kalau ragu
antara dua nilai, pilih yang paling sesuai dengan SEMUA kolom.

Kasus khusus:
- Topik nyambung tetapi terasa lebih bagus dipisah: coba beri nama singkat TANPA kata "dan". Bisa -> 3. Hanya bisa
  dengan "X dan Y" karena X dan Y bidang yang berbeda -> 2. Topik yang luas tetapi satu bidang bukan campuran;
  jangan turunkan nilai hanya karena luas.
- Kata kunci aneh / terlalu spesifik (nama merek, nama tempat, istilah sangat sempit): nilai tetap berdasarkan judul.
  Kalau judul-judulnya satu fokus, nilai tidak turun; sebutkan di catatan. Turunkan hanya kalau kata itu menandai
  sekelompok judul yang fokusnya berbeda dari sisanya. Tentukan arti kata dari judul (mis. "pet" bisa hewan
  peliharaan atau plastik PET).

Jawab HANYA dengan JSON: {"nilai": <1|2|3>, "catatan": "<usulan nama topik singkat, atau apa yang tercampur>"}"""


# ─────────────────────────────────────────────
# 0. KUMPULAN API KEY + ROTASI (sama dengan translate.py)
# ─────────────────────────────────────────────
class SemuaKeyHabis(Exception):
    pass


class ServerSibuk(Exception):
    pass


def _nomor_key(nama: str) -> int:
    m = re.search(r"_(\d+)$", nama)
    return int(m.group(1)) if m else 1


class KeyPool:
    """GEMINI_API_KEY, GEMINI_API_KEY_2, ... -> dipakai bergiliran saat kena limit."""

    def __init__(self):
        found = {}
        for nama, nilai in os.environ.items():
            if re.fullmatch(r"GEMINI_API_KEY(_\d+)?", nama, flags=re.I) and nilai.strip():
                v = nilai.strip()
                if v not in found.values():
                    found[nama.upper()] = v
        if not found:
            raise SystemExit(f"Tidak ada GEMINI_API_KEY di terminal maupun {BASE_DIR / '.env'}")
        self.keys = sorted(found.items(), key=lambda kv: _nomor_key(kv[0]))
        self.i = 0
        self.limit_menit, self.limit_hari, self.rusak = set(), set(), set()
        self._clients = {}
        print("API key terbaca: " + ", ".join(f"{n} ({v[:4]}...{v[-2:]})" for n, v in self.keys))

    @property
    def nama(self):
        return self.keys[self.i][0]

    def client(self):
        if self.i not in self._clients:
            self._clients[self.i] = genai.Client(api_key=self.keys[self.i][1])
        return self._clients[self.i]

    def _tersedia(self, j):
        return j not in self.limit_menit and j not in self.limit_hari and j not in self.rusak

    def tandai_dan_ganti(self, jenis: str) -> bool:
        {"menit": self.limit_menit, "hari": self.limit_hari, "rusak": self.rusak}[jenis].add(self.i)
        for step in range(1, len(self.keys) + 1):
            j = (self.i + step) % len(self.keys)
            if self._tersedia(j):
                print(f"  [key] {self.keys[self.i][0]} kena limit/{jenis} -> pindah ke {self.keys[j][0]}")
                self.i = j
                return True
        return False

    def reset_limit_menit(self) -> bool:
        self.limit_menit.clear()
        for j in range(len(self.keys)):
            if self._tersedia(j):
                self.i = j
                return True
        return False


def _is_rate_limit(es: str) -> bool:
    return "429" in es or "RESOURCE_EXHAUSTED" in es or "quota" in es.lower() or "rate limit" in es.lower()


def _is_daily(es: str) -> bool:
    es_l = es.lower()
    return "perday" in es_l or "per day" in es_l or "per_day" in es_l or "daily" in es_l


def _is_server_busy(es: str) -> bool:
    es_l = es.lower()
    return any(k in es for k in ("503", "500", "UNAVAILABLE", "INTERNAL", "DEADLINE")) \
        or "overloaded" in es_l or "high demand" in es_l


def _is_bad_key(es: str) -> bool:
    return "API_KEY_INVALID" in es or "API key not valid" in es or "PERMISSION_DENIED" in es


def panggil_gemini(pool: KeyPool, contents: str):
    """Satu panggilan dengan rotasi key + backoff. Return teks mentah, atau None kalau error lain 2x."""
    global THINKING_LEVEL
    putaran, sibuk, error_lain = 0, 0, 0
    while True:
        cfg = dict(system_instruction=SYSTEM_PROMPT, response_mime_type="application/json")
        if TEMPERATURE is not None:
            cfg["temperature"] = TEMPERATURE
        if THINKING_LEVEL:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=THINKING_LEVEL)
        try:
            resp = pool.client().models.generate_content(
                model=MODEL_NAME, contents=contents, config=types.GenerateContentConfig(**cfg))
            return (resp.text or "").strip() or None
        except Exception as e:  # noqa: BLE001
            es = str(e)
            if _is_rate_limit(es):
                if pool.tandai_dan_ganti("hari" if _is_daily(es) else "menit"):
                    continue
                putaran += 1
                if putaran > MAKS_PUTARAN_LIMIT or not pool.reset_limit_menit():
                    raise SemuaKeyHabis(es[:200])
                print(f"  [key] semua key kena limit -> tunggu {TUNGGU_LIMIT_MENIT} dtk (putaran {putaran})")
                time.sleep(TUNGGU_LIMIT_MENIT)
                continue
            if _is_bad_key(es):
                print(f"  [key] {pool.nama} tidak valid/ditolak -> dilewati")
                if pool.tandai_dan_ganti("rusak"):
                    continue
                raise SemuaKeyHabis("semua key tidak valid")
            if _is_server_busy(es):
                sibuk += 1
                if sibuk > MAKS_SIBUK:
                    raise ServerSibuk(es[:200])
                jeda = min(30 * (2 ** (sibuk - 1)), 240)
                print(f"  [x] server sibuk (503) -> tunggu {jeda} dtk")
                time.sleep(jeda)
                continue
            if "thinking" in es.lower() and THINKING_LEVEL:
                print("  [!] model menolak thinking_config -> dimatikan (dicatat di info.json)")
                THINKING_LEVEL = None
                continue
            error_lain += 1
            print(f"  [x] Error: {es[:150]}")
            if error_lain >= 2:
                return None
            time.sleep(5)


# ─────────────────────────────────────────────
# 1. PROMPT & PARSING
# ─────────────────────────────────────────────
def teks_topik(r) -> str:
    def daftar(s):
        return "\n".join(f"  - {x.strip()}" for x in str(s).split("|") if x.strip()) or "  (tidak ada)"
    return (f"kata_kunci: {r['kata_kunci']}\n"
            f"prodi_teratas: {r['prodi_teratas']}\n"
            f"judul_khas:\n{daftar(r['judul_khas'])}\n"
            f"judul_acak:\n{daftar(r['judul_acak'])}")


def urai(teks):
    """-> (nilai 1/2/3 atau None, catatan)."""
    if not teks:
        return None, ""
    t = re.sub(r"^```(?:json)?|```$", "", teks.strip(), flags=re.M).strip()
    try:
        d = json.loads(t)
        if isinstance(d, list) and d:
            d = d[0]
        v = int(str(d.get("nilai", "")).strip())
        return (v if v in (1, 2, 3) else None), str(d.get("catatan", "")).strip()
    except (ValueError, AttributeError, TypeError):
        m = re.search(r'"?nilai"?\s*[:=]\s*"?([123])\b', t)
        c = re.search(r'"catatan"\s*:\s*"([^"]*)"', t)
        return (int(m.group(1)) if m else None), (c.group(1) if c else "")


# ─────────────────────────────────────────────
# 2. FILE
# ─────────────────────────────────────────────
def baca_input() -> pd.DataFrame:
    for f in (DIR_SESI1 / "nilai_topik.xlsx", DIR_SESI1 / "nilai_topik.csv"):
        if f.exists():
            t = pd.read_excel(f, dtype=str).fillna("") if f.suffix == ".xlsx" else \
                pd.read_csv(f, dtype=str, keep_default_na=False)
            kurang = [c for c in ["id"] + KOLOM_ISI if c not in t.columns]
            if kurang:
                raise SystemExit(f"{f}: kolom {kurang} tidak ada.")
            return t[["id"] + KOLOM_ISI].copy()          # kolom nilai/catatan peneliti (kalau ada) diabaikan
    raise SystemExit(f"File buta belum ada di {DIR_SESI1} -> jalankan  python {SKRIP_ASAL[FOLDER]} "
                     f"{'sendiri' if FOLDER == 'embedding' else 'jalankan'}  dulu.")


def sidik(df: pd.DataFrame) -> str:
    return hashlib.md5(df.to_csv(index=False).encode("utf-8")).hexdigest()


def nama_folder(model: str) -> str:
    return "penilai_" + re.sub(r"[^A-Za-z0-9.\-]+", "_", model)


def tulis_aturan(model):
    f = DIR_SENDIRI / "aturan_tambahan_ai.txt"
    if not f.exists():
        teks = (f"TAMBAHAN aturan keputusan (penilai AI), ditulis {datetime.now():%Y-%m-%d %H:%M} SEBELUM hasil penilai AI\n"
                + ("pertama keluar. Menggantikan butir A dan C di aturan_tambahan_sendiri.txt; butir lain tetap.\n\n"
                   if FOLDER == "embedding" else "pertama keluar. Berlaku bersama aturan_tahapC.txt.\n\n") +
                f"A'. Penilai: model bahasa (AI) lewat API, karena penilai manusia lain tidak tersedia. Penilai 1 = {model}.\n"
                f"    Penilai 2 (kalau ada) = model lain dengan prompt yang sama; dicatat di bawah saat dimulai.\n"
                f"B'. Input = file gabungan buta yang sama dengan penilai manusia (sesi1/nilai_topik). Satu panggilan API per\n"
                f"    topik; model tidak melihat topik lain, kode kandidat, atau jumlah paper.\n"
                f"C'. Prompt sistem tetap (lihat di bawah); thinking_level={THINKING_LEVEL}; temperature="
                f"{'bawaan model' if TEMPERATURE is None else TEMPERATURE}. Setiap topik dinilai {ULANGAN}x; nilai\n"
                f"    yang dipakai = ulangan 1, ulangan lain hanya untuk konsistensi model.\n"
                f"D'. Validasi: peneliti menilai sampel acak topik ({SKRIP_ASAL[FOLDER]} validasi) TANPA melihat nilai AI. Kesepakatan\n"
                f"    peneliti vs AI dan antar-AI (Krippendorff's alpha ordinal, kappa berbobot kuadratik) dilaporkan;\n"
                f"    aturan 7 (alpha < 0,4 -> seri) memakai alpha gabungan semua penilai.\n"
                f"E'. Skor per kandidat/metode = rata-rata skor penilai AI. Hasil yang sudah keluar tidak dihapus/diulang untuk\n"
                f"    mendapat hasil lain; hanya topik yang GAGAL dinilai yang dilanjutkan.\n"
                f"F'. Keterbatasan (dilaporkan): penilai AI bukan pengganti penuh penilaian pakar; kesesuaiannya dengan\n"
                f"    manusia hanya diperiksa pada sampel validasi.\n\n"
                f"PROMPT SISTEM:\n{SYSTEM_PROMPT}\n\nCATATAN PENAMBAHAN PENILAI:\n")
        f.write_text(teks, encoding="utf-8")
    isi = f.read_text(encoding="utf-8")
    baris = f"- {model}: dimulai {datetime.now():%Y-%m-%d %H:%M}\n"
    if f"- {model}: dimulai" not in isi:
        f.write_text(isi + baris, encoding="utf-8")


def muat_hasil(inp: pd.DataFrame, f_out: Path) -> pd.DataFrame:
    hasil = inp.assign(nilai="", catatan="", nilai_ulang="", catatan_ulang="")
    if f_out.exists():
        lama = pd.read_csv(f_out, dtype=str, keep_default_na=False).set_index("id")
        for c in ("nilai", "catatan", "nilai_ulang", "catatan_ulang"):
            if c in lama.columns:
                hasil[c] = hasil["id"].map(lama[c]).fillna("")
    return hasil


def simpan(hasil: pd.DataFrame, f_out: Path):
    hasil.to_csv(f_out, index=False, encoding="utf-8-sig")


# ─────────────────────────────────────────────
# 3. MAIN
# ─────────────────────────────────────────────
def baca_argumen():
    global MODEL_NAME, FOLDER, DIR_SENDIRI, DIR_SESI1
    for x in sys.argv[1:]:
        if x.startswith("model="):
            MODEL_NAME = x[len("model="):].strip()
        elif x.startswith("folder="):
            FOLDER = x[len("folder="):].strip()
            if FOLDER not in FOLDER_PENILAIAN:
                raise SystemExit(f"folder={FOLDER} tidak dikenal (pilihan: {', '.join(FOLDER_PENILAIAN)})")
            DIR_SENDIRI = FOLDER_PENILAIAN[FOLDER]
            DIR_SESI1 = DIR_SENDIRI / "sesi1"
        else:
            raise SystemExit(f"Argumen tidak dikenal: {x} (pakai: [folder=tahapC|tahapE|tahapC_e5] [model=<nama-model>])")


def ringkas(hasil: pd.DataFrame):
    n1 = pd.to_numeric(hasil["nilai"], errors="coerce")
    print("\nSebaran nilai (ulangan 1, semua kandidat tercampur):")
    print(n1.value_counts().sort_index().to_string())
    if ULANGAN >= 2:
        n2 = pd.to_numeric(hasil["nilai_ulang"], errors="coerce")
        ok = n1.notna() & n2.notna()
        if ok.sum() >= 2:
            from sklearn.metrics import cohen_kappa_score
            try:
                kap = cohen_kappa_score(n1[ok].astype(int), n2[ok].astype(int), labels=[1, 2, 3], weights="quadratic")
            except Exception:  # noqa: BLE001
                kap = float("nan")
            print(f"\nKonsistensi model (ulangan 1 vs 2, {int(ok.sum())} topik): sama persis "
                  f"{100 * (n1[ok] == n2[ok]).mean():.1f}% | kappa berbobot {kap:.3f}")
            return {"konsistensi_sama_persis_pct": round(100 * float((n1[ok] == n2[ok]).mean()), 1),
                    "konsistensi_kappa_berbobot": round(float(kap), 3), "n_topik_konsistensi": int(ok.sum())}
    return {}


def main():
    baca_argumen()
    if not (DIR_SENDIRI / "_kunci_sendiri").exists():
        raise SystemExit(f"File gabungan belum dibuat di {DIR_SENDIRI} -> jalankan  python {SKRIP_ASAL[FOLDER]} "
                         f"{'sendiri' if FOLDER == 'embedding' else 'jalankan'}  dulu.")
    inp = baca_input()
    out_dir = DIR_SENDIRI / nama_folder(MODEL_NAME)
    out_dir.mkdir(parents=True, exist_ok=True)
    f_out, f_log, f_info = out_dir / "nilai_topik.csv", out_dir / "log_respons.jsonl", out_dir / "info.json"

    s = sidik(inp)
    info = json.loads(f_info.read_text(encoding="utf-8")) if f_info.exists() else {}
    if info and info.get("sidik_input") != s:
        raise SystemExit(f"File buta sesi1 BERUBAH sejak penilai {MODEL_NAME} dimulai (sidik beda). Jangan "
                         f"mencampur hasil dari file berbeda: pindahkan folder {out_dir.name} ke luar, lalu ulangi.")
    lama = {k: info.get(k) for k in ("system_prompt", "thinking_level", "temperature", "ulangan") if k in info}
    baru = {"system_prompt": SYSTEM_PROMPT, "thinking_level": THINKING_LEVEL,
            "temperature": "bawaan model" if TEMPERATURE is None else TEMPERATURE, "ulangan": ULANGAN}
    beda = [k for k in lama if lama[k] != baru[k] and not (k == "thinking_level" and lama[k] is None)]
    if beda:
        raise SystemExit(f"Pengaturan penilai {MODEL_NAME} BERUBAH sejak dimulai ({', '.join(beda)}). Hasil lama dan "
                         f"baru tidak boleh dicampur: pindahkan folder {out_dir} (dan aturan_tambahan_ai.txt) ke arsip, "
                         f"lalu jalankan ulang.")
    f_aturan = DIR_SENDIRI / "aturan_tambahan_ai.txt"
    if f_aturan.exists() and SYSTEM_PROMPT not in f_aturan.read_text(encoding="utf-8"):
        raise SystemExit(f"{f_aturan} memuat prompt yang berbeda dari prompt sekarang. Pindahkan ke arsip dulu "
                         f"(akan ditulis ulang otomatis).")
    tulis_aturan(MODEL_NAME)
    info.setdefault("dimulai", datetime.now().isoformat(timespec="seconds"))
    info.update(model=MODEL_NAME, thinking_level=THINKING_LEVEL, temperature="bawaan model" if TEMPERATURE is None else TEMPERATURE,
                ulangan=ULANGAN, sidik_input=s, n_topik=len(inp), system_prompt=SYSTEM_PROMPT,
                google_genai=getattr(genai, "__version__", "?"))
    f_info.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    hasil = muat_hasil(inp, f_out)
    kol = [("nilai", "catatan")] + ([("nilai_ulang", "catatan_ulang")] if ULANGAN >= 2 else [])
    todo = [(i, u) for u, (kn, _) in enumerate(kol, start=1) for i in hasil.index
            if hasil.at[i, kn] not in ("1", "2", "3")]
    print(f"Folder : {FOLDER} ({DIR_SENDIRI})")
    print(f"Penilai: {MODEL_NAME} | {len(inp)} topik x {ULANGAN} ulangan | belum dinilai: {len(todo)}")
    print(f"Output : {f_out}")
    if not todo:
        print("Semua topik sudah dinilai.")
        info.update(ringkas(hasil))
        f_info.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    pool = KeyPool()
    berhenti, gagal = None, 0
    try:
        with open(f_log, "a", encoding="utf-8") as log:
            for n, (i, u) in enumerate(todo, start=1):
                kn, kc = kol[u - 1]
                mentah = panggil_gemini(pool, teks_topik(hasil.loc[i]))
                v, cat = urai(mentah)
                if v is None:
                    gagal += 1
                else:
                    hasil.at[i, kn], hasil.at[i, kc] = str(v), cat
                log.write(json.dumps({"waktu": datetime.now().isoformat(timespec="seconds"), "id": hasil.at[i, "id"],
                                      "ulangan": u, "model": MODEL_NAME, "thinking_level": THINKING_LEVEL,
                                      "key": pool.nama, "respons": mentah, "nilai": v}, ensure_ascii=False) + "\n")
                if n % 10 == 0 or v is None:
                    print(f"[{n}/{len(todo)}] {hasil.at[i, 'id']} ulangan {u} -> "
                          f"{v if v is not None else 'GAGAL (dilanjutkan saat dijalankan ulang)'}")
                if n % SAVE_EVERY_N == 0:
                    simpan(hasil, f_out)
                    log.flush()
                time.sleep(SLEEP_BETWEEN_CALLS)
    except SemuaKeyHabis as e:
        berhenti = f"Semua API key kena limit ({e}). Jalankan ulang setelah kuota pulih."
    except ServerSibuk as e:
        berhenti = f"Server Gemini sibuk terus ({e}). Jalankan ulang beberapa saat lagi."
    except KeyboardInterrupt:
        berhenti = "Dihentikan manual (Ctrl+C)."
    finally:
        simpan(hasil, f_out)

    sisa = sum(1 for kn, _ in kol for x in hasil[kn] if x not in ("1", "2", "3"))
    info.update(thinking_level=THINKING_LEVEL, selesai=datetime.now().isoformat(timespec="seconds") if not sisa else "",
                sisa_belum_dinilai=sisa)
    info.update(ringkas(hasil))
    f_info.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {f_out}  | sisa belum dinilai: {sisa}" + (f" | gagal kali ini: {gagal}" if gagal else ""))
    if berhenti:
        print(f"[STOP] {berhenti}\nProgres aman; jalankan ulang untuk melanjutkan.")
    elif sisa:
        print("Ada topik yang gagal dinilai -> jalankan ulang skrip ini untuk melanjutkan.")
    else:
        print(f"Selesai. Berikutnya: python {SKRIP_ASAL[FOLDER]} validasi  (kalau belum), isi, lalu cek & rekap.\n"
              "JANGAN membuka nilai_topik.csv penilai AI sebelum sampel validasi selesai kamu isi.")


if __name__ == "__main__":
    main()