"""
app/preprocessing/translation/translate.py

Translasi + ekstraksi bagian Inggris dari abstrak bilingual, berdasar hasil lang_detection.py
(+ cek_bilingual.py). Baris layak_topik=True diproses penuh (judul + abstrak).
Baris layak_topik=False (tanpa abstrak) yang punya judul: HANYA judulnya diterjemahkan (status
'success_judul'), supaya nanti bisa ditempel ke topik terdekat lewat embedding judul berbahasa Inggris.
Label bahasa judulnya tidak ada (lang_detection melewati baris ini) -> Gemini diminta menerjemahkan,
atau mengembalikan apa adanya kalau judul sudah berbahasa Inggris. Baris tanpa judul: 'tidak_diproses'.

Input : data/publikasi/final/corpus_bahasa.csv
Output: data/publikasi/final/corpus_translated.csv

ROUTING
  JUDUL : bahasa_judul_asli != "en" -> translate ; "en" -> apa adanya
  ABSTRAK (urutan prioritas):
    0. ada sisa format Word/HTML          -> dibersihkan dulu (lokal), lalu lanjut routing
    1. category_bahasa == "Bilingual" & split_bilingual berhasil  -> bagian EN via split (tanpa API)
    2. abstrak_bagian_en (dari cek_bilingual.py) >= 100 huruf    -> pakai itu (tanpa API)
    3. bilingual_duplicate_abstrak == True
         - salah satu bahasanya 'en'     -> ekstrak versi Inggris via Gemini (verbatim)
         - tak ada 'en' (mis. id+zh)     -> terjemahkan SATU versi saja ke Inggris
    4. bahasa_abstrak_asli != "en"        -> translate penuh
    5. "en"                               -> apa adanya

API KEY: dibaca dari .env / terminal: GEMINI_API_KEY, GEMINI_API_KEY_2, GEMINI_API_KEY_3, ...
  (huruf besar/kecil bebas, nomor berapa pun). Kena limit (429) -> pindah ke key berikutnya.
  Semua key kena limit per-menit -> tunggu 65 dtk lalu ulang. Limit harian semua key habis,
  atau server Gemini sibuk (503) terus-menerus -> berhenti rapi; progres tersimpan, jalankan ulang nanti.

RESUME: baris berstatus 'success' dengan teks sumber DAN label bahasa yang SAMA (dicek via hash) tidak
diproses ulang. Label bahasa dikoreksi (cek_label_bahasa.py / cek_bilingual.py) -> baris itu diulang.
"""

import hashlib
import os
import re
import sys
import time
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

sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from language_utils import split_bilingual  # noqa: E402

FINAL_DIR = BASE_DIR / "data" / "publikasi" / "final"
INPUT_CSV = FINAL_DIR / "corpus_bahasa.csv"
OUTPUT_CSV = FINAL_DIR / "corpus_translated.csv"

MODEL_NAME = "gemini-3.5-flash-lite"
THINKING_LEVEL = "medium"     # None = tanpa thinking_config (kalau model menolak, otomatis dimatikan)
SLEEP_BETWEEN_CALLS = 4.5
SAVE_EVERY_N_ROWS = 20
MIN_EN_CHARS = 100            # bagian Inggris hasil split/ekstraksi minimal sepanjang ini
TUNGGU_LIMIT_MENIT = 65       # semua key kena limit per-menit -> tunggu segini
MAKS_PUTARAN_LIMIT = 5        # sudah muter semua key sebanyak ini & masih 429 -> berhenti
MAKS_SIBUK = 4                # 503 berturut-turut sebanyak ini -> berhenti

OUT_COLS = ["title_en", "abstract_en", "translate_status", "translate_notes", "translate_model", "_hash_sumber"]

TRANSLATE_SYSTEM_PROMPT = """You are a professional academic translator specializing in scientific publications across all disciplines. Translate academic text (titles and abstracts) from its original language into English.

RULES:
1. Preserve technical/domain-specific terminology accurately per field of study.
2. Maintain formal academic style and sentence structure.
3. Do NOT add, remove, or interpret content -- translate meaning faithfully.
4. Keep proper nouns, abbreviations, acronyms, brand/method names as-is unless a standard English equivalent exists.
5. Preserve numerical values, units, formulas, citations exactly.
6. Output ONLY the translated text -- no explanations, notes, or comments.
"""
EXTRACT_SYSTEM_PROMPT = "You are a precise text extraction assistant. Follow instructions exactly."

# Sisa format Word/HTML yang ikut ter-scrape (sama dengan cek_bilingual.py)
SAMPAH_RE = re.compile(r"mso-[a-z-]+\s*:|WordSection\d|font-family\s*:|<[a-z/][^>]{0,80}>|&nbsp;"
                       r"|\{[^{}]{0,200}:[^{}]{0,200}\}", re.I)


# ─────────────────────────────────────────────
# 0. KUMPULAN API KEY + ROTASI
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
                if v not in found.values():            # key yang sama persis tidak dihitung dua kali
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
        """jenis: 'menit' | 'hari' | 'rusak'. Return True kalau ada key lain yang masih bisa dipakai."""
        {"menit": self.limit_menit, "hari": self.limit_hari, "rusak": self.rusak}[jenis].add(self.i)
        for step in range(1, len(self.keys) + 1):
            j = (self.i + step) % len(self.keys)
            if self._tersedia(j):
                print(f"  [key] {self.keys[self.i][0]} kena limit/{jenis} -> pindah ke {self.keys[j][0]}")
                self.i = j
                return True
        return False

    def reset_limit_menit(self) -> bool:
        """Setelah menunggu: key yang cuma kena limit per-menit boleh dipakai lagi."""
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


def panggil_gemini(pool: KeyPool, contents: str, system_prompt: str, temperature: float,
                   pakai_thinking: bool = True):
    """Satu panggilan Gemini dengan rotasi key + backoff. Return teks, atau None kalau error lain."""
    global THINKING_LEVEL
    putaran, sibuk, error_lain = 0, 0, 0
    while True:
        cfg = dict(system_instruction=system_prompt, temperature=temperature)
        if pakai_thinking and THINKING_LEVEL:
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
                print("  [!] model menolak thinking_config -> dimatikan")
                THINKING_LEVEL = None
                continue
            error_lain += 1
            print(f"  [x] Error: {es[:150]}")
            if error_lain >= 2:
                return None
            time.sleep(5)


# ─────────────────────────────────────────────
# 1. FUNGSI GEMINI
# ─────────────────────────────────────────────
def translate_single_field(pool, text, field_type):
    prompt = (f"Translate the following academic {field_type} from its original language into English.\n\n"
              f"{field_type.upper()}:\n{text}\n\nTRANSLATION:")
    return panggil_gemini(pool, prompt, TRANSLATE_SYSTEM_PROMPT, 0.1)


def translate_title_auto(pool, judul):
    """Judul tanpa label bahasa (paper tanpa abstrak): terjemahkan, atau kembalikan apa adanya kalau sudah EN."""
    prompt = ("Translate the following academic title into English. If the title is ALREADY entirely in "
              "English, return it exactly unchanged.\n\n"
              f"TITLE:\n{judul}\n\nENGLISH TITLE:")
    return panggil_gemini(pool, prompt, TRANSLATE_SYSTEM_PROMPT, 0.1)


def sama_teks(a, b) -> bool:
    n = lambda t: re.sub(r"[^a-z0-9]", "", str(t).lower())  # noqa: E731
    return n(a) == n(b)


def translate_one_version(pool, text):
    """Abstrak berisi konten sama dalam 2 bahasa NON-Inggris (mis. id+zh): terjemahkan SATU versi saja."""
    prompt = ("The following academic abstract contains the SAME content written twice in two different "
              "languages, neither of which is English. Translate ONLY ONE version (the more complete one) "
              "into English. Do not translate both.\n\n"
              f"ABSTRACT:\n{text}\n\nTRANSLATION:")
    return panggil_gemini(pool, prompt, TRANSLATE_SYSTEM_PROMPT, 0.1)


def extract_english_duplicate(pool, text):
    """Abstrak berisi konten sama dalam 2 bahasa (salah satunya Inggris) tanpa marker -> ambil versi Inggris."""
    prompt = ("The following academic abstract contains the SAME content written twice in two different "
              'languages (no explicit "Abstract"/"Abstrak" labels separate them). Extract and return ONLY the '
              "English version, verbatim with no modifications, no explanations.\n\n"
              f"ABSTRACT:\n{text}\n\nENGLISH VERSION ONLY:")
    return panggil_gemini(pool, prompt, EXTRACT_SYSTEM_PROMPT, 0.0, pakai_thinking=False)


# ─────────────────────────────────────────────
# 2. UTILITAS & ROUTING
# ─────────────────────────────────────────────
def is_true(v) -> bool:
    return v is True or str(v).strip().lower() == "true"


KOLOM_HASH = ["judul", "abstract", "bahasa_judul_asli", "bahasa_abstrak_asli", "bilingual_duplicate_abstrak",
              "duplicate_langs_abstrak", "abstrak_bagian_en", "category_bahasa"]


def hash_sumber(row) -> str:
    """Hash teks + label bahasa. Kalau teks ATAU label berubah (mis. dikoreksi cek_label_bahasa.py /
    cek_bilingual.py), baris itu otomatis diproses ulang."""
    isi = "\n".join(str(row.get(c, "")) for c in KOLOM_HASH)
    return hashlib.md5(isi.encode("utf-8")).hexdigest()


def bersihkan_abstrak(teks: str) -> str:
    """Buang sisa format Word/HTML: komentar CSS, blok {...}, properti mso-/font-, selector, tag HTML."""
    t = teks
    # Blok style Word biasanya satu rentang: dari token CSS pertama sampai '}' terakhir -> buang utuh
    m = re.search(r"/\*\s*Style Definitions|table\.Mso|mso-[\w-]+\s*:|font-family\s*:|\b\d+(?:\.\d+)?pt\s*;", t)
    if m and t.rfind("}") > m.start():
        t = t[:m.start()] + " " + t[t.rfind("}") + 1:]
    t = re.sub(r"/\*.*?\*/", " ", t, flags=re.S)
    t = re.sub(r"\{[^{}]*\}", " ", t)
    t = re.sub(r"\b(?:mso-[\w-]+|font-[\w-]+|margin[\w-]*|line-height|page)\s*:\s*[^;]*;?", " ", t, flags=re.I)
    t = re.sub(r"\b(?:div|p|span|table|li)\.[\w-]+\b|\b(?:Mso\w+|WordSection\d)\b", " ", t)
    t = re.sub(r"<[^>]{0,200}>", " ", t)
    t = t.replace("&nbsp;", " ").replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", t).strip()


def huruf(teks) -> int:
    return len(re.findall(r"[A-Za-z]", str(teks)))


def decide_title_action(row):
    return "translate" if str(row.get("bahasa_judul_asli", "")) != "en" and str(row["judul"]).strip() else "skip"


def decide_abstract_action(row, abstrak: str):
    """Return (aksi, teks_EN_lokal_atau_None)."""
    if str(row.get("category_bahasa", "")) == "Bilingual":
        en = split_bilingual(abstrak).get("english", "")
        if huruf(en) >= MIN_EN_CHARS:
            return "use_split", en
    bagian_en = str(row.get("abstrak_bagian_en", "") or "")
    if huruf(bagian_en) >= MIN_EN_CHARS:
        return "use_bagian_en", bagian_en
    if is_true(row.get("bilingual_duplicate_abstrak")):
        langs = [x.strip() for x in str(row.get("duplicate_langs_abstrak", "")).split(";") if x.strip()]
        return ("extract_bilingual" if "en" in langs else "translate_one_version"), None
    return ("translate" if str(row.get("bahasa_abstrak_asli", "")) != "en" else "skip"), None


# ─────────────────────────────────────────────
# 3. MAIN
# ─────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    if not INPUT_CSV.exists():
        raise SystemExit(f"{INPUT_CSV} belum ada -> jalankan lang_detection.py dulu.")
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False).astype(object)
    if df["paper_id"].duplicated().any():
        raise SystemExit("paper_id duplikat di input -> perbaiki dulu.")
    df["_hash_now"] = [hash_sumber(r) for _, r in df.iterrows()]
    for c in OUT_COLS:
        df[c] = ""
    if OUTPUT_CSV.exists():
        prev = pd.read_csv(OUTPUT_CSV, dtype=str, keep_default_na=False).set_index("paper_id")
        ok = [pid for pid in df["paper_id"] if pid in prev.index]
        n = 0
        for i, pid in zip(df.index, df["paper_id"]):
            if pid in prev.index and prev.at[pid, "_hash_sumber"] == df.at[i, "_hash_now"]:
                for c in OUT_COLS:
                    if c in prev.columns:
                        df.at[i, c] = prev.at[pid, c]
                n += 1
        print(f"Checkpoint: {n}/{len(ok)} baris lama dipakai (teks & label bahasa tidak berubah)")
    return df


def simpan(df):
    df.drop(columns=["_hash_now"]).to_csv(OUTPUT_CSV, index=False, encoding="utf-8")


def main():
    print(f"INPUT : {INPUT_CSV}\nOUTPUT: {OUTPUT_CSV}")
    df = load_data()
    target = df["layak_topik"].apply(is_true)
    ada_judul = df["judul"].astype(str).str.strip() != ""
    target_judul = ~target & ada_judul                      # tanpa abstrak -> judul saja
    df.loc[~target & ~ada_judul, "translate_status"] = "tidak_diproses"
    todo_penuh = df.index[target & (df["translate_status"] != "success")]
    todo_judul = df.index[target_judul & (df["translate_status"] != "success_judul")]
    todo = list(todo_penuh) + list(todo_judul)
    print(f"Total {len(df)} | layak_topik {int(target.sum())} (sukses {int((df['translate_status'] == 'success').sum())})"
          f" | judul saja {int(target_judul.sum())} (sukses {int((df['translate_status'] == 'success_judul').sum())})"
          f" | akan diproses: penuh {len(todo_penuh)}, judul saja {len(todo_judul)}")
    if not len(todo):
        simpan(df)
        print("Semua sudah selesai.")
        return

    pool = KeyPool()
    berhenti = None
    try:
        for n, idx in enumerate(todo, start=1):
            row = df.loc[idx]
            if not target[idx]:
                # ── paper tanpa abstrak: judul saja ──
                res = translate_title_auto(pool, row["judul"])
                df.at[idx, "abstract_en"] = ""
                df.at[idx, "translate_model"] = MODEL_NAME
                df.at[idx, "_hash_sumber"] = row["_hash_now"]
                if res is None:
                    df.at[idx, "title_en"] = ""
                    df.at[idx, "translate_status"] = "failed_judul"
                    df.at[idx, "translate_notes"] = "gagal translate judul (tanpa abstrak)"
                else:
                    df.at[idx, "title_en"] = res
                    df.at[idx, "translate_status"] = "success_judul"
                    df.at[idx, "translate_notes"] = ("judul sudah EN (tanpa abstrak)" if sama_teks(res, row["judul"])
                                                     else "judul diterjemahkan (tanpa abstrak)")
                if n % 10 == 0 or res is None:
                    print(f"[{n}/{len(todo)}] judul saja | key {pool.nama} | {str(row['judul'])[:45]}...")
                time.sleep(SLEEP_BETWEEN_CALLS)
                if n % SAVE_EVERY_N_ROWS == 0:
                    simpan(df)
                continue

            notes, status, api = [], "success", False
            abstrak = str(row["abstract"])
            if SAMPAH_RE.search(abstrak):
                abstrak = bersihkan_abstrak(abstrak)
                notes.append("abstrak dibersihkan dari format Word/HTML")

            aksi_a, en_lokal = decide_abstract_action(row, abstrak)
            final_abstract = abstrak
            if aksi_a in ("use_split", "use_bagian_en"):
                final_abstract = en_lokal
                notes.append("abstrak EN dari " + ("split marker" if aksi_a == "use_split" else "cek_bilingual"))
            elif aksi_a == "extract_bilingual":
                api = True
                res = extract_english_duplicate(pool, abstrak)
                if res is None or huruf(res) < MIN_EN_CHARS:
                    status = "failed"
                    notes.append("gagal ekstraksi bilingual")
                else:
                    final_abstract = res
                    notes.append("abstrak EN diekstrak dari duplikat 2-bahasa")
            elif aksi_a in ("translate", "translate_one_version"):
                api = True
                fn = translate_single_field if aksi_a == "translate" else None
                res = fn(pool, abstrak, "abstract") if fn else translate_one_version(pool, abstrak)
                if res is None:
                    status = "failed"
                    notes.append("gagal translate abstrak")
                else:
                    final_abstract = res
                    notes.append("abstrak diterjemahkan" + (" (1 versi dari 2 bahasa non-EN)"
                                                             if aksi_a == "translate_one_version" else ""))

            final_title = row["judul"]
            if decide_title_action(row) == "translate":
                api = True
                res = translate_single_field(pool, row["judul"], "title")
                if res is None:
                    status = "failed"
                    notes.append("gagal translate judul")
                else:
                    final_title = res
                    notes.append("judul diterjemahkan")

            df.at[idx, "title_en"] = final_title
            df.at[idx, "abstract_en"] = final_abstract
            df.at[idx, "translate_status"] = status
            df.at[idx, "translate_notes"] = "; ".join(notes) or "tidak perlu translate"
            df.at[idx, "translate_model"] = MODEL_NAME if api else ""
            df.at[idx, "_hash_sumber"] = row["_hash_now"]

            if n % 10 == 0 or status != "success":
                print(f"[{n}/{len(todo)}] {status} | key {pool.nama} | {str(row['judul'])[:45]}...")
            if api:
                time.sleep(SLEEP_BETWEEN_CALLS)
            if n % SAVE_EVERY_N_ROWS == 0:
                simpan(df)
    except SemuaKeyHabis as e:
        berhenti = f"Semua API key kena limit ({e}). Jalankan ulang setelah kuota pulih."
    except ServerSibuk as e:
        berhenti = f"Server Gemini sibuk terus ({e}). Jalankan ulang beberapa saat lagi."
    except KeyboardInterrupt:
        berhenti = "Dihentikan manual (Ctrl+C)."
    finally:
        simpan(df)

    t = df[target]
    print(f"\nSaved: {OUTPUT_CSV}")
    print("\n--- Status (layak_topik) ---")
    print(t["translate_status"].replace("", "(belum)").value_counts().to_string())
    print("\n--- Jalur abstrak/judul ---")
    print(t["translate_notes"].str.split("; ").explode().replace("", "(belum)").value_counts().to_string())
    tj = df[target_judul]
    if len(tj):
        print("\n--- Judul saja (paper tanpa abstrak) ---")
        print(tj["translate_notes"].replace("", "(belum)").value_counts().to_string())
    if berhenti:
        print(f"\n[STOP] {berhenti}\nProgres aman; baris yang belum/failed akan diproses saat dijalankan ulang.")


if __name__ == "__main__":
    main()