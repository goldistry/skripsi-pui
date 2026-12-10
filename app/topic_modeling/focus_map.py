"""
app/topic_modeling/peta_fokus.py   v1.0 (18 Nov 2026)
(sefolder dengan topic_name.py, nilai_ai.py/llm_eval.py, topic_modeling.py; jalankan SETELAH topic_name.py dan
 setelah nama_final di nama_topik.xlsx selesai diisi)

Memetakan setiap topik ke LIMA FOKUS RISET PCU 2024-2028 (multi-label: satu topik boleh terkait beberapa fokus, atau
tidak satu pun). Penilaian oleh Gemini dari DESKRIPSI topik (nama, deskripsi_usulan, deskripsi_en, kata_kunci),
bukan dari judul paper dan bukan dari prodi. Definisi fokus (teks asli berbahasa Indonesia) dibaca dari
data/referensi/fokus_riset_pcu.csv, kolom deskripsi_id.
Hasil hanya untuk PENYAJIAN (pengelompokan rekomendasi); tidak masuk skor.

DESAIN (ditetapkan sebelum hasil pertama keluar; mengikuti pola nilai_ai.py)
  - Satu panggilan per topik; model hanya melihat satu topik.
  - Skor 0-3 per fokus. Fokus "terkait" bila skor >= BATAS_TERKAIT (=2). Batas ini tidak diubah setelah melihat hasil.
  - Setiap topik dinilai ULANGAN kali. Nilai yang dipakai = ulangan 1; ulangan 2 hanya untuk mengukur konsistensi.
  - Temperature & thinking: bawaan nilai_ai.py (Gemini 3 disarankan temperature 1.0) -> hasil tidak identik bila
    diulang; konsistensi diukur, bukan diasumsikan. Jawaban mentah semua panggilan disimpan di log_respons.jsonl.
  - Satu penilai (Gemini); hasilnya DICEK MANUAL oleh peneliti, terutama topik perlu_dicek = ya. Tulis di buku bahwa
    pemetaan fokus adalah usulan Gemini yang diverifikasi peneliti, bukan hasil independen.
  - Lanjut (resume): topik yang sudah lengkap tidak dinilai ulang. Jangan menghapus hasil untuk "mencoba lagi".
  - Kolom fokus_final dan catatan_peneliti diisi PENELITI dan tidak pernah ditimpa.

Jalankan:  python peta_fokus.py
           python peta_fokus.py model=<nama-gemini-lain>
           python peta_fokus.py embedding=specter2
Output: <folder topik>/peta_fokus/penilai_<model>/
          peta_fokus.csv       skor + alasan per fokus, fokus_terkait, fokus_utama, konsistensi ulangan
          log_respons.jsonl    jawaban mentah setiap panggilan (untuk lampiran)
          info.json            model, thinking, temperature, prompt, batas, waktu, sidik file input
"""

import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

try:
    import nilai_ai as ai
except ImportError:                     # nama lokal file penilai AI
    import llm_eval as ai
import topic_modeling as tm_mod         # dir_hasil(), MODEL_UTAMA, KONFIG_MODEL

MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING = tm_mod.MODEL_UTAMA          # diganti lewat argumen embedding=...
ULANGAN = 2                             # ulangan 1 dipakai; ulangan 2 hanya untuk konsistensi
BATAS_TERKAIT = 2                       # skor >= ini = fokus terkait (ditetapkan di depan)
VERSI_PROMPT = "fokus-v1.0-2026-11-18"
F_FOKUS = ai.BASE_DIR / "data" / "referensi" / "fokus_riset_pcu.csv"
KODE = ["F1", "F2", "F3", "F4", "F5"]
KOLOM_PENELITI = ["fokus_final", "catatan_peneliti"]

DIR_TOPIK = F_NAMA = None               # diisi atur_folder()


def atur_folder(emb: str):
    global DIR_TOPIK, F_NAMA
    if emb not in tm_mod.KONFIG_MODEL:
        raise SystemExit(f"embedding={emb} tidak dikenal (pilihan: {', '.join(tm_mod.KONFIG_MODEL)})")
    DIR_TOPIK = tm_mod.dir_hasil(emb)
    F_NAMA = DIR_TOPIK / "nama_topik"


def dir_model(model: str) -> Path:
    return DIR_TOPIK / "peta_fokus" / ai.nama_folder(model)


# ─────────────────────────────────────────────
# 1. INPUT
# ─────────────────────────────────────────────
def baca_fokus() -> pd.DataFrame:
    if not F_FOKUS.exists():
        raise SystemExit(f"{F_FOKUS} belum ada. Salin fokus_riset_pcu.csv ke folder itu.")
    f = pd.read_csv(F_FOKUS, dtype=str, keep_default_na=False)
    ada = set(f["kode"])
    if ada != set(KODE):
        raise SystemExit(f"fokus_riset_pcu.csv harus berisi tepat kode {KODE}; ditemukan {sorted(ada)}")
    for k in ("nama_id", "deskripsi_id"):
        kosong = f.loc[f[k].str.strip() == "", "kode"].tolist()
        if kosong:
            raise SystemExit(f"Kolom {k} di fokus_riset_pcu.csv masih kosong untuk {kosong}. "
                             f"Isi dengan teks asli dari halaman Research Focus, lalu jalankan lagi.")
    return f.set_index("kode").loc[KODE].reset_index()


def _muat(f):
    return pd.read_excel(f, dtype=str).fillna("") if f.suffix == ".xlsx" \
        else pd.read_csv(f, dtype=str, keep_default_na=False)


def baca_topik() -> pd.DataFrame:
    # Baca file yang PALING BARU diubah (xlsx atau csv); sebelumnya xlsx selalu didahulukan
    # sehingga csv yang lebih baru bisa terlewat (nama_final kosong -> pakai nama usulan AI).
    ada = [f for f in (F_NAMA.with_suffix(".xlsx"), F_NAMA.with_suffix(".csv")) if f.exists()]
    if not ada:
        raise SystemExit(f"{F_NAMA}.xlsx/.csv belum ada -> jalankan python topic_name.py dulu.")
    ada.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    f = ada[0]
    df = _muat(f)
    print(f"Membaca topik dari: {f.name} (diubah {datetime.fromtimestamp(f.stat().st_mtime):%d-%m-%Y %H:%M})")
    if len(ada) > 1:
        lain = _muat(ada[1])
        if "nama_final" in df.columns and "nama_final" in lain.columns:
            a = df.set_index("topik")["nama_final"].str.strip()
            b = lain.set_index("topik")["nama_final"].str.strip()
            beda = [t for t in a.index.intersection(b.index) if a[t] != b[t]]
            if beda:
                print(f"PERINGATAN: nama_final di {ada[1].name} berbeda untuk topik {beda}; "
                      f"yang dipakai {f.name}. Samakan kedua file bila perlu.")
    perlu = ["topik", "nama_usulan_id", "deskripsi_usulan", "deskripsi_en", "kata_kunci"]
    hilang = [c for c in perlu if c not in df.columns]
    if hilang:
        raise SystemExit(f"Kolom {hilang} tidak ada di {f.name}")
    if "nama_final" not in df.columns:
        df["nama_final"] = ""
    df["nama"] = df["nama_final"].where(df["nama_final"].str.strip() != "", df["nama_usulan_id"])
    kosong = df[df["nama"].str.strip() == ""]["topik"].tolist()
    if kosong:
        raise SystemExit(f"Topik {kosong} belum punya nama; jalankan topic_name.py sampai selesai.")
    return df[["topik", "nama", "deskripsi_usulan", "deskripsi_en", "kata_kunci"]].reset_index(drop=True)


def sidik(*bagian) -> str:
    h = hashlib.md5()
    for b in bagian:
        h.update(b.to_csv(index=False).encode("utf-8") if isinstance(b, pd.DataFrame) else str(b).encode("utf-8"))
    return h.hexdigest()[:12]


# ─────────────────────────────────────────────
# 2. PROMPT & PARSING
# ─────────────────────────────────────────────
def buat_prompt(fokus: pd.DataFrame) -> str:
    daftar = "\n".join(f"{r.kode}. {r.nama_id}\n   Ruang lingkup: {r.deskripsi_id}" for r in fokus.itertuples())
    return f"""Kamu menilai keterkaitan SATU topik riset (hasil pengelompokan otomatis publikasi dosen sebuah universitas)
dengan lima FOKUS RISET universitas untuk periode 2024-2028. Satu topik boleh terkait dengan beberapa fokus, atau
dengan tidak satu pun.

LIMA FOKUS RISET
{daftar}

DATA TOPIK yang kamu terima: nama, deskripsi (Indonesia dan Inggris), dan kata kunci. Nilailah dari ISI bidang kajian
topik yang tertulis di deskripsi, dibandingkan dengan RUANG LINGKUP tiap fokus di atas.

RUBRIK per fokus (skor bulat 0-3)
  3 = inti: bidang kajian topik secara langsung adalah hal yang disebut dalam ruang lingkup fokus.
  2 = terkait jelas: sebagian besar isi topik, atau satu aspek utamanya, termasuk dalam ruang lingkup fokus,
      walaupun bukan inti.
  1 = lemah: hubungan tidak langsung, atau hanya lewat tema yang sangat umum.
  0 = tidak terkait.

ATURAN
- Jangan menaikkan skor hanya karena kata umum seperti "berkelanjutan", "inovasi", "teknologi", atau "masyarakat".
  Kata itu harus benar-benar sesuai dengan ruang lingkup fokus.
- Jangan mencari-cari keterkaitan. Boleh saja semua fokus bernilai 0 atau 1 bila topik memang tidak cocok.
- Nilai setiap fokus secara terpisah; jumlah skor tidak harus tertentu.
- alasan: satu kalimat pendek (maksimal 25 kata) yang menyebut bagian deskripsi topik yang menjadi dasar skor.

Balas HANYA JSON, tepat lima kunci F1 sampai F5:
{{"F1": {{"skor": 0, "alasan": "..."}}, "F2": {{"skor": 0, "alasan": "..."}}, "F3": {{"skor": 0, "alasan": "..."}},
 "F4": {{"skor": 0, "alasan": "..."}}, "F5": {{"skor": 0, "alasan": "..."}}}}"""


def teks_topik(r) -> str:
    return (f"nama_topik: {r['nama']}\n"
            f"deskripsi_id: {r['deskripsi_usulan']}\n"
            f"deskripsi_en: {r['deskripsi_en']}\n"
            f"kata_kunci: {r['kata_kunci']}")


def urai(teks):
    """-> {kode: (skor int 0-3, alasan)} atau None bila format salah."""
    if not teks:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", teks.strip(), flags=re.M).strip()
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    out = {}
    for k in KODE:
        v = d.get(k) if isinstance(d, dict) else None
        if not isinstance(v, dict):
            return None
        try:
            s = int(v.get("skor"))
        except (TypeError, ValueError):
            return None
        if s not in (0, 1, 2, 3):
            return None
        out[k] = (s, str(v.get("alasan", "")).strip())
    return out


# ─────────────────────────────────────────────
# 3. TABEL HASIL
# ─────────────────────────────────────────────
def kolom_dasar():
    return (["topik", "nama"] + [f"skor_{k}" for k in KODE] + [f"alasan_{k}" for k in KODE]
            + [f"ulang_{k}" for k in KODE]
            + ["fokus_terkait", "fokus_utama", "konsisten_ulang", "perlu_dicek"] + KOLOM_PENELITI
            + ["model", "versi_prompt"])


def muat_hasil(topik: pd.DataFrame, f_out: Path) -> pd.DataFrame:
    df = pd.DataFrame({"topik": topik["topik"], "nama": topik["nama"]})
    for c in kolom_dasar():
        if c not in df.columns:
            df[c] = ""
    if f_out.exists():
        lama = pd.read_csv(f_out, dtype=str, keep_default_na=False).set_index("topik")
        for i in df.index:
            t = df.at[i, "topik"]
            if t in lama.index:
                for c in kolom_dasar():
                    if c in lama.columns and c not in ("topik", "nama"):
                        df.at[i, c] = lama.at[t, c]
    return df[kolom_dasar()]


def lengkap(r, ulangan: int) -> bool:
    if any(str(r[f"skor_{k}"]).strip() == "" for k in KODE):
        return False
    return ulangan < 2 or all(str(r[f"ulang_{k}"]).strip() != "" for k in KODE)


def terkait(r, pref="skor_"):
    return [k for k in KODE if str(r[pref + k]).strip() != "" and int(r[pref + k]) >= BATAS_TERKAIT]


def turunkan(df: pd.DataFrame):
    for i, r in df.iterrows():
        if not lengkap(r, 1):
            continue
        t1 = terkait(r)
        skor = {k: int(r[f"skor_{k}"]) for k in KODE}
        mx = max(skor.values())
        puncak = [k for k in KODE if skor[k] == mx]
        df.at[i, "fokus_terkait"] = ";".join(t1)
        df.at[i, "fokus_utama"] = puncak[0] if (mx >= BATAS_TERKAIT and len(puncak) == 1) else ""
        if all(str(r[f"ulang_{k}"]).strip() != "" for k in KODE):
            df.at[i, "konsisten_ulang"] = "ya" if set(t1) == set(terkait(r, "ulang_")) else "tidak"
        df.at[i, "perlu_dicek"] = "ya" if (df.at[i, "konsisten_ulang"] == "tidak" or not t1
                                           or (len(t1) >= 2 and df.at[i, "fokus_utama"] == "")) else ""


def simpan(df: pd.DataFrame, f_out: Path):
    turunkan(df)
    f_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f_out, index=False, encoding="utf-8-sig")


def tulis_info(d: Path, prompt: str, sid: str):
    info = dict(model=MODEL_NAME, thinking=getattr(ai, "THINKING_LEVEL", None),
                temperature=getattr(ai, "TEMPERATURE", None), ulangan=ULANGAN, batas_terkait=BATAS_TERKAIT,
                versi_prompt=VERSI_PROMPT, prompt=prompt, file_fokus=str(F_FOKUS),
                waktu=datetime.now().isoformat(timespec="seconds"), sidik_input=sid)
    (d / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def catat_log(d: Path, topik, ulangan, mentah):
    with open(d / "log_respons.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(waktu=datetime.now().isoformat(timespec="seconds"), model=MODEL_NAME,
                                topik=topik, ulangan=ulangan, mentah=mentah), ensure_ascii=False) + "\n")


# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────
def main():
    global MODEL_NAME, EMBEDDING
    for x in sys.argv[1:]:
        if x.startswith("model="):
            MODEL_NAME = x[len("model="):].strip()
        elif x.startswith("embedding="):
            EMBEDDING = x[len("embedding="):].strip()
        else:
            raise SystemExit(f"Argumen tidak dikenal: {x} (pakai: [model=<nama>] [embedding=e5q|specter2])")
    atur_folder(EMBEDDING)
    fokus, topik = baca_fokus(), baca_topik()
    prompt = buat_prompt(fokus)
    ai.SYSTEM_PROMPT = prompt
    ai.MODEL_NAME = MODEL_NAME
    ai.MAKS_SIBUK = max(getattr(ai, "MAKS_SIBUK", 4), 8)
    d = dir_model(MODEL_NAME)
    d.mkdir(parents=True, exist_ok=True)
    f_out = d / "peta_fokus.csv"
    df = muat_hasil(topik, f_out)
    todo = [i for i in df.index if not lengkap(df.loc[i], ULANGAN)]
    print(f"Embedding: {EMBEDDING} | topik: {len(df)} | perlu dinilai: {len(todo)} | Gemini {MODEL_NAME} | "
          f"prompt {VERSI_PROMPT} | ulangan {ULANGAN} | batas terkait >= {BATAS_TERKAIT}")
    tulis_info(d, prompt, sidik(fokus, topik))
    berhenti = None
    if todo:
        pool = ai.KeyPool()
        try:
            for n, i in enumerate(todo, 1):
                r = topik.loc[i]
                gagal = False
                for u in range(1, ULANGAN + 1):
                    if u == 1 and all(str(df.at[i, f"skor_{k}"]).strip() != "" for k in KODE):
                        continue
                    if u == 2 and all(str(df.at[i, f"ulang_{k}"]).strip() != "" for k in KODE):
                        continue
                    hasil = None
                    for _ in range(2):
                        mentah = ai.panggil_gemini(pool, teks_topik(r))
                        catat_log(d, str(r["topik"]), u, mentah)
                        hasil = urai(mentah)
                        if hasil:
                            break
                    if not hasil:
                        gagal = True
                        break
                    for k in KODE:
                        if u == 1:
                            df.at[i, f"skor_{k}"] = str(hasil[k][0])
                            df.at[i, f"alasan_{k}"] = hasil[k][1]
                        else:
                            df.at[i, f"ulang_{k}"] = str(hasil[k][0])
                    df.at[i, "model"] = MODEL_NAME
                    df.at[i, "versi_prompt"] = VERSI_PROMPT
                    time.sleep(ai.SLEEP_BETWEEN_CALLS)
                turunkan(df)
                if gagal:
                    print(f"[{n}/{len(todo)}] T{r['topik']:>2} -> gagal (jalankan ulang nanti)")
                else:
                    print(f"[{n}/{len(todo)}] T{r['topik']:>2} {str(r['nama'])[:42]:<42} -> "
                          f"{df.at[i, 'fokus_terkait'] or '(tidak ada)'}"
                          + ("  [cek]" if df.at[i, "perlu_dicek"] == "ya" else ""))
                if n % 10 == 0:
                    simpan(df, f_out)
        except (ai.SemuaKeyHabis, ai.ServerSibuk) as e:
            berhenti = f"{type(e).__name__}: {str(e)[:150]}"
        except KeyboardInterrupt:
            berhenti = "dihentikan manual (Ctrl+C)"
    simpan(df, f_out)
    selesai = df[df.apply(lambda r: lengkap(r, 1), axis=1)]
    print(f"\nTersimpan: {f_out} | topik sudah dinilai: {len(selesai)} dari {len(df)}")
    if berhenti:
        print(f"[STOP] {berhenti}. Progres aman; jalankan ulang perintah yang sama untuk melanjutkan.")
    if len(selesai):
        print("Topik terkait per fokus (ulangan 1):")
        for k in KODE:
            print(f"  {k}: {int((selesai[f'skor_{k}'].astype(int) >= BATAS_TERKAIT).sum())}")
        print(f"Tanpa fokus terkait: {int((selesai['fokus_terkait'] == '').sum())} topik")
        ada = selesai[selesai["konsisten_ulang"] != ""]
        if len(ada):
            print(f"Konsistensi ulangan 1 vs 2 (himpunan fokus sama): "
                  f"{int((ada['konsisten_ulang'] == 'ya').sum())} dari {len(ada)} topik")
        cek = selesai[selesai["perlu_dicek"] == "ya"]
        print(f"Perlu dicek (tidak konsisten, tanpa fokus, atau seri): {len(cek)} topik"
              + (": " + ", ".join(f"T{t}" for t in cek["topik"]) if len(cek) else ""))
    print("Berikutnya: cek manual hasilnya (utamakan topik perlu_dicek = ya), lalu isi fokus_final dan "
          "catatan_peneliti di peta_fokus.csv.")


if __name__ == "__main__":
    main()