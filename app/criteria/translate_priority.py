"""
translate_priority.py   v1.0 (11 Nov 2026)
Taruh di: app/criteria/translate_priority.py

Terjemahkan bidang, tema, dan topik prioritas nasional (data/prioritas_nasional/prioritas_nasional.csv) ke
Inggris dengan Gemini, memakai fungsi yang SAMA dengan korpus (import langsung dari
app/preprocessing/translation/translate.py: model, prompt sistem, temperature 0.1, thinking, rotasi key).
Jadi metode terjemahan acuan = metode terjemahan korpus.

ALUR
  - Teks unik saja yang diterjemahkan (10 bidang + 55 tema + 329 topik = 394 panggilan, ~30-40 menit).
  - Progres disimpan di data/prioritas_nasional/terjemahan_gemini.csv -> kalau berhenti (503/limit),
    jalankan ulang; yang sudah sukses tidak diulang.
  - prioritas_nasional.csv BARU diubah setelah SEMUA teks sukses (tidak pernah setengah Gemini setengah lama):
      bidang_en, tema_en, topik_en   -> diganti hasil Gemini
      topik_en_claude                -> terjemahan lama (dari chat), hanya untuk pembanding; tidak dipakai
      translate_model                -> model Gemini
  - Di akhir dicetak topik yang hasil Gemini-nya paling berbeda dari terjemahan lama -> cek manual itu saja.

PAKAI
  python translate_priority.py
Lalu: python embed_reference.py
"""

import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
sys.path.insert(0, str(BASE_DIR / "app" / "preprocessing" / "translation"))
import translate as tr  # noqa: E402   (fungsi & pengaturan Gemini yang sama dengan korpus)

tr.MAKS_SIBUK = 8                       # lebih sabar terhadap 503; tidak mengubah cara menerjemahkan
CSV = BASE_DIR / "data" / "prioritas_nasional" / "prioritas_nasional.csv"
CACHE = BASE_DIR / "data" / "prioritas_nasional" / "terjemahan_gemini.csv"
JENIS = {"bidang": "research field", "tema": "research theme", "topik": "research topic"}
N_CEK = 15


def rapi(t) -> str:
    t = re.sub(r"^\s*(?:translation|english)\s*:\s*", "", str(t or ""), flags=re.I)
    return re.sub(r"\s+", " ", t).strip().strip('"').strip()


def muat_cache() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_csv(CACHE, dtype=str, keep_default_na=False)
    return pd.DataFrame(columns=["jenis", "teks_id", "teks_en", "model", "status"])


def main():
    if not CSV.exists():
        raise SystemExit(f"{CSV} belum ada.")
    df = pd.read_csv(CSV, dtype=str, keep_default_na=False)
    tugas = [(j, t) for j in JENIS for t in dict.fromkeys(df[j])]
    c = muat_cache()
    sudah = {(r.jenis, r.teks_id) for r in c.itertuples() if r.status == "success" and r.model == tr.MODEL_NAME}
    todo = [x for x in tugas if x not in sudah]
    print(f"Model: {tr.MODEL_NAME} | teks unik: {len(tugas)} | sudah: {len(tugas) - len(todo)} | sisa: {len(todo)}")

    if todo:
        pool = tr.KeyPool()
        baru, berhenti = [], None
        try:
            for n, (j, t) in enumerate(todo, start=1):
                res = tr.translate_single_field(pool, t, JENIS[j])
                en = rapi(res)
                ok = bool(en) and "\n" not in str(res).strip()
                baru.append({"jenis": j, "teks_id": t, "teks_en": en, "model": tr.MODEL_NAME,
                             "status": "success" if ok else "failed"})
                if n % 20 == 0 or not ok:
                    print(f"[{n}/{len(todo)}] {j}: {'ok' if ok else 'GAGAL/aneh'} | {t[:50]}")
                if n % 20 == 0:
                    c = pd.concat([c, pd.DataFrame(baru)]).drop_duplicates(["jenis", "teks_id"], keep="last")
                    c.to_csv(CACHE, index=False, encoding="utf-8-sig")
                    baru = []
                time.sleep(tr.SLEEP_BETWEEN_CALLS)
        except tr.SemuaKeyHabis as e:
            berhenti = f"Semua API key kena limit ({e})."
        except tr.ServerSibuk as e:
            berhenti = f"Server Gemini sibuk terus ({e})."
        except KeyboardInterrupt:
            berhenti = "Dihentikan manual (Ctrl+C)."
        finally:
            c = pd.concat([c, pd.DataFrame(baru)]).drop_duplicates(["jenis", "teks_id"], keep="last")
            c.to_csv(CACHE, index=False, encoding="utf-8-sig")
        if berhenti:
            raise SystemExit(f"[STOP] {berhenti} Progres tersimpan di {CACHE.name}; jalankan ulang nanti.")

    ok = c[(c["status"] == "success") & (c["model"] == tr.MODEL_NAME)]
    peta = {(r.jenis, r.teks_id): r.teks_en for r in ok.itertuples()}
    kurang = [x for x in tugas if x not in peta]
    if kurang:
        raise SystemExit(f"{len(kurang)} teks gagal/aneh (lihat {CACHE.name}, status=failed) -> jalankan ulang. "
                         f"prioritas_nasional.csv belum diubah.")

    if "topik_en_claude" not in df.columns:
        df["topik_en_claude"] = df["topik_en"]
    for j in JENIS:
        df[f"{j}_en"] = [peta[(j, t)] for t in df[j]]
    df["translate_model"] = tr.MODEL_NAME
    df.to_csv(CSV, index=False, encoding="utf-8-sig")
    print(f"\nprioritas_nasional.csv diperbarui (bidang_en, tema_en, topik_en = Gemini).")

    n = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())  # noqa: E731
    df["mirip"] = [SequenceMatcher(None, n(a), n(b)).ratio() for a, b in zip(df["topik_en"], df["topik_en_claude"])]
    print(f"Kemiripan teks Gemini vs terjemahan lama: median {df['mirip'].median():.2f}")
    print(f"{N_CEK} topik paling berbeda (cek: apakah makna Gemini sesuai teks Indonesia?):")
    for r in df.nsmallest(N_CEK, "mirip").itertuples():
        print(f"  {r.id_topik} ({r.mirip:.2f}) ID: {r.topik}\n      Gemini: {r.topik_en}\n      lama  : {r.topik_en_claude}")
    print("\nBerikutnya: python embed_reference.py")


if __name__ == "__main__":
    main()