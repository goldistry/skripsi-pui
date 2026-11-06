"""
app/preprocessing/translation/cek_label_bahasa.py

Cek silang label bahasa hasil Gemini (lang_detection.py) dengan 2 penilai lokal:
  1. fastText untuk SELURUH teks (sangat andal utk en vs id pada teks panjang)
  2. category_bahasa (language_utils.categorize_language)
Contoh salah label: abstrak jelas berbahasa Inggris tapi bahasa_abstrak_asli = 'id'.

Kenapa penting:
  - teks non-Inggris dilabel 'en'  -> TIDAK diterjemahkan -> teks Indonesia masuk topic modeling (BERBAHAYA)
  - teks Inggris dilabel 'id'      -> "diterjemahkan" Inggris->Inggris (buang kuota, teks jadi parafrase)

Aturan koreksi (APPLY=True), hanya utk abstrak NON-bilingual:
  fastText (keyakinan >= MIN_CONF) BEDA dengan Gemini DAN category_bahasa sependapat dgn fastText
  -> pakai label fastText. Label asli Gemini disimpan di bahasa_abstrak_gemini.
Judul TIDAK pernah dikoreksi otomatis: fastText tidak andal utk teks pendek & HURUF KAPITAL
  (mis. 'AN ALTERNATIVE STUDY OF ... COW DUNG' -> 'de' 0.98). Hanya kasus berbahaya (Gemini 'en',
  fastText 'id' dgn keyakinan >= MIN_CONF_JUDUL, setelah judul di-lowercase) yang dilaporkan utk cek manual.
Tidak ada baris yang dihapus. Backup: corpus_bahasa.BAK_label.csv
"""

import re
import shutil
from pathlib import Path

import fasttext
import pandas as pd

APPLY = True
MIN_CONF = 0.80
MIN_CONF_JUDUL = 0.80
SAMAKAN = {"ms": "id", "jv": "id", "su": "id", "min": "id"}   # fastText sering tertukar id<->Melayu dkk


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_bahasa.csv"
FASTTEXT_MODEL = BASE_DIR / "models" / "lid.176.ftz"
OUT_CSV = BASE_DIR / "data" / "review" / "cek_label_bahasa.csv"


def is_true(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def ft(model, teks: str, lower: bool = False):
    t = re.sub(r"\s+", " ", str(teks)).strip()
    if lower:
        t = t.lower()          # fastText kacau utk teks ALL-CAPS
    if not t:
        return "", 0.0
    lab, prob = model.predict(t, k=1)
    lang = lab[0].replace("__label__", "")
    return SAMAKAN.get(lang, lang), float(prob[0])


def kategori_ke_kode(cat: str) -> str:
    c = str(cat).lower()
    if "bilingual" in c or "kosong" in c or not c:
        return ""
    if "inggris" in c or "english" in c:
        return "en"
    if "indonesia" in c:
        return "id"
    return ""


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False).astype(object)
    model = fasttext.load_model(str(FASTTEXT_MODEL))
    target = df["layak_topik"].apply(is_true)
    for c in ["bahasa_abstrak_gemini", "bahasa_judul_gemini", "bahasa_koreksi"]:
        if c not in df.columns:
            df[c] = ""

    rows = []
    n_abs = n_jud = 0
    for i in df.index[target]:
        # ── ABSTRAK ──
        gem = str(df.at[i, "bahasa_abstrak_asli"])
        bil = is_true(df.at[i, "bilingual_duplicate_abstrak"])
        f_lang, f_conf = ft(model, df.at[i, "abstract"])
        cat = kategori_ke_kode(df.at[i, "category_bahasa"])
        if not bil and f_lang and f_lang != gem:
            koreksi = f_conf >= MIN_CONF and cat == f_lang
            rows.append({"paper_id": df.at[i, "paper_id"], "bagian": "abstrak", "gemini": gem,
                         "fasttext": f_lang, "fasttext_conf": round(f_conf, 3), "category_bahasa": cat,
                         "dikoreksi": koreksi, "teks": str(df.at[i, "abstract"])[:200]})
            if koreksi:
                n_abs += 1
                if APPLY:
                    if not df.at[i, "bahasa_abstrak_gemini"]:
                        df.at[i, "bahasa_abstrak_gemini"] = gem
                    df.at[i, "bahasa_abstrak_asli"] = f_lang
                    df.at[i, "bahasa_koreksi"] = (df.at[i, "bahasa_koreksi"] + f" abstrak {gem}->{f_lang};").strip()
        # ── JUDUL: hanya lapor arah berbahaya (Gemini 'en', padahal Indonesia) ──
        gj = str(df.at[i, "bahasa_judul_asli"])
        judul = str(df.at[i, "judul"])
        j_lang, j_conf = ft(model, judul, lower=True)
        if gj == "en" and j_lang == "id" and j_conf >= MIN_CONF_JUDUL:
            rows.append({"paper_id": df.at[i, "paper_id"], "bagian": "judul", "gemini": gj,
                         "fasttext": j_lang, "fasttext_conf": round(j_conf, 3), "category_bahasa": "",
                         "dikoreksi": False, "teks": judul[:200]})

    out = pd.DataFrame(rows)
    print(f"Dicek: {int(target.sum())} paper (layak_topik)")
    if out.empty:
        print("Tidak ada beda label. Selesai.")
        return
    print("\nBeda label Gemini vs fastText (per bagian, arah):")
    out["arah"] = out["gemini"] + " -> " + out["fasttext"]
    print(pd.crosstab([out["bagian"], out["arah"]], out["dikoreksi"].map({True: "dikoreksi", False: "hanya lapor"}))
          .to_string())
    bahaya = out[(out["gemini"] == "en") & (out["fasttext"] != "en")]
    print(f"\n[!] Berbahaya (dilabel 'en' padahal bukan -> tidak akan diterjemahkan): {len(bahaya)}")
    for _, r in bahaya.head(10).iterrows():
        print(f"    {r['paper_id']} [{r['bagian']}] fastText {r['fasttext']} ({r['fasttext_conf']}): {r['teks'][:80]}")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nRincian: {OUT_CSV}")
    print(f"Akan/terkoreksi: abstrak {n_abs} (judul tidak dikoreksi otomatis)")

    if APPLY:
        shutil.copy2(CORPUS, CORPUS.with_suffix(".BAK_label.csv"))
        df.to_csv(CORPUS, index=False, encoding="utf-8")
        print(f"DITULIS ke {CORPUS} -> jalankan (ulang) translate.py; baris yg labelnya berubah otomatis diproses ulang.")
    else:
        print("(APPLY=False: belum ada yang diubah)")


if __name__ == "__main__":
    main()