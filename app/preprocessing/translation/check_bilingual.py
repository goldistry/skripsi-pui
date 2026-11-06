"""
app/preprocessing/translation/cek_bilingual.py

Cek ulang label bilingual hasil lang_detection.py dengan cara INDEPENDEN (fastText per kalimat,
lokal, tanpa API): abstrak dianggap bilingual kalau berisi dua BLOK bahasa berbeda yang masing-
masing cukup besar (>= MIN_PORSI panjang teks) dan tersusun berurutan (bukan istilah asing yang
tersebar). Contoh: blok Indonesia lalu blok Inggris (judul + abstrak Inggris) -> bilingual id+en.

Keluaran:
  data/review/cek_bilingual.csv  -> semua abstrak yang label Gemini-nya BEDA dengan cek per-kalimat
Dengan APPLY=True: baris yang cek per-kalimatnya bilingual tapi Gemini bilang tidak -> dikoreksi
  (bilingual_duplicate_abstrak=True, duplicate_langs_abstrak, bilingual_sumber='cek_kalimat'),
  dan untuk SEMUA abstrak bilingual yang punya blok Inggris, kolom `abstrak_bagian_en` diisi
  potongan Inggrisnya (berguna di tahap translate: tak perlu diterjemahkan).
  Backup: corpus_bahasa.BAK_bilingual.csv
"""

import re
import shutil
from pathlib import Path

import fasttext
import pandas as pd

APPLY = False
MIN_PORSI = 0.25        # tiap blok bahasa minimal 25% panjang abstrak
MAKS_PERGANTIAN = 3     # >3 kali ganti bahasa antar kalimat = istilah tersebar, bukan 2 blok
MIN_KALIMAT = 20        # kalimat < 20 huruf tidak dinilai (terlalu pendek utk fastText)


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_bahasa.csv"
FASTTEXT_MODEL = BASE_DIR / "models" / "lid.176.ftz"
OUT_CSV = BASE_DIR / "data" / "review" / "cek_bilingual.csv"


def is_true(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def kalimat(teks: str) -> list:
    return [k.strip() for k in re.split(r"(?<=[.!?])\s+", str(teks)) if k.strip()]


def analisis(model, teks: str) -> dict:
    """Bahasa per kalimat -> porsi per bahasa, jumlah pergantian, blok Inggris."""
    lab = []
    for k in kalimat(teks):
        if len(re.findall(r"[A-Za-z一-鿿]", k)) < MIN_KALIMAT:
            continue
        lang = model.predict(k.replace("\n", " "), k=1)[0][0].replace("__label__", "")
        lab.append((lang, k))
    if not lab:
        return {"bilingual": False, "langs": [], "porsi": "", "ganti": 0, "bagian_en": ""}
    total = sum(len(k) for _, k in lab)
    porsi = {}
    for lang, k in lab:
        porsi[lang] = porsi.get(lang, 0) + len(k) / total
    urut = sorted(porsi.items(), key=lambda x: -x[1])
    ganti = sum(1 for a, b in zip(lab, lab[1:]) if a[0] != b[0])
    bil = len(urut) >= 2 and urut[1][1] >= MIN_PORSI and ganti <= MAKS_PERGANTIAN
    langs = [urut[0][0], urut[1][0]] if bil else []
    bagian_en = " ".join(k for lang, k in lab if lang == "en") if bil and "en" in langs else ""
    return {"bilingual": bil, "langs": langs, "ganti": ganti, "bagian_en": bagian_en,
            "porsi": ", ".join(f"{l}:{p:.0%}" for l, p in urut[:3])}


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False).astype(object)
    model = fasttext.load_model(str(FASTTEXT_MODEL))
    target = df["layak_topik"].apply(is_true)
    print(f"Abstrak dicek: {int(target.sum())}")

    rows = []
    for c in ["bilingual_sumber", "abstrak_bagian_en"]:
        if c not in df.columns:
            df[c] = ""
    for i in df.index[target]:
        a = analisis(model, df.at[i, "abstract"])
        gem = is_true(df.at[i, "bilingual_duplicate_abstrak"])
        if a["bilingual"] != gem:
            rows.append({"paper_id": df.at[i, "paper_id"], "gemini_bilingual": gem,
                         "gemini_langs": df.at[i, "duplicate_langs_abstrak"],
                         "kalimat_bilingual": a["bilingual"], "kalimat_langs": ";".join(a["langs"]),
                         "porsi_bahasa": a["porsi"], "n_ganti_bahasa": a["ganti"],
                         "judul": df.at[i, "judul"], "abstract_awal": df.at[i, "abstract"][:200],
                         "abstract_akhir": df.at[i, "abstract"][-200:]})
        if APPLY:
            if a["bilingual"] and not gem:
                df.at[i, "bilingual_duplicate_abstrak"] = True
                df.at[i, "duplicate_langs_abstrak"] = ";".join(a["langs"])
                df.at[i, "bilingual_sumber"] = "cek_kalimat"
            elif gem:
                df.at[i, "bilingual_sumber"] = "gemini"
            if a["bagian_en"] and (a["bilingual"] or gem):
                df.at[i, "abstrak_bagian_en"] = a["bagian_en"]

    beda = pd.DataFrame(rows)
    gem_all = df.loc[target, "bilingual_duplicate_abstrak"].apply(is_true)
    print(f"Bilingual menurut Gemini        : {int(gem_all.sum())}")
    if len(beda):
        print(f"Beda pendapat Gemini vs per-kalimat: {len(beda)}")
        print(f"  - per-kalimat BILINGUAL, Gemini tidak : {int(beda['kalimat_bilingual'].sum())}  <- kemungkinan terlewat")
        print(f"  - Gemini BILINGUAL, per-kalimat tidak : {int((~beda['kalimat_bilingual']).sum())}  <- cek manual")
        print("\nPola bahasa yang terlewat:")
        print(beda.loc[beda["kalimat_bilingual"], "kalimat_langs"].value_counts().to_string())
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    beda.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nRincian: {OUT_CSV}")

    if APPLY:
        shutil.copy2(CORPUS, CORPUS.with_suffix(".BAK_bilingual.csv"))
        df.to_csv(CORPUS, index=False, encoding="utf-8")
        akhir = df.loc[target, "bilingual_duplicate_abstrak"].apply(is_true)
        print(f"DITULIS. Bilingual sekarang: {int(akhir.sum())} | punya bagian Inggris: "
              f"{int((df.loc[target, 'abstrak_bagian_en'] != '').sum())}")
    else:
        print("(APPLY=False: belum ada yang diubah)")


if __name__ == "__main__":
    main()