"""
app/preprocessing/cleaning_data/cek_atribusi_penulis.py   (HANYA MEMBACA, tidak mengubah apa pun)

Mencari paper yang MUNGKIN bukan karya dosen Petra (salah cocok nama penulis / homonim).
Skrip ini hanya MENDETEKSI kandidat; keputusan tetap lewat cek manual.

3 sinyal (makin banyak sinyal, makin curiga):
  S1 afiliasi : kolom afiliasi ada isinya, tapi TIDAK ada yang menyebut Petra
  S2 bidang   : embedding paper jauh dari paper-paper lain di prodi yang sama
                (mis. paper kedokteran gigi tercatat milik dosen Teknik Mesin)
  S3 kata     : judul berisi istilah kesehatan/kedokteran (dental, clinical, patient, ...) TAPI paper tidak
                tercatat milik prodi kesehatan (PRODI_KESEHATAN). Petra PUNYA prodi Kedokteran & Kedokteran Gigi,
                jadi paper kedokteran dari dosen prodi itu SAH dan tidak ditandai.

Paper yang dikecualikan (tipe_dikecualikan / jurnal_mahasiswa) TIDAK ikut dicek dan TIDAK ikut membentuk
centroid prodi (S2), karena tidak dipakai di analisis.

Output: data/review/cek_atribusi_penulis.csv (urut paling curiga; kolom 'keputusan' diisi manual:
        sah / salah_atribusi / ragu), + ringkasan di terminal
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

PERSENTIL_JAUH = 3          # S2: paper dgn kemiripan-ke-prodi di bawah persentil ini dianggap jauh
KATA_LUAR_BIDANG = r"\b(?:dental|dentist\w*|denture\w*|overdenture|tooth|teeth|periodont\w*|orthodont\w*|maxillar\w*|" \
                   r"mandib\w*|cranial|zygomatic|bizygomatic|clinical|patients?|nurs(?:e|es|ing)|hospital\w*|" \
                   r"surgery|surgical|disease|cancer|tumou?r|pregnan\w*|pharmac\w*|medicine|medical|" \
                   r"veterinar\w*|bacteri\w*|mollus\w*|enzym\w*|radiograph\w*)\b"
PRODI_KESEHATAN = r"kedokteran|teknologi pangan"   # prodi yang wajar menulis istilah kesehatan/biologi
POLA_PETRA = r"petra|kristen petra|christian univ\w* petra|pcu\b"


def find_base_dir(start: Path) -> Path:
    for p in start.parents:
        if (p / "data" / "dosen" / "Dosen.csv").exists():
            return p
    raise SystemExit(f"Tidak menemukan data/dosen/Dosen.csv di atas {start}")


BASE_DIR = find_base_dir(Path(__file__).resolve())
CORPUS = BASE_DIR / "data" / "publikasi" / "final" / "corpus_siap_topik.csv"
EMB_NPY = BASE_DIR / "data" / "embedding" / "specter2.npy"
META_CSV = BASE_DIR / "data" / "embedding" / "specter2_meta.csv"
OUT_CSV = BASE_DIR / "data" / "review" / "cek_atribusi_penulis.csv"


def main():
    df = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    n_awal = len(df)
    for kol in ("tipe_dikecualikan", "jurnal_mahasiswa"):
        if kol in df.columns:
            df = df[~df[kol].astype(str).str.strip().str.lower().eq("true")]
        else:
            print(f"[!] Kolom {kol} tidak ada -> jalankan penandanya dulu (mark_pubType.py / mark_journal.py).")
    df = df.reset_index(drop=True)
    print(f"Korpus: {n_awal} paper | dicek (tanpa yang dikecualikan): {len(df)}")

    # ── kolom yang tersedia ──
    kol_afil = [c for c in df.columns if re.search(r"affil|afil|institu", c, re.I)]
    kol_prodi = next((c for c in ("prodi", "prodi_dosen", "program_studi") if c in df.columns), None)
    kol_dosen = next((c for c in ("dosen_cocok", "dosen", "nama_dosen", "penulis_petra") if c in df.columns), None)
    kol_venue = next((c for c in ("jurnal", "venue", "sumber_publikasi", "nama_jurnal") if c in df.columns), None)
    print(f"Kolom afiliasi : {kol_afil or '(tidak ada)'}")
    print(f"Kolom prodi    : {kol_prodi or '(tidak ada)'} | dosen: {kol_dosen or '-'} | jurnal: {kol_venue or '-'}")

    # ── S1: afiliasi ──
    if kol_afil:
        gabung = df[kol_afil].apply(lambda r: " | ".join(x for x in r if x.strip()), axis=1)
        ada_afil = gabung.str.strip() != ""
        ada_petra = gabung.str.contains(POLA_PETRA, case=False, regex=True)
        df["S1_afiliasi_tanpa_petra"] = ada_afil & ~ada_petra
        df["afiliasi_ringkas"] = gabung.str[:200]
        print(f"\nS1: afiliasi terisi {int(ada_afil.sum())} | menyebut Petra {int((ada_afil & ada_petra).sum())} | "
              f"TIDAK menyebut Petra {int(df['S1_afiliasi_tanpa_petra'].sum())}")
    else:
        df["S1_afiliasi_tanpa_petra"] = False
        df["afiliasi_ringkas"] = ""

    # ── S2: jauh dari prodi sendiri (di ruang SPECTER2) ──
    df["sim_ke_prodi"] = np.nan
    df["S2_jauh_dari_prodi"] = False
    if kol_prodi and EMB_NPY.exists():
        E = np.load(EMB_NPY)
        meta = pd.read_csv(META_CSV, dtype=str, keep_default_na=False)
        pos = {p: i for i, p in enumerate(meta["paper_id"])}
        ok = df["paper_id"].map(lambda p: p in pos).to_numpy()
        En = np.zeros((len(df), E.shape[1]), dtype=np.float32)
        En[ok] = E[[pos[p] for p in df.loc[ok, "paper_id"]]]
        En /= np.maximum(np.linalg.norm(En, axis=1, keepdims=True), 1e-9)
        prodi_list = df[kol_prodi].str.split(r"[;|]").apply(lambda xs: [x.strip() for x in xs if x.strip()])
        anggota = {}
        for i, ps in enumerate(prodi_list):
            for p in ps:
                anggota.setdefault(p, []).append(i)
        jumlah = {p: En[idx].sum(axis=0) for p, idx in anggota.items()}
        sims = np.full(len(df), np.nan)
        for i, ps in enumerate(prodi_list):
            if not ok[i]:
                continue
            terbaik = -1.0
            for p in ps:
                n = len(anggota[p])
                if n < 5:
                    continue
                c = (jumlah[p] - En[i]) / (n - 1)          # centroid prodi TANPA paper ini sendiri
                terbaik = max(terbaik, float(En[i] @ c / max(np.linalg.norm(c), 1e-9)))
            if terbaik > -1:
                sims[i] = terbaik
        df["sim_ke_prodi"] = np.round(sims, 4)
        batas = np.nanpercentile(sims, PERSENTIL_JAUH)
        df["S2_jauh_dari_prodi"] = pd.Series(sims < batas).fillna(False).to_numpy()
        print(f"S2: kemiripan ke prodi sendiri median {np.nanmedian(sims):.3f} | batas persentil {PERSENTIL_JAUH} "
              f"= {batas:.3f} | di bawah batas: {int(df['S2_jauh_dari_prodi'].sum())}")

    # ── S3: istilah luar bidang di judul ──
    ada_kata = df["judul"].str.contains(KATA_LUAR_BIDANG, case=False, regex=True) | \
        df.get("title_en", pd.Series("", index=df.index)).str.contains(KATA_LUAR_BIDANG, case=False, regex=True)
    prodi_sehat = df[kol_prodi].str.contains(PRODI_KESEHATAN, case=False, regex=True) if kol_prodi else False
    df["S3_kata_luar_bidang"] = ada_kata & ~prodi_sehat
    print(f"S3: judul dgn istilah kesehatan: {int(ada_kata.sum())} | di antaranya BUKAN milik prodi kesehatan: "
          f"{int(df['S3_kata_luar_bidang'].sum())}")

    sinyal = ["S1_afiliasi_tanpa_petra", "S2_jauh_dari_prodi", "S3_kata_luar_bidang"]
    df["jumlah_sinyal"] = df[sinyal].sum(axis=1)
    cur = df[df["jumlah_sinyal"] > 0].sort_values(["jumlah_sinyal", "sim_ke_prodi"], ascending=[False, True])

    print("\n=== Jumlah paper per banyaknya sinyal ===")
    print(df["jumlah_sinyal"].value_counts().sort_index().to_string())
    print("\n=== Kombinasi sinyal ===")
    print(cur[sinyal].astype(int).astype(str).agg("".join, axis=1).map(
        lambda s: "+".join(n.split("_")[0] for n, b in zip(sinyal, s) if b == "1")).value_counts().to_string())

    print("\n=== 30 paling curiga ===")
    for _, r in cur.head(30).iterrows():
        tanda = "+".join(n.split("_")[0] for n in sinyal if r[n])
        print(f"  [{tanda:8}] {r['paper_id']} | sim {r['sim_ke_prodi']} | {r[kol_prodi][:35] if kol_prodi else ''}"
              f"{' | ' + r[kol_dosen][:30] if kol_dosen else ''}\n             {r['judul'][:100]}")

    cur = cur.assign(keputusan="")
    kol_out = ["paper_id", "keputusan", "jumlah_sinyal"] + sinyal + ["sim_ke_prodi", "judul"] + \
        [c for c in ("title_en",) if c in df.columns] + \
        [c for c in (kol_dosen, kol_prodi, kol_venue, "sumber", "tahun") if c and c in df.columns] + \
        ["afiliasi_ringkas", "layak_topik_final"]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    cur[kol_out].to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSemua kandidat ({len(cur)}): {OUT_CSV}")
    print("Belum ada yang diubah. Cek manual dulu, terutama yang >= 2 sinyal.")


if __name__ == "__main__":
    main()