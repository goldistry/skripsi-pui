"""
app/analysis/ambang_dosen.py   (READ ONLY: tidak mengubah file hasil apa pun)

AMBANG KEKUATAN SDM: dosen dihitung kalau punya minimal k paper riset di topik (2021-2025), k = 1..K_MAKS.
Skor utama memakai k = 1 (arahan pembimbing 12 Nov); k = 2 sudah ada sebagai skenario di buku. Skrip ini
memperluas ke k = 3..5 untuk menjawab pertanyaan penguji: "jumlah dosen lebih mencerminkan banyaknya paper;
bisa saja dosen kebetulan menulis satu paper di topik itu".

Untuk setiap k: kolom SDM diganti, kriteria lain tetap, skor dihitung dengan fungsi score_topics.py yang sama.
Dilaporkan: 5 besar, peringkat T1/T4/T6/T7/T0, Spearman vs k = 1, korelasi SDM dengan jumlah paper topik
(makin kecil = makin tidak sekadar mencerminkan ukuran topik), dan jumlah dosen per topik.

Output: data/review/ambang_dosen/peringkat_per_k.csv, sdm_per_k.csv, ringkasan.txt
Cara RUN: python app/analysis/ambang_dosen.py
"""

import sys
from pathlib import Path

import pandas as pd

APP = Path(__file__).resolve().parents[1]
for sub in ("topic_modeling", "criteria"):
    sys.path.insert(0, str(APP / sub))
import topic_modeling as tm_mod  # noqa: E402
import score_topics as st  # noqa: E402

MODEL = "e5q"
K_MAKS = 5
OUT = tm_mod.BASE_DIR / "data" / "review" / "ambang_dosen"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = tm_mod.dir_hasil(MODEL)
    w = st.bobot_global()
    nm = st.nama_topik(d)
    dok = st.baca_csv(d / "dokumen_topik.csv")
    topik = pd.read_csv(d / f"centroid_topik_{MODEL}_ids.csv")["topik"].astype(int).tolist()
    campur = nm["campuran"].reindex(topik).fillna("tidak")
    sit = st.baca_csv(st.SITASI_CSV)[["paper_id", "gs_kutipan"]]
    sit["gs_kutipan"] = pd.to_numeric(sit["gs_kutipan"], errors="coerce")
    sit = sit.dropna().drop_duplicates("paper_id")

    riset = st.paper_riset(dok)
    raw = st.kriteria_internal(riset, topik, st.MIN_PAPER_SDM, sit)
    raw = raw.join(st.kriteria_tren(riset, topik)).join(st.kriteria_embedding(d, MODEL, topik))
    for k in st.KRIT:
        raw[k] = raw[k].fillna(raw[k].median())

    sk1 = st.skor(raw, w)
    ref = st.baca_csv(d / "skor_topik.csv").set_index("topik")
    ref.index = ref.index.astype(int)
    selisih = (sk1.round(4) - pd.to_numeric(ref["skor_ahp"]).reindex(topik)).abs().max()
    print(f"[cek] k = 1 vs skor_topik.csv: selisih maksimum {selisih:.4f}"
          + ("  (sama)" if selisih <= 0.0001 else "  <- BERBEDA, kirim output ini"))

    utama5 = st.lima_besar(sk1, campur)
    pantau = list(dict.fromkeys(utama5 + [1, 4, 6, 7, 0]))
    peringkat, sdm_k, baris = {}, {}, []
    for k in range(1, K_MAKS + 1):
        sdm = st.kriteria_internal(riset, topik, k, sit)["sdm"]
        sdm_k[f"k{k}"] = sdm.astype(int)
        r2 = raw.copy()
        r2["sdm"] = sdm
        s = st.skor(r2, w)
        pr = s.rank(ascending=False, method="min").astype(int)
        peringkat[f"k{k}"] = pr
        l5 = st.lima_besar(s, campur)
        baris.append({
            "k": k,
            "spearman_vs_k1": round(sk1.corr(s, method="spearman"), 3),
            "irisan_5_besar": len(set(l5) & set(utama5)),
            "5_besar": ", ".join(f"T{t}" for t in l5),
            "peringkat_rekomendasi": ", ".join(f"T{t} #{pr[t]}" for t in pantau),
            "spearman_sdm_vs_jumlah_paper": round(sdm.corr(raw["n_paper_riset_2021_2025"], method="spearman"), 3),
            "topik_dengan_sdm_0": int((sdm == 0).sum()),
        })
    hasil = pd.DataFrame(baris)
    hasil.to_csv(OUT / "ringkasan_per_k.csv", index=False, encoding="utf-8-sig")

    tp = pd.DataFrame(peringkat, index=topik)
    tp.insert(0, "nama", nm["nama"].reindex(topik))
    tp.insert(1, "paper_riset_2021_2025", raw["n_paper_riset_2021_2025"].astype(int))
    tp.sort_values("k1").to_csv(OUT / "peringkat_per_k.csv", encoding="utf-8-sig")
    sd = pd.DataFrame(sdm_k, index=topik)
    sd.insert(0, "nama", nm["nama"].reindex(topik))
    sd.insert(1, "paper_riset_2021_2025", raw["n_paper_riset_2021_2025"].astype(int))
    sd.sort_values("k1", ascending=False).to_csv(OUT / "sdm_per_k.csv", encoding="utf-8-sig")

    lap = ["AMBANG KEKUATAN SDM: dosen dihitung bila punya >= k paper riset di topik (2021-2025)", ""]
    for _, r in hasil.iterrows():
        lap.append(f"k = {r['k']}: 5 besar {r['5_besar']} | irisan {r['irisan_5_besar']}/5 | Spearman vs k=1 "
                   f"{r['spearman_vs_k1']:.3f} | Spearman SDM vs jumlah paper {r['spearman_sdm_vs_jumlah_paper']:.3f}"
                   f" | topik SDM 0: {r['topik_dengan_sdm_0']}")
        lap.append(f"        {r['peringkat_rekomendasi']}")
    lap += ["", "Jumlah dosen per topik (10 teratas menurut k = 1):",
            f"  {'topik':<46} {'paper':>5} " + " ".join(f"{'k' + str(k):>4}" for k in range(1, K_MAKS + 1))]
    for t, r in sd.sort_values("k1", ascending=False).head(10).iterrows():
        lap.append(f"  T{t:<3}{str(r['nama'])[:42]:<43} {r['paper_riset_2021_2025']:>5} "
                   + " ".join(f"{r[f'k{k}']:>4}" for k in range(1, K_MAKS + 1)))
    for t in pantau:
        if t not in sd.sort_values("k1", ascending=False).head(10).index:
            r = sd.loc[t]
            lap.append(f"  T{t:<3}{str(r['nama'])[:42]:<43} {r['paper_riset_2021_2025']:>5} "
                       + " ".join(f"{r[f'k{k}']:>4}" for k in range(1, K_MAKS + 1)))
    teks = "\n".join(lap)
    print("\n" + teks)
    (OUT / "ringkasan.txt").write_text(teks, encoding="utf-8")
    print(f"\nOutput: {OUT.relative_to(tm_mod.BASE_DIR)}")


if __name__ == "__main__":
    main()