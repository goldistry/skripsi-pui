"""
tambah_skenario_mutu.py   (18 Nov 2026)
Menambah dua skenario sensitivitas mutu publikasi ke app/criteria/score_topics.py (v1.5 -> v1.6):
  - "Mutu = rata-rata KUM per paper"  : kolom KUM diganti rata-rata angka kredit per paper, bobot tetap 0,113
  - "Mutu = porsi paper Q1-Q2"        : kolom KUM diganti porsi paper Scopus Q1-Q2, bobot tetap 0,113
Kedua skenario ditambahkan SETELAH validasi pakar dan dilaporkan terbuka (seperti skenario 'termasuk 2026').
Juga menambah kolom porsi_q1q2 dan kum_per_paper di skor_topik.csv, dan pemeriksaan porsi_q1q2 terhadap
mutu_publikasi_per_topik.csv (harus selisih <= 0,06 poin karena pembulatan 1 desimal di file itu).

Pakai (dari folder yang sama dengan skrip ini atau beri path):
    python tambah_skenario_mutu.py app/criteria/score_topics.py
Skrip membuat cadangan score_topics.py.bak_v1_5 dan berhenti tanpa mengubah apa pun bila ada bagian yang tidak cocok.
"""
import sys
from pathlib import Path

EDIT = []  # (nama, lama, baru)

EDIT.append(("versi",
 "app/criteria/score_topics.py   v1.5 (12 Nov 2026: SDM utama >= 1 paper atas arahan pembimbing, >= 2 paper jadi sensitivitas)",
 "app/criteria/score_topics.py   v1.6 (18 Nov 2026: + 2 skenario mutu publikasi setelah validasi pakar)\n"
 "                               v1.5 (12 Nov 2026: SDM utama >= 1 paper atas arahan pembimbing, >= 2 paper jadi sensitivitas)"))

EDIT.append(("docstring",
 "sitasi diganti h-index topik | h-index ditambahkan (bobot sitasi dibagi dua).",
 "sitasi diganti h-index topik | h-index ditambahkan (bobot sitasi dibagi dua) |\n"
 "  mutu = rata-rata KUM per paper | mutu = porsi paper Scopus Q1-Q2 (dua skenario terakhir ditambahkan 18 Nov 2026\n"
 "  SETELAH validasi pakar; bobot KUM tetap 0,113, hanya definisi ukurannya yang diganti)."))

EDIT.append(("porsi_q1q2 dihitung",
 '    out["rata_tahun_terbit"] = r.groupby("t")["tahun"].apply(lambda x: x.astype(int).mean())\n',
 '    out["rata_tahun_terbit"] = r.groupby("t")["tahun"].apply(lambda x: x.astype(int).mean())\n'
 '    # porsi paper riset 2021-2025 di jurnal Scopus Q1/Q2 (persen); dipakai untuk skenario mutu (18 Nov 2026)\n'
 '    q12 = r["scopus_tier_akhir"].str.strip().isin(["Q1", "Q2"])\n'
 '    out["porsi_q1q2"] = 100 * q12.groupby(r["t"]).sum() / r.groupby("t").size()\n'))

EDIT.append(("porsi_q1q2 isi kosong",
 '    out["h_index"] = out["h_index"].fillna(0)\n',
 '    out["h_index"] = out["h_index"].fillna(0)\n'
 '    out["porsi_q1q2"] = out["porsi_q1q2"].fillna(0)\n'))

EDIT.append(("fungsi cek_mutu",
 "def jalankan(model: str):\n",
 'def cek_mutu(raw: pd.DataFrame):\n'
 '    """Porsi Q1-Q2 di sini harus sama dengan mutu_publikasi_per_topik.csv (angka di Tabel 4.11), selisih <= 0,06."""\n'
 '    hit = [p for p in BASE.rglob("mutu_publikasi_per_topik.csv") if "_arsip" not in p.parts]\n'
 '    if len(hit) != 1:\n'
 '        print(f"[i] pemeriksaan porsi Q1-Q2 dilewati (ditemukan {len(hit)} file mutu_publikasi_per_topik.csv)")\n'
 '        return\n'
 '    m = baca_csv(hit[0])\n'
 '    m.index = m["topik"].astype(float).astype(int)\n'
 '    ref = pd.to_numeric(m["pct_q1q2"], errors="coerce").reindex(raw.index)\n'
 '    selisih = (raw["porsi_q1q2"] - ref).abs().max()\n'
 '    print(f"Pemeriksaan porsi Q1-Q2 vs {hit[0].name}: selisih maksimum {selisih:.3f} poin"\n'
 '          + ("" if selisih <= 0.06 else "  [!] terlalu besar -> definisi Q1-Q2 berbeda, cek sebelum dipakai"))\n'
 '\n\n'
 "def jalankan(model: str):\n"))

EDIT.append(("kolom skenario",
 "    raw = raw.join(kriteria_tren(riset, topik)).join(kriteria_embedding(d, model, topik))\n",
 "    raw = raw.join(kriteria_tren(riset, topik)).join(kriteria_embedding(d, model, topik))\n"
 "    # skenario mutu publikasi (ditambahkan 18 Nov 2026 SETELAH validasi pakar; dilaporkan terbuka):\n"
 "    # KUM per paper = jumlah KUM / jumlah paper (pembagi 5 tahun tidak memengaruhi peringkat)\n"
 '    n_p = raw["n_paper_riset_2021_2025"].where(raw["n_paper_riset_2021_2025"] > 0)\n'
 '    raw["kum_per_paper"] = raw["kum"] / n_p\n'
 '    raw["kum_per_paper"] = raw["kum_per_paper"].fillna(raw["kum_per_paper"].median())\n'
 "    cek_mutu(raw)\n"))

EDIT.append(("varian",
 '                                                             tambah=[("h_index", w["sitasi"] / 2)]),\n    }\n',
 '                                                             tambah=[("h_index", w["sitasi"] / 2)]),\n'
 '        # ditambahkan 18 Nov 2026 SETELAH validasi pakar (pakar: mutu publikasi seharusnya kriteria wajib);\n'
 '        # bobot KUM tetap 0,113, hanya definisi ukurannya yang diganti\n'
 '        "Mutu = rata-rata KUM per paper": dict(kolom={"kum": "kum_per_paper"}),\n'
 '        "Mutu = porsi paper Q1-Q2": dict(kolom={"kum": "porsi_q1q2"}),\n'
 '    }\n'))


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Pakai: python tambah_skenario_mutu.py <path score_topics.py>")
    p = Path(sys.argv[1])
    mentah = p.read_bytes()
    crlf = b"\r\n" in mentah
    teks = mentah.decode("utf-8").replace("\r\n", "\n")
    if "kum_per_paper" in teks:
        raise SystemExit("Sudah ditambahkan sebelumnya (kum_per_paper ada). Tidak ada yang diubah.")
    for nama, lama, _ in EDIT:
        n = teks.count(lama)
        if n != 1:
            raise SystemExit(f"Bagian '{nama}' ditemukan {n}x (harus 1x). Tidak ada yang diubah; kirim ke Claude.")
    for _, lama, baru in EDIT:
        teks = teks.replace(lama, baru)
    cad = p.with_name(p.name + ".bak_v1_5")
    cad.write_bytes(mentah)
    p.write_bytes((teks.replace("\n", "\r\n") if crlf else teks).encode("utf-8"))
    print(f"Selesai. {len(EDIT)} bagian diubah; cadangan: {cad}")


if __name__ == "__main__":
    main()