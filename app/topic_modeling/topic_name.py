"""
app/topic_modeling/topic_name.py   v1.2.1 (11 Nov 2026: prompt v3.1 - deskripsi akademik formal berbahasa Inggris 60-90 kata
                                   + bidang ilmu; argumen embedding= untuk dua model; v1.1 9 Nov 2026: prompt v2)
(sefolder dengan topic_modeling.py dan llm_eval.py; jalankan SETELAH  python topic_modeling.py [model=...])

Usulan NAMA dan DESKRIPSI topik oleh Gemini, lalu diverifikasi peneliti. Kata kunci c-TF-IDF tetap label resmi untuk
evaluasi; nama & deskripsi untuk dibaca orang (profil topik, Recommendation Card) dan sebagai teks pembanding
(uji sensitivitas keunikan/prioritas nasional; skor utama tetap memakai centroid).

v1.2 (saran pembimbing 11 Nov 2026): deskripsi tidak sekadar merangkum judul, tetapi memakai istilah akademik formal
yang lazim di bidangnya, dalam bahasa Inggris (deskripsi_en), + nama bidang/subbidang ilmu baku (bidang_ilmu_en).
Deskripsi dilarang menyebut kebijakan, prioritas nasional, manfaat, atau rekomendasi -> tidak 'mengarahkan' teks
ke dokumen pembanding (PUI, prioritas nasional).

Per topik, Gemini menerima: kata kunci (rapi + mentah), 3 prodi penulis teratas, 3 judul paling khas (terdekat ke
pusat topik) dan sampai N_JUDUL_ACAK judul anggota yang diambil acak (anggota inti: klaster + outlier yang ditempel;
PkM dan paper tanpa abstrak tidak ikut sampel).

Jalankan:  python topic_name.py                         (embedding utama = e5q, folder data/topik/)
           python topic_name.py embedding=specter2      (folder data/topik/final_specter2/)
           python topic_name.py model=<nama-gemini>      (model Gemini lain)
Output: <folder topik>/nama_topik.xlsx (+ .csv)
  Kolom usulan AI: nama_usulan_id, nama_usulan_en, deskripsi_usulan (ID), deskripsi_en, bidang_ilmu_en,
                   campuran_usulan, fokus_usulan, judul_menyimpang
  Kolom PENELITI (isi di .xlsx): nama_final, campuran_final (ya/tidak), catatan_peneliti
  Kolom bantu: jumlah_menyimpang, perlu_dicek (ya = usulan campuran ATAU >= BATAS_MENYIMPANG judul menyimpang).
  Dijalankan ulang: topik yang sudah punya usulan dengan VERSI_PROMPT yang sama dilewati; usulan versi lama dibuat
  ulang (file lama disalin ke <folder topik>/_arsip/); kolom peneliti tidak pernah ditimpa.
  File nama dari embedding/hasil final LAIN (mis. sisa SPECTER2 euclidean di data/topik/) otomatis diarsipkan.
"""

import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import nilai_ai as ai
except ImportError:                     # nama lokal file penilai AI
    import llm_eval as ai
import topic_modeling as tm_mod         # dir_hasil(), MODEL_UTAMA (folder output per embedding)

MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING = tm_mod.MODEL_UTAMA          # diganti lewat argumen embedding=...
N_JUDUL_ACAK = 15
SEED = 42
JALUR_INTI = {"klaster", "outlier->terdekat"}
VERSI_PROMPT = "v3.1-2026-11-11"   # v3.1: panjang deskripsi_en disamakan dgn profil PUI
BATAS_MENYIMPANG = 3                     # >= sekian judul menyimpang (dari ~18 judul) -> perlu_dicek
KOLOM_PENELITI = ["nama_final", "campuran_final", "catatan_peneliti"]
KOLOM_USULAN = ["nama_usulan_id", "nama_usulan_en", "deskripsi_usulan", "deskripsi_en", "bidang_ilmu_en",
                "campuran_usulan", "fokus_usulan", "judul_menyimpang", "jumlah_menyimpang", "perlu_dicek",
                "versi_prompt"]

DIR_TOPIK = F_INFO = F_DOK = F_OUT = None   # diisi atur_folder()


def atur_folder(emb: str):
    global DIR_TOPIK, F_INFO, F_DOK, F_OUT
    if emb not in tm_mod.KONFIG_MODEL:
        raise SystemExit(f"embedding={emb} tidak dikenal (pilihan: {', '.join(tm_mod.KONFIG_MODEL)})")
    DIR_TOPIK = tm_mod.dir_hasil(emb)
    F_INFO = DIR_TOPIK / "topik_info.csv"
    F_DOK = DIR_TOPIK / "dokumen_topik.csv"
    F_OUT = DIR_TOPIK / "nama_topik"


PROMPT = """Kamu membantu memberi nama dan deskripsi topik riset hasil pengelompokan otomatis publikasi dosen sebuah
universitas di Indonesia. Untuk SATU topik kamu menerima: kata kunci (kata paling khas topik), program studi penulis
terbanyak, judul paling khas (paling dekat ke pusat topik), dan sampel acak judul anggota (gambaran isi topik yang
SEBENARNYA). Dasarkan jawaban terutama pada JUDUL; kata kunci hanya petunjuk. Kerjakan empat hal ini secara TERPISAH:

A. NAMA
- nama_id: nama topik singkat berbahasa Indonesia (2-6 kata) yang menggambarkan fokus bersama sebagian besar judul.
  Gunakan istilah bidang yang lazim. Kata "dan" BOLEH dipakai kalau memang wajar untuk satu bidang; memakai "dan"
  TIDAK berarti topiknya campuran. Jangan memakai nama program studi saja, nama tempat, merek, atau perusahaan.
- nama_en: nama topik dalam bahasa Inggris memakai istilah akademik baku (seperti judul subbidang di jurnal atau
  klasifikasi bidang ilmu), bukan terjemahan harfiah nama_id.
- deskripsi: satu kalimat berbahasa Indonesia (maksimal 25 kata) tentang apa yang diteliti.

B. DESKRIPSI AKADEMIK (bahasa Inggris)
- deskripsi_en: 3-4 kalimat berbahasa Inggris (60-90 kata) yang mendefinisikan topik ini sebagai BIDANG KAJIAN
  dengan terminologi akademik formal yang lazim di disiplinnya (nama konsep, teori, metode, atau objek kajian baku).
  JANGAN merangkum atau menyebut judul satu per satu, JANGAN menulis "this topic contains papers about", JANGAN menyebut
  nama tempat, institusi, merek, atau orang. Tulis seperti pernyataan ruang lingkup bidang riset: objek kajian,
  pendekatan/metode yang umum, dan konteks penerapannya, sejauh tercermin dari judul. JANGAN menyebut kebijakan,
  prioritas nasional, manfaat, urgensi, atau rekomendasi; jelaskan bidang ilmunya saja.
- bidang_ilmu_en: nama bidang dan subbidang ilmu baku dalam bahasa Inggris, format "Bidang > Subbidang"
  (mis. "Business and Management > Marketing", "Engineering > Structural Engineering").

C. JUDUL MENYIMPANG
- judul_menyimpang: judul dari sampel yang jelas tidak sesuai dengan fokus topik (salin persis). Kosong kalau tidak ada.
  Judul menyimpang adalah paper yang "nyasar" satu per satu; adanya beberapa judul menyimpang BUKAN berarti campuran.

D. CAMPURAN (dinilai terpisah dari nama)
- campuran: true HANYA kalau judul-judulnya membentuk dua kelompok atau lebih yang berasal dari BIDANG ILMU/DISIPLIN
  berbeda, dan setiap kelompok cukup besar (kira-kira seperempat judul atau lebih). Selain itu false.
  - Topik luas tetapi satu bidang ilmu = false. Contoh false: "irigasi dan drainase" (teknik sumber daya air),
    "pemasaran digital dan loyalitas merek" (pemasaran), "kekuatan baja dan sambungan las" (rekayasa struktur).
  - Contoh true: "keamanan siber" + "gizi anak"; "akuntansi pajak" + "robotika".
  - Satu sampai beberapa judul menyimpang saja = false (cukup dicatat di judul_menyimpang).
- fokus: kalau campuran = true, nama tiap kelompok bidang (2-3 nama). Kalau false, isi dengan satu nama bidang ilmu
  yang menaungi topik (mis. "pemasaran", "rekayasa struktur").
  Kalau campuran = true, deskripsi_en tetap menjelaskan semua kelompok secara singkat.

Balas HANYA JSON:
{"nama_id": "...", "nama_en": "...", "deskripsi": "...", "deskripsi_en": "...", "bidang_ilmu_en": "...",
 "judul_menyimpang": [], "campuran": false, "fokus": ["..."]}"""


def baca_tabel(f: Path) -> pd.DataFrame:
    if f.suffix == ".xlsx":
        return pd.read_excel(f, dtype=str).fillna("")
    return pd.read_csv(f, dtype=str, keep_default_na=False)


def siapkan() -> pd.DataFrame:
    for f in (F_INFO, F_DOK):
        if not f.exists():
            raise SystemExit(f"{f} belum ada -> jalankan python topic_modeling.py model={EMBEDDING} dulu.")
    info = pd.read_csv(F_INFO, dtype=str, keep_default_na=False)
    info = info[info["topik"] != "-1"].copy()
    dok = pd.read_csv(F_DOK, dtype=str, keep_default_na=False)
    rows = []
    for _, r in info.iterrows():
        t = r["topik"]
        ang = dok[(dok["topik"] == t) & dok["topik_via"].isin(JALUR_INTI)]
        prodi = ang["prodi"].str.split(r"[;|]").explode().str.strip() if "prodi" in ang.columns else pd.Series()
        prodi = prodi[prodi != ""].value_counts().head(3)
        khas = [x.strip() for x in r.get("contoh_judul", "").split("|") if x.strip()]
        sisa = ang[~ang["title_en"].isin(khas)]
        n = min(N_JUDUL_ACAK, len(sisa))
        acak = sisa.sample(n=n, random_state=SEED + int(t))["title_en"].tolist() if n else []
        rows.append({"topik": int(t), "jumlah_total": int(r.get("jumlah_total", 0) or 0), "jumlah_inti": len(ang),
                     "prodi_teratas": ", ".join(f"{p} ({c})" for p, c in prodi.items()),
                     "kata_kunci": r["kata_kunci"], "kata_kunci_mentah": r.get("kata_ctfidf_mentah", ""),
                     "judul_khas": " | ".join(khas), "judul_acak": " | ".join(acak)})
    return pd.DataFrame(rows).sort_values("topik").reset_index(drop=True)


def teks(r) -> str:
    def daftar(s):
        return "\n".join(f"  - {x.strip()}" for x in str(s).split("|") if x.strip()) or "  (tidak ada)"
    return (f"kata_kunci: {r['kata_kunci']}\n"
            f"prodi_teratas: {r['prodi_teratas']}\n"
            f"judul_khas:\n{daftar(r['judul_khas'])}\n"
            f"judul_acak:\n{daftar(r['judul_acak'])}")


def urai(s):
    if not s:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    try:
        d = json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except ValueError:
            return None
    if isinstance(d, list) and d:
        d = d[0]
    if not isinstance(d, dict) or not str(d.get("nama_id", "")).strip() or not str(d.get("deskripsi_en", "")).strip():
        return None

    def daftar(x):
        return x if isinstance(x, list) else [x] if x else []
    return {"nama_usulan_id": str(d.get("nama_id", "")).strip(), "nama_usulan_en": str(d.get("nama_en", "")).strip(),
            "deskripsi_usulan": str(d.get("deskripsi", "")).strip(),
            "deskripsi_en": re.sub(r"\s+", " ", str(d.get("deskripsi_en", ""))).strip(),
            "bidang_ilmu_en": str(d.get("bidang_ilmu_en", "")).strip(),
            "campuran_usulan": "ya" if str(d.get("campuran", "")).strip().lower() in ("true", "ya", "yes", "1") else
            "tidak",
            "fokus_usulan": "; ".join(str(x).strip() for x in daftar(d.get("fokus"))),
            "judul_menyimpang": " | ".join(str(x).strip() for x in daftar(d.get("judul_menyimpang")) if str(x).strip()),
            "jumlah_menyimpang": str(len([x for x in daftar(d.get("judul_menyimpang")) if str(x).strip()]))}


def sidik(df: pd.DataFrame) -> str:
    return hashlib.md5(pd.util.hash_pandas_object(df[["topik", "jumlah_inti", "judul_khas"]], index=False)
                       .values.tobytes()).hexdigest()[:12]


def arsipkan(lama: pd.DataFrame, alasan: str) -> Path:
    tujuan = DIR_TOPIK / "_arsip" / f"nama_topik_{datetime.now():%Y%m%d_%H%M%S}.csv"
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    lama.to_csv(tujuan, index=False, encoding="utf-8-sig")
    print(f"[arsip] {alasan} -> disalin ke {tujuan}")
    return tujuan


def muat_lama(baru: pd.DataFrame) -> pd.DataFrame:
    """Gabungkan dengan hasil sebelumnya (usulan AI + isian peneliti), dibaca dari .xlsx kalau ada."""
    lama, f_lama = None, None
    for f in (F_OUT.with_suffix(".xlsx"), F_OUT.with_suffix(".csv")):
        if f.exists():
            lama, f_lama = baca_tabel(f), f
            break
    for k in KOLOM_USULAN + KOLOM_PENELITI:
        baru[k] = ""
    baru["embedding"] = EMBEDDING
    if lama is None:
        return baru
    if lama.get("embedding", pd.Series([""])).astype(str).iloc[0] != EMBEDDING:
        # file nama dari hasil final model lain (mis. SPECTER2 euclidean lama yang tertinggal di data/topik/)
        arsipkan(lama, f"{f_lama.name} berasal dari hasil final lain (bukan {EMBEDDING}); mulai baru")
        for f in (F_OUT.with_suffix(".xlsx"), F_OUT.with_suffix(".csv")):
            f.unlink(missing_ok=True)
        return baru
    lama["topik"] = lama["topik"].astype(int)
    cocok = lama.set_index("topik")
    beda = [t for t in baru["topik"] if t in cocok.index and str(cocok.at[t, "judul_khas"]) != baru.loc[
        baru["topik"] == t, "judul_khas"].iloc[0]]
    if beda:
        tujuan = arsipkan(lama, "topik berubah sejak nama dibuat")
        raise SystemExit(f"Topik berubah sejak nama dibuat (topik {beda[:5]} ...); model final dijalankan ulang? "
                         f"Hasil lama ada di {tujuan}. Hapus/pindahkan {F_OUT}.xlsx/.csv lalu jalankan lagi.")
    for k in KOLOM_USULAN + KOLOM_PENELITI:
        if k in cocok.columns:
            baru[k] = baru["topik"].map(cocok[k]).fillna("")
    usang = baru["versi_prompt"].astype(str) != VERSI_PROMPT
    if (usang & (baru["nama_usulan_id"].astype(str).str.strip() != "")).any():
        arsipkan(lama, "usulan versi prompt lama dibuat ulang (kolom peneliti tetap)")
    for k in KOLOM_USULAN:
        baru.loc[usang, k] = ""
    return baru


def simpan(df: pd.DataFrame):
    kol = (["topik", "jumlah_total", "jumlah_inti", "perlu_dicek", "nama_usulan_id", "nama_usulan_en",
            "deskripsi_usulan", "deskripsi_en", "bidang_ilmu_en", "campuran_usulan", "fokus_usulan",
            "jumlah_menyimpang", "judul_menyimpang"]
           + KOLOM_PENELITI +
           ["prodi_teratas", "kata_kunci", "kata_kunci_mentah", "judul_khas", "judul_acak", "versi_prompt",
            "embedding"])
    out = df[kol]
    out.to_csv(F_OUT.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    try:
        from openpyxl.styles import Alignment
        with pd.ExcelWriter(F_OUT.with_suffix(".xlsx"), engine="openpyxl") as w:
            out.to_excel(w, index=False, sheet_name="nama_topik")
            ws = w.sheets["nama_topik"]
            lebar = {"nama_usulan_id": 30, "nama_usulan_en": 30, "deskripsi_usulan": 45, "deskripsi_en": 60,
                     "bidang_ilmu_en": 30, "fokus_usulan": 30, "judul_menyimpang": 40, "nama_final": 30,
                     "catatan_peneliti": 30, "prodi_teratas": 35, "kata_kunci": 40, "kata_kunci_mentah": 40,
                     "judul_khas": 60, "judul_acak": 80}
            for j, k in enumerate(out.columns, start=1):
                ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = lebar.get(k, 12)
                for i in range(2, len(out) + 2):
                    ws.cell(row=i, column=j).alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = "F2"
    except ImportError:
        print("[i] openpyxl tidak ada -> hanya .csv")


def main():
    global MODEL_NAME, EMBEDDING
    for x in sys.argv[1:]:
        if x.startswith("model="):
            MODEL_NAME = x[len("model="):].strip()
        elif x.startswith("embedding="):
            EMBEDDING = x[len("embedding="):].strip()
        else:
            raise SystemExit(f"Argumen tidak dikenal: {x} (pakai: [embedding=e5q|specter2] [model=<nama-gemini>])")
    atur_folder(EMBEDDING)
    ai.SYSTEM_PROMPT = PROMPT
    ai.MODEL_NAME = MODEL_NAME
    ai.MAKS_SIBUK = max(getattr(ai, "MAKS_SIBUK", 4), 8)     # lebih sabar terhadap 503
    df = muat_lama(siapkan())
    todo = df.index[df["nama_usulan_id"].astype(str).str.strip() == ""].tolist()
    print(f"Embedding: {EMBEDDING} ({DIR_TOPIK}) | topik: {len(df)} | belum diberi usulan: {len(todo)} | "
          f"Gemini {MODEL_NAME} | prompt {VERSI_PROMPT}")
    berhenti = None
    if todo:
        pool = ai.KeyPool()
        try:
            for n, i in enumerate(todo, 1):
                hasil = None
                for _ in range(2):
                    hasil = urai(ai.panggil_gemini(pool, teks(df.loc[i])))
                    if hasil:
                        break
                if hasil:
                    hasil["perlu_dicek"] = "ya" if (hasil["campuran_usulan"] == "ya"
                                                    or int(hasil["jumlah_menyimpang"]) >= BATAS_MENYIMPANG) else ""
                    hasil["versi_prompt"] = VERSI_PROMPT
                    for k, v in hasil.items():
                        df.at[i, k] = v
                    print(f"[{n}/{len(todo)}] T{df.at[i, 'topik']:>2} -> {hasil['nama_usulan_en']} | "
                          f"{hasil['bidang_ilmu_en']}" + ("  [CAMPURAN]" if hasil["campuran_usulan"] == "ya" else ""))
                else:
                    print(f"[{n}/{len(todo)}] T{df.at[i, 'topik']:>2} -> gagal (jalankan ulang nanti)")
                if n % 10 == 0:
                    simpan(df)
                time.sleep(ai.SLEEP_BETWEEN_CALLS)
        except (ai.SemuaKeyHabis, ai.ServerSibuk) as e:
            berhenti = f"{type(e).__name__}: {str(e)[:150]}"
        except KeyboardInterrupt:
            berhenti = "dihentikan manual (Ctrl+C)"
    simpan(df)
    camp = df[df["campuran_usulan"] == "ya"]
    cek = df[df["perlu_dicek"] == "ya"]
    sisa = int((df["nama_usulan_id"].astype(str).str.strip() == "").sum())
    print(f"\nTersimpan: {F_OUT}.xlsx (+ .csv) | belum ada usulan: {sisa}")
    if berhenti:
        print(f"[STOP] {berhenti}. Progres aman; jalankan ulang perintah yang sama untuk melanjutkan.")
    print(f"Usulan campuran: {len(camp)} topik" + (": " + ", ".join(f"T{t}" for t in camp['topik']) if len(camp) else ""))
    print(f"Perlu dicek teliti (campuran atau >= {BATAS_MENYIMPANG} judul menyimpang): {len(cek)} topik"
          + (": " + ", ".join(f"T{t}" for t in cek['topik']) if len(cek) else ""))
    print("Berikutnya: buka nama_topik.xlsx. Topik perlu_dicek = ya: baca judul_khas & judul_acak, isi nama_final,\n"
          "campuran_final, catatan_peneliti. Cek juga deskripsi_en: istilah formal, tidak menyebut judul/tempat.")


if __name__ == "__main__":
    np.random.seed(SEED)
    main()