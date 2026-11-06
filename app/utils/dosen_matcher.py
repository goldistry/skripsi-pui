"""
app/utils/dosen_matcher.py

SATU-SATUNYA tempat logika pencocokan nama penulis -> dosen aktif.
Semua script (fetch_openalex, filter_scopus, filter_garuda, verify_openalex, patch)
sebaiknya memakai modul ini, supaya aturannya tidak beda-beda lagi.

Aturan:
  1. Gelar (Prof, Dr, Ir, ...) dan huruf tunggal (inisial) dibuang dulu.
  2. Nama dosen / alias yang >= 2 kata:
       cocok jika >= 2 kata sama (urutan bebas, jadi 'Prabowo Yudha Erik' = 'Yudha Erik Prabowo').
  3. Nama dosen 1 kata (mis. 'Yulia'):
       cocok HANYA jika nama penulis juga cuma berisi kata itu
       ('Yulia', 'Yulia Yulia', 'Y. Yulia', 'Prof. Dr. Andi').
       TAPI nama 1 kata BUKAN bukti cukup: ada dosen kampus lain dengan nama persis sama
       (mis. Meilinda di Univ. Sriwijaya, Tantiana di Unair). Karena itu hasilnya
       ditandai perlu_afiliasi=True, dan script pemanggil WAJIB memastikan
       penulis itu sendiri berafiliasi Petra.
  4. Alias diambil dari dosen_alias.csv (nama publikasi yang sudah dicek manual + sumbernya).
     Dosen.csv (data resmi) tidak diubah.
"""

import re
from pathlib import Path

import pandas as pd

PETRA_AFID = "i114202661"   # OpenAlex institution id
PETRA_ROR = "045e97x26"     # ROR id

TITLES = {
    "prof", "dr", "drs", "dra", "drg", "ir", "ph", "phd", "sc", "msc",
    "mt", "mm", "mba", "apt", "ssi", "msi", "st", "se", "sh", "skom", "mkom",
    "spd", "mpd", "mhum",
}


def name_tokens(nama) -> set:
    """Nama -> himpunan kata (huruf kecil), tanpa gelar & tanpa inisial 1 huruf."""
    if not isinstance(nama, str):
        return set()
    kata = re.sub(r"[^a-zA-Z]+", " ", nama.lower()).split()
    return {k for k in kata if len(k) > 1 and k not in TITLES}


def is_petra_authorship(authorship: dict) -> bool:
    """Untuk objek authorship OpenAlex: apakah penulis INI berafiliasi Petra?"""
    for inst in authorship.get("institutions", []) or []:
        if PETRA_AFID in str(inst.get("id", "")).lower() or PETRA_ROR in str(inst.get("ror", "")).lower():
            return True
    return False


def is_petra_affiliation_text(afiliasi) -> bool:
    """Untuk teks afiliasi (mis. afiliasi_garuda)."""
    a = str(afiliasi or "").lower()
    return "petra" in a or "pcu" in a


class DosenMatcher:
    def __init__(self, dosen_csv, alias_csv=None, verbose=True):
        df = pd.read_csv(dosen_csv)
        df["Nama"] = df["Nama"].astype(str).str.strip()
        df["Unit"] = df["Unit"].astype(str).str.strip() if "Unit" in df.columns else ""
        unit_of = dict(zip(df["Nama"], df["Unit"]))

        self.multi = []    # (tokens, nama_dosen, unit, via)
        self.single = {}   # token -> [(nama_dosen, unit)]
        for nama, unit in zip(df["Nama"], df["Unit"]):
            t = name_tokens(nama)
            if len(t) >= 2:
                self.multi.append((t, nama, unit, "nama_lengkap"))
            elif len(t) == 1:
                self.single.setdefault(next(iter(t)), []).append((nama, unit))

        n_alias = 0
        if alias_csv and Path(alias_csv).exists():
            al = pd.read_csv(alias_csv)
            for nama, alias in zip(al["Nama"].astype(str).str.strip(),
                                   al["alias_publikasi"].astype(str).str.strip()):
                if nama not in unit_of:
                    print(f"[alias] '{nama}' tidak ada di Dosen.csv -> dilewati")
                    continue
                t = name_tokens(alias)
                if len(t) < 2:
                    print(f"[alias] '{alias}' kurang dari 2 kata -> dilewati")
                    continue
                self.multi.append((t, nama, unit_of[nama], "alias"))
                n_alias += 1

        if verbose:
            print(f"[DosenMatcher] {len(self.multi) - n_alias} nama lengkap, "
                  f"{n_alias} alias, {len(self.single)} nama 1 kata")

    def match_author(self, author_name) -> list:
        """Satu nama penulis -> daftar dosen yang cocok.
        Tiap hasil: {nama_dosen, unit, via, perlu_afiliasi}."""
        at = name_tokens(author_name)
        hits = {}
        if len(at) >= 2:
            for dt, nama, unit, via in self.multi:
                if len(dt & at) >= 2:
                    hits[nama] = {"nama_dosen": nama, "unit": unit, "via": via, "perlu_afiliasi": False}
        elif len(at) == 1:
            for nama, unit in self.single.get(next(iter(at)), []):
                hits.setdefault(nama, {"nama_dosen": nama, "unit": unit, "via": "satu_kata",
                                       "perlu_afiliasi": True})
        return list(hits.values())

    def match_authors(self, authors) -> list:
        """Daftar nama penulis (list atau string dipisah ';') -> daftar hasil,
        tiap hasil ditambah 'penulis' (nama penulis yang cocok)."""
        if isinstance(authors, str):
            authors = authors.split(";")
        out = {}
        for a in authors or []:
            a = str(a).strip()
            for h in self.match_author(a):
                prev = out.get(h["nama_dosen"])
                # utamakan hasil yang tidak butuh cek afiliasi
                if prev is None or (prev["perlu_afiliasi"] and not h["perlu_afiliasi"]):
                    out[h["nama_dosen"]] = {**h, "penulis": a}
        return list(out.values())
