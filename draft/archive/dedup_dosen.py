"""
Deduplication Script — Dosen Universitas Kristen Petra
=======================================================
Menggabungkan baris duplikat dari input CSV menjadi satu baris per dosen unik.

LOGIKA MERGE (dua tahap):
  1. Auto-merge via Union-Find:
     - Surname (token terakhir) harus sama
     - Semua token panjang di satu sisi cocok (exact atau via inisial) dengan sisi lain
     - Contoh: "LADY JOANNE TJAHYANA" + "L. JOANNE TJAHYANA" → sama
  2. Manual override:
     - Pasangan yang lolos auto tapi terbukti sama (typo surname, dll.)
     - Contoh: "Jani Rahardho" + "Jani Rahardjo" → sama (typo)

OUTPUT per baris:
  - nama_dosen    : nama terpanjang / terpilih
  - nama_variants : semua varian nama, dipisah " | "
  - jurusan       : semua jurusan unik, dipisah " | "
  - posisi        : semua posisi unik, dipisah " | "
"""

import csv
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

INPUT_CSV  = "../data/dosen/dosen_petra_clean_1.csv"
OUTPUT_CSV = "../data/dosen/dosen_dedup.csv"

# ─────────────────────────────────────────────────────────────────────────────
# MANUAL MERGES — pasangan yang lolos auto-dedup tapi terbukti orang yang sama
# Format: (nama_yang_dipertahankan, nama_yang_dihapus)
# ─────────────────────────────────────────────────────────────────────────────
MANUAL_MERGES = [
    ("Fandi Dwiputra Suprianto",  "FANDI DWIPUTRO SUPRIANTO"),   # typo a→o
    ("Jani Rahardjo",             "Jani Rahardho"),               # typo djo→dho
    ("Julius Sentosa Setiadji",   "JULIUS SENTOSA SETIAJI"),      # typo dji→ji
    ("Sautma Ronni Basana",       "SAUTAMA RONNI BASANA"),        # typo tma→tama
    ("Surya Hermawan",            "SURYA H"),                     # H = inisial Hermawan
    ("Sanny",                     "Sany"),                        # typo
    ("Herry Christian Palit",     "Herri Christian Palit"),       # typo y→i
]


# ─────────────────────────────────────────────────────────────────────────────
# NORMALISASI & MATCHING
# ─────────────────────────────────────────────────────────────────────────────

def normalize_key(name: str) -> str:
    """Lowercase, hapus aksen, titik, koma, spasi ganda."""
    n = unicodedata.normalize("NFD", name)
    n = "".join(c for c in n if unicodedata.category(c) != "Mn")
    n = n.lower().replace(".", "").replace(",", "").strip()
    n = re.sub(r"\s+", " ", n)
    return n


def tokenize(name: str) -> list[str]:
    return normalize_key(name).split()


def expand_initials(tok_list: list[str]) -> set[str]:
    """
    Expand token yang kemungkinan besar adalah inisial gabungan jadi per huruf.
    Hanya expand token <= 2 karakter: "gs" → {"g","s"}, "b" → {"b"}.
    Token 3+ karakter dianggap kata nyata — TIDAK diexpand.
    """
    result = set()
    for t in tok_list:
        if len(t) <= 2:
            result.update(list(t))
        else:
            result.add(t)
    return result


def is_same_person(key_a: str, key_b: str) -> bool:
    """
    True jika key_a dan key_b kemungkinan besar nama orang yang sama.

    Aturan:
    1. Surname (token terakhir) harus sama persis.
    2. Semua token panjang (> 1 char) di tiap sisi harus:
       - Ada persis di sisi lain, ATAU
       - Inisial pertamanya (1 char) ada di sisi lain.
    """
    toks_a = tokenize(key_a)
    toks_b = tokenize(key_b)

    if toks_a[-1] != toks_b[-1]:
        return False

    exp_a = expand_initials(toks_a[:-1])
    exp_b = expand_initials(toks_b[:-1])

    def has_conflict(long_tokens: set[str], other: set[str]) -> bool:
        for t in long_tokens:
            if len(t) <= 1:
                continue
            if t not in other and t[0] not in other:
                return True
        return False

    long_a = {t for t in exp_a if len(t) > 1}
    long_b = {t for t in exp_b if len(t) > 1}

    return not has_conflict(long_a, exp_b) and not has_conflict(long_b, exp_a)


# ─────────────────────────────────────────────────────────────────────────────
# UNION-FIND
# ─────────────────────────────────────────────────────────────────────────────

class UnionFind:
    def __init__(self, keys: list[str]):
        self.parent = {k: k for k in keys}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: str, y: str):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if len(rx) >= len(ry):
            self.parent[ry] = rx
        else:
            self.parent[rx] = ry


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def merge_two_rows(r1: dict, r2: dict, keep_name: str) -> dict:
    """Gabungkan dua baris hasil dedup menjadi satu, pertahankan keep_name."""
    v1 = set(r1["nama_variants"].split(" | "))
    v2 = set(r2["nama_variants"].split(" | "))
    all_variants = (v1 | v2) - {keep_name}
    variants_str = keep_name
    if all_variants:
        variants_str += " | " + " | ".join(sorted(all_variants, key=len, reverse=True))

    j1 = set(r1["jurusan"].split(" | "))
    j2 = set(r2["jurusan"].split(" | "))
    jurusan = " | ".join(sorted(j1 | j2))

    p1 = {p.strip() for p in r1["posisi"].split(" | ") if p.strip()}
    p2 = {p.strip() for p in r2["posisi"].split(" | ") if p.strip()}
    posisi = " | ".join(sorted(p1 | p2))

    return {"nama_dosen": keep_name, "nama_variants": variants_str,
            "jurusan": jurusan, "posisi": posisi}


def find_row(rows: list[dict], name: str) -> tuple[int, dict | None]:
    for i, r in enumerate(rows):
        if r["nama_dosen"] == name:
            return i, r
    return -1, None


def clean_posisi(rows: list[dict]):
    """Hapus string kosong dari kolom posisi."""
    for r in rows:
        parts = [p.strip() for p in r["posisi"].split(" | ") if p.strip()]
        r["posisi"] = " | ".join(sorted(set(parts)))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    Path("output").mkdir(exist_ok=True)

    # ── Baca CSV ──────────────────────────────────────────────────────────────
    with open(INPUT_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Total baris input              : {len(rows)}")

    # ── Exact normalize grouping ──────────────────────────────────────────────
    exact_groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        key = normalize_key(r["nama_dosen"])
        exact_groups[key].append(r)
    print(f"Unique names (exact normalize) : {len(exact_groups)}")

    # ── Auto Union-Find (inisial / casing) ───────────────────────────────────
    keys = list(exact_groups.keys())
    uf = UnionFind(keys)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if is_same_person(keys[i], keys[j]):
                uf.union(keys[i], keys[j])

    final_groups: dict[str, list[dict]] = defaultdict(list)
    for k in keys:
        final_groups[uf.find(k)].extend(exact_groups[k])
    print(f"Setelah auto-dedup             : {len(final_groups)}")

    # ── Build result rows ─────────────────────────────────────────────────────
    fieldnames = ["nama_dosen", "nama_variants", "jurusan", "posisi"]
    results: list[dict] = []

    for root, group in final_groups.items():
        seen_lower: dict[str, str] = {}
        for r in group:
            name = r["nama_dosen"].strip()
            key_lower = name.lower()
            if key_lower not in seen_lower:
                seen_lower[key_lower] = name
            else:
                existing = seen_lower[key_lower]
                existing_allcaps = existing.replace(" ", "").replace(".", "").isupper()
                new_allcaps = name.replace(" ", "").replace(".", "").isupper()
                if existing_allcaps and not new_allcaps:
                    seen_lower[key_lower] = name
                elif not existing_allcaps and new_allcaps:
                    pass
                elif len(name) > len(existing):
                    seen_lower[key_lower] = name

        all_names = list(seen_lower.values())
        nama_utama = max(all_names, key=len)
        nama_variants = (
            " | ".join(sorted(all_names, key=len, reverse=True))
            if len(all_names) > 1 else nama_utama
        )

        jurusans = sorted(set(r["jurusan"].replace("\n", " ").strip() for r in group))
        posisis = sorted(set(r["posisi"].strip() for r in group))

        results.append({
            "nama_dosen":    nama_utama,
            "nama_variants": nama_variants,
            "jurusan":       " | ".join(jurusans),
            "posisi":        " | ".join(posisis),
        })

    # ── Manual merges ─────────────────────────────────────────────────────────
    print(f"\nApply manual merges ({len(MANUAL_MERGES)} pasangan):")
    for keep_name, remove_name in MANUAL_MERGES:
        i1, r1 = find_row(results, keep_name)
        i2, r2 = find_row(results, remove_name)
        if r1 is None or r2 is None:
            missing = keep_name if r1 is None else remove_name
            print(f"  [SKIP] Tidak ditemukan: '{missing}' (mungkin sudah di-merge auto)")
            continue
        results[i1] = merge_two_rows(r1, r2, keep_name)
        results.pop(i2)
        print(f"  [OK]   {remove_name}  →  {keep_name}")

    # ── Cleanup & sort ────────────────────────────────────────────────────────
    clean_posisi(results)
    results.sort(key=lambda x: x["nama_dosen"].lower())

    print(f"\nUnique dosen final             : {len(results)}")
    print(f"Baris yang digabung            : {len(rows) - len(results)}")

    # ── Tulis output ──────────────────────────────────────────────────────────
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nOutput disimpan ke: {OUTPUT_CSV}")

    # ── Preview ───────────────────────────────────────────────────────────────
    print("\n=== Preview 5 baris pertama ===")
    for r in results[:5]:
        print(f"  Nama     : {r['nama_dosen']}")
        print(f"  Variants : {r['nama_variants']}")
        print(f"  Jurusan  : {r['jurusan']}")
        print(f"  Posisi   : {r['posisi']}")
        print()


if __name__ == "__main__":
    main()