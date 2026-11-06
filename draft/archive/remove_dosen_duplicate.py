import csv
from rapidfuzz import fuzz, process
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
input_file = os.path.join(base_dir, '..', '..', 'data', 'dosen_unique.csv')
output_file = os.path.join(base_dir, '..', '..', 'data', 'dosen_unique.csv')

dosen_list = []
with open(input_file, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        dosen_list.append(row)

def normalize(nama):
    nama = nama.strip().lower()
    nama = " ".join(nama.split())
    return nama

def gabung_jurusan(d, jurusan_baru):
    jurusan_lama = d["jurusan"]
    if jurusan_baru not in jurusan_lama.split("|"):
        d["jurusan"] = jurusan_lama + "|" + jurusan_baru

def handle_duplikat_konfirmasi(nama, dosen, matched_name, matched_norm, seen, seen_original, unique_dosen, label=""):
    """
    Tampilkan konfirmasi duplikat, tanya y/n, kalau y tanya pilih nama.
    Return True kalau user konfirmasi duplikat (skip entry baru).
    """
    jurusan_matched = next((d['jurusan'] for d in unique_dosen if d['nama_dosen'] == matched_name), '')
    print(f"\n[{label}] Kemungkinan duplikat:")
    print(f"    [1] '{matched_name}' (jurusan: {jurusan_matched})")
    print(f"    [2] '{nama}' (jurusan: {dosen['jurusan']})")

    jawab = input("    Duplikat? (y/n): ").strip().lower()
    if jawab == "y":
        pilih = input("    Pakai nama yang mana? (1/2): ").strip()
        for d in unique_dosen:
            if d["nama_dosen"] == matched_name:
                gabung_jurusan(d, dosen["jurusan"])
                if pilih == "2":
                    d["nama_dosen"] = nama
                    idx = seen.index(matched_norm)
                    seen_original[idx] = nama
                    seen[idx] = normalize(nama)
                    print(f"    -> Nama diganti ke '{nama}', jurusan digabung")
                else:
                    print(f"    -> Nama tetap '{matched_name}', jurusan digabung")
                break
        return True  # duplikat, skip
    else:
        print(f"    -> Disimpan sebagai entri baru")
        return False  # bukan duplikat, tambah

unique_dosen = []
seen = []
seen_original = []

AUTO_THRESHOLD    = 100
CONFIRM_THRESHOLD = 85

for dosen in dosen_list:
    nama = dosen["nama_dosen"].strip()
    nama_norm = normalize(nama)

    if not nama_norm:
        continue

    if not seen:
        seen.append(nama_norm)
        seen_original.append(nama)
        unique_dosen.append(dosen)
        continue

    match = process.extractOne(nama_norm, seen, scorer=fuzz.token_sort_ratio)
    score = match[1] if match else 0
    matched_norm = match[0] if match else ""
    matched_name = seen_original[seen.index(matched_norm)] if match else ""

    # ── AUTO DUPLIKAT (score 100) ──
    if score >= AUTO_THRESHOLD:
        print(f"[AUTO DUPLIKAT] '{nama}' == '{matched_name}'")
        for d in unique_dosen:
            if d["nama_dosen"] == matched_name:
                gabung_jurusan(d, dosen["jurusan"])
                break
        continue

    # ── FUZZY MIRIP (score 85-99) ──
    elif score >= CONFIRM_THRESHOLD:
        is_dup = handle_duplikat_konfirmasi(
            nama, dosen, matched_name, matched_norm,
            seen, seen_original, unique_dosen,
            label=f"FUZZY {score:.0f}"
        )
        if is_dup:
            continue

    else:
        # ── NAMA DEPAN SAMA (di luar fuzzy threshold) ──
        nama_depan = nama_norm.split()[0] if nama_norm else ""
        for i, s in enumerate(seen):
            first = s.split()[0] if s else ""
            if first == nama_depan:
                candidate_name = seen_original[i]
                candidate_norm = s
                is_dup = handle_duplikat_konfirmasi(
                    nama, dosen, candidate_name, candidate_norm,
                    seen, seen_original, unique_dosen,
                    label="NAMA DEPAN SAMA"
                )
                if is_dup:
                    break
        else:
            # Tidak ada nama depan sama, langsung masuk
            seen.append(nama_norm)
            seen_original.append(nama)
            unique_dosen.append(dosen)
            continue

        if is_dup:
            continue

    seen.append(nama_norm)
    seen_original.append(nama)
    unique_dosen.append(dosen)

print(f"\nSebelum : {len(dosen_list)}")
print(f"Sesudah  : {len(unique_dosen)}")
print(f"Dihapus  : {len(dosen_list) - len(unique_dosen)}")

simpan = input("\nSimpan ke CSV? (y/n): ").strip().lower()
if simpan == "y":
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["jurusan", "url_jurusan", "nama_dosen", "posisi"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(unique_dosen)
    print(f"Tersimpan di {output_file}")
else:
    print("Tidak disimpan.")