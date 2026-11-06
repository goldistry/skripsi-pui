import csv

input_file = "data/dosen_petra_2.csv"
output_file = "data/dosen_petra_filtered.csv"  

EXCLUDE_POSISI = [
    "staff administrasi",
    "adjunct lecturer",
    "adjunct professor"
]

existing = []
excluded = []

with open(input_file, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        # Ganti \xa0 (non-breaking space) dengan spasi biasa, lalu strip dan lowercase
        posisi_lower = row["posisi"].replace("\xa0", " ").strip().lower()
        if any(excl in posisi_lower for excl in EXCLUDE_POSISI):
            excluded.append(row)
        else:
            existing.append(row)

with open(output_file, "w", newline="", encoding="utf-8") as f:
    fieldnames = ["jurusan", "url_jurusan", "nama_dosen", "posisi"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(existing)

print(f"Total sebelum filter : {len(existing) + len(excluded)}")
print(f"Total dihapus        : {len(excluded)}")
print(f"Total setelah filter : {len(existing)}")
print(f"\nYang dihapus:")
for row in excluded:
    print(f"  [{row['posisi']}] {row['nama_dosen']} - {row['jurusan']}")