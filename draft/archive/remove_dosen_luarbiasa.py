import csv
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
input_file = os.path.join(base_dir, '..', '..', 'data', 'dosen_petra_clean_1.csv')
output_file = os.path.join(base_dir, '..', '..', 'data', 'dosen_petra_clean_1.csv')

rows = []
excluded = []

with open(input_file, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        posisi = row["posisi"].replace("\xa0", " ").strip().lower()
        if "dosen luar biasa" in posisi:
            excluded.append(row)
        else:
            rows.append(row)

print(f"Total dihapus : {len(excluded)}")
for row in excluded:
    print(f"  [{row['posisi']}] {row['nama_dosen']} - {row['jurusan']}")

simpan = input("\nSimpan? (y/n): ").strip().lower()
if simpan == "y":
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["jurusan", "url_jurusan", "nama_dosen", "posisi"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Tersimpan, sisa {len(rows)} baris")
else:
    print("Tidak disimpan.")