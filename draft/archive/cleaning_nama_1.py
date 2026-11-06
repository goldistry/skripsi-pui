import csv
import re

input_file = "data/dosen_petra_filtered.csv"
output_file = "data/dosen_petra_clean_1.csv"

GELAR_DEPAN_LIST = [
    # tambahan
    r"Prof\.\s*Dr\.\s*rer\.\s*nat\.\s*",
    r"PROF\.\s*DR\.RER\.NAT\.\s*",
    r"Prof\.\s*Dr\.\(H\.C\.\)\s*Ir\.\s*",
    r"Prof\.\s*Dr\.Eng\.,?\s*Ir\.\s*",
    r"Prof\.\s*Dr\.Eng\.,?\s*",
    
    # Edge cases khusus
    r"PROF\.,?\s*DR\.?,?\s*",
    r"DR\.,?\s*IR\.\s*",
    r"IR\.\s*DR\.\s*RER\.\s*NAT\.\s*",
    r"Dr\.rer\.nat\.,?\s*(?:Ir\.\s*)?",

    # Assoc/Asst — titik WAJIB di tengah
    r"Assoc\.\s*Prof\.\s*Dr\.\s*Drs\.\s*",
    r"Assoc\.\s*Prof\.\s*Drs\.\s*",
    r"Assoc\.\s*Prof\.\s*Dr\.\s*",
    r"Assoc\.\s*Prof\.\s*",
    r"Asst\.\s*Prof\.\s*Dr\.\s*",
    r"Asst\.\s*Prof\.\s*",

    # UPPERCASE kombinasi
    r"PROF\.\s*DRS\.\s*",
    r"PROF\.\s*DR\.\s*IR\.\s*",
    r"PROF\.\s*DR\.\s*",
    r"PROF\.\s*IR\.\s*",
    r"PROF\.\s*",
    r"IR\.\s*DR\.\s*",
    r"IR\.\s*",
    r"DR\.\s*IR\.\s*",
    r"DR\.\s*DRS\.\s*",
    r"DR\.\s*DRA\.\s*",
    r"DRS\.\s*",
    r"DRA\.\s*",
    r"DR\.\s*",

    # Mixed case kombinasi — titik WAJIB
    r"Prof\.\s*Dr\.\s*\(H\.?C\.?\)\s*Ir\.\s*",
    r"Prof\.\s*Dr\.\s*\(HC\)\s*",
    r"Prof\.\s*Dr\.\s*Ir\.\s*",
    r"Prof\.\s*Dr\.\s*Drs\.\s*",
    r"Prof\.\s*Dr\.\s*",
    r"Prof\.\s*Ir\.\s*",
    r"Prof\.\s*",
    r"Dr\.\s*dr\.\s*",
    r"Dr\.\s*Ir\.\s*",
    r"Dr\.\s*Dra\.\s*",
    r"Dr\.\s*Drs\.\s*",
    r"Dr\.\s*Ing\.\s*",
    r"Dr\.\s*Apt\.\s*",
    r"Dr\.\s*\(Cand\.?\)\s*",
    r"Dr\.,?\s*",
    r"Drs\.\s*",
    r"Dra\.\s*",
    r"drg\.\s*",
    r"dr\.\s*",
    r"Ir\.\s*",
    r"Apt\.\s*",
    r"apt\.\s*",
    r"RR\.\s*",
    r"R\.R\.\s*",
]

# Gelar sarjana yang bisa nempel tanpa koma di akhir nama
GELAR_TANPA_KOMA = [
    r"S\.T\b", r"S\.E\b", r"S\.H\b", r"S\.S\b", r"S\.I\.P\b",
    r"S\.Sn\b", r"S\.SI\b", r"S\.Sos\b", r"S\.SOS\b", r"S\.Pd\b",
    r"S\.Kom\b", r"S\.KOM\b", r"S\.Psi\b", r"S\.TP\b", r"S\.Si\b",
    r"S\.Ked\b", r"S\.TH\b", r"ST\b",
]

def hapus_gelar_depan(nama):
    changed = True
    while changed:
        changed = False
        for pola in GELAR_DEPAN_LIST:
            baru = re.sub(r"^" + pola, "", nama, flags=re.IGNORECASE).strip()
            if baru != nama:
                nama = baru
                changed = True
    return nama

def hapus_gelar_belakang(nama):
    # Potong dari koma pertama yang diikuti gelar
    match = re.search(r",\s*(?:[A-Za-z]{1,5}\.|[A-Z]{2,6})", nama)
    if match:
        nama = nama[:match.start()]
    # Hapus gelar sarjana yang nempel tanpa koma
    for gelar in GELAR_TANPA_KOMA:
        nama = re.sub(r"\s+" + gelar + r"\.?\s*$", "", nama, flags=re.IGNORECASE).strip()
    
    # Hapus gelar pasca yang nempel tanpa koma di akhir 
    nama = re.sub(r"\s+Ph\.?D\.?\s*$", "", nama, flags=re.IGNORECASE).strip()
    nama = re.sub(r"\s+PhD\.?\s*$", "", nama, flags=re.IGNORECASE).strip()
    return nama.strip()

def hapus_titik_di_nama(nama):
    # Dokter dengan titik sebagai pemisah: "Cyntia. M.Kes" -> "Cyntia"
    nama = re.sub(r"\.\s*(?:M|Sp|S)\.[A-Za-z].*$", "", nama)
    return nama.strip()

def hapus_trailing(nama):
    nama = re.sub(r"\s*\(.*?\)\s*", " ", nama)  # hapus kurung
    nama = re.sub(r"[\s.,]+$", "", nama)          # hapus trailing
    return nama.strip()

def bersihkan_nama(nama):
    nama = nama.strip().replace("\xa0", " ")
    nama = hapus_gelar_depan(nama)
    nama = hapus_gelar_belakang(nama)
    nama = hapus_titik_di_nama(nama)
    nama = hapus_trailing(nama)
    nama = " ".join(nama.split())
    return nama

# Proses file
rows = []
with open(input_file, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        nama_asli = row["nama_dosen"]
        nama_bersih = bersihkan_nama(nama_asli)
        if nama_asli != nama_bersih:
            print(f"  {nama_asli!r:60} -> {nama_bersih!r}")
        row["nama_dosen"] = nama_bersih
        rows.append(row)

with open(output_file, "w", newline="", encoding="utf-8") as f:
    fieldnames = ["jurusan", "url_jurusan", "nama_dosen", "posisi"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSelesai! {len(rows)} baris disimpan di {output_file}")