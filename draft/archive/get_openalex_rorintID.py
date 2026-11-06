import requests

def cari_ror_id(nama_institusi: str) -> str | None:
    """
    Mencari ROR ID berdasarkan nama institusi menggunakan ROR API
    dengan penanganan struktur JSON yang aman.
    """
    print(f"Mencari ROR ID untuk: '{nama_institusi}'...")
    url = f"https://api.ror.org/organizations?query={nama_institusi}"
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status() 
        data = response.json()
        
        if data.get("number_of_results", 0) > 0 and "items" in data:
            hasil_teratas = data["items"][0]
            
            # Menggunakan .get() agar tidak terjadi KeyError jika 'id' hilang
            ror_id_lengkap = hasil_teratas.get("id", "") 
            
            # Pengecekan berlapis untuk mengekstrak nama resmi (mendukung ROR v1 dan v2)
            if "names" in hasil_teratas and isinstance(hasil_teratas["names"], list) and len(hasil_teratas["names"]) > 0:
                nama_resmi = hasil_teratas["names"][0].get("value", "Nama tidak diketahui")
            else:
                nama_resmi = "Nama tidak tersedia di payload"
                
                # untuk lihat isi asli JSON
                # print("DEBUG Struktur JSON:", hasil_teratas)
            
            print(f"Ditemukan di ROR: {nama_resmi}")
            
            # Memastikan ror_id_lengkap valid sebelum memisahkan string
            if ror_id_lengkap:
                return ror_id_lengkap.split("/")[-1]
            return None
        else:
            print("Tidak ditemukan hasil di ROR API.")
            return None
            
    except requests.exceptions.RequestException as e:
        print(f"Terjadi kesalahan saat mengakses ROR API: {e}")
        return None

def cari_openalex_id(nama_institusi: str) -> dict | None:
    """
    Mencari OpenAlex Institution ID dan ROR ID (jika ada) berdasarkan nama 
    menggunakan OpenAlex API.
    """
    print(f"\nMencari OpenAlex ID untuk: '{nama_institusi}'...")
    
    # Endpoint OpenAlex API untuk pencarian teks menggunakan parameter 'search'
    url = f"https://api.openalex.org/institutions?search={nama_institusi}"
    
    try:
        # Menambahkan parameter mailto sesuai praktik terbaik OpenAlex API (Polite Pool)
        headers = {"User-Agent": "mailto:email_anda@example.com"} 
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        
        # Mengecek apakah array 'results' memiliki isi
        if data.get("meta", {}).get("count", 0) > 0 and "results" in data:
            hasil_teratas = data["results"][0]
            
            openalex_id_lengkap = hasil_teratas["id"]
            ror_id_lengkap = hasil_teratas.get("ror") # OpenAlex juga menyimpan data ROR
            nama_resmi = hasil_teratas["display_name"]
            
            print(f"Ditemukan di OpenAlex: {nama_resmi}")
            
            # Memformat hasil untuk membuang URL base
            return {
                "openalex_id": openalex_id_lengkap.split("/")[-1],
                "ror_id_dari_openalex": ror_id_lengkap.split("/")[-1] if ror_id_lengkap else None
            }
        else:
            print("Tidak ditemukan hasil di OpenAlex API.")
            return None
            
    except requests.exceptions.RequestException as e:
        print(f"Terjadi kesalahan saat mengakses OpenAlex API: {e}")
        return None


# ==========================================
# CONTOH PENGGUNAAN
# ==========================================
if __name__ == "__main__":
    kampus_target = "Universitas Kristen Petra"
    
    # 1. Menggunakan ROR API
    ror_id = cari_ror_id(kampus_target)
    if ror_id:
        print(f"ROR ID: {ror_id}")
        
    # 2. Menggunakan OpenAlex API (bisa mencari keduanya sekaligus)
    openalex_data = cari_openalex_id(kampus_target)
    if openalex_data:
        print(f"OpenAlex ID: {openalex_data['openalex_id']}")
        print(f"ROR ID (via OpenAlex): {openalex_data['ror_id_dari_openalex']}")


# Ditemukan di OpenAlex: Petra Christian University
# OpenAlex ID: I114202661
# ROR ID (via OpenAlex): 045e97x26