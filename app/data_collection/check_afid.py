import requests
import json

def verify_afid_reverse_check(api_key: str, af_id: str):
    """
    Fungsi ini melakukan Verifikasi Terbalik (Reverse Check).
    Menggunakan AF-ID untuk menarik dokumen dan membuktikan identitas pemiliknya.
    """
    url = "https://api.elsevier.com/content/search/scopus"
    
    # Kita perintahkan Scopus: "Carikan 1 dokumen yang diterbitkan oleh institusi dengan ID ini"
    params = {
        "query": f"AF-ID({af_id})",
        "count": 1,
        "view": "STANDARD"
    }
    
    headers = {
        "X-ELS-APIKey": api_key,
        "Accept": "application/json"
    }
    
    print(f"[*] Melakukan Verifikasi Terbalik (Reverse Check) untuk AF-ID: {af_id}...\n")
    
    try:
        response = requests.get(url, headers=headers, params=params, timeout=15)
        
        if response.status_code != 200:
            print(f"[!] Akses Ditolak HTTP {response.status_code}: {response.text}")
            return
            
        data = response.json()
        
        # Mengekstrak total publikasi resmi yang terikat pada ID ini
        total_results = data.get("search-results", {}).get("opensearch:totalResults", "0")
        entries = data.get("search-results", {}).get("entry", [])
        
        if not entries:
            print(f"[-] AF-ID {af_id} tidak valid atau tidak memiliki publikasi.")
            return
            
        first_paper = entries[0]
        paper_title = first_paper.get("dc:title", "Judul Tidak Diketahui")
        affiliations = first_paper.get("affiliation", [])
        
        print("=" * 60)
        print("BUKTI VERIFIKASI IDENTITAS AF-ID")
        print("=" * 60)
        print(f"Total Dokumen di Scopus : {total_results} Artikel")
        print(f"Sampel Judul Artikel    : {paper_title[:70]}...\n")
        
        print("Mengekstrak Pemilik Artikel (Afiliasi):")
        
        # Looping untuk membongkar institusi mana saja yang menulis paper ini
        for idx, affil in enumerate(affiliations, start=1):
            affil_name = affil.get("affilname", "Nama Tidak Terdeteksi")
            city = affil.get("affiliation-city", "Kota Kosong")
            country = affil.get("affiliation-country", "Negara Kosong")
            
            print(f"  {idx}. Nama Institusi : {affil_name}")
            print(f"     Lokasi Geografis : {city}, {country}")
            print("-" * 60)
            
    except requests.exceptions.RequestException as e:
        print(f"[!] Koneksi gagal: {str(e)}")

if __name__ == "__main__":
    API_KEY = "712ebe2e11321a3ffdbc162f8e71caad" 
    
    # Kita tes ID yang sebelumnya saya berikan
    AF_ID_TEST = "60069404" 
    
    verify_afid_reverse_check(API_KEY, AF_ID_TEST)