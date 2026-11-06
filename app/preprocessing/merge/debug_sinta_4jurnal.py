"""
app/preprocessing/merge/debug_sinta_4jurnal.py

Lihat mentah apa yang dikembalikan SINTA untuk tiap kueri pada 4 jurnal yang gagal,
supaya tahu penyebabnya: pencarian kosong, nama beda, atau ISSN beda.
Tidak mengubah data/cache. Taruh di folder yang sama dengan enrich_tier_corpus.py.
"""

import time
from urllib.parse import quote

from enrich_tier_corpus import ambil_issn, buka_profil, jenis_cocok, sinta_get

KASUS = {
    "Asia Pacific Management and Business Application": ["22528997", "26152010"],
    "SHARE SHaring - Action - REflection": ["23387866", "26554720", "20896239", "25490648"],
    "K@ta": ["14112639", "23026294"],
    "Nature National Academic Journal of Architecture": ["23026073", "25794809"],
}
# kueri tambahan buatan tangan (versi 'manusia' yang mungkin dipakai SINTA)
EKSTRA = {
    "Asia Pacific Management and Business Application": ["asia pacific management", "apmba"],
    "SHARE SHaring - Action - REflection": ["share", "sharing action reflection", "sharing - action - reflection"],
    "K@ta": ["k@ta", "kata", "biannual publication"],
    "Nature National Academic Journal of Architecture": ["nature", "national academic journal of architecture"],
}


def cari(q):
    time.sleep(1)
    soup = sinta_get(f"https://sinta.kemdiktisaintek.go.id/journals?q={quote(q)}")
    if soup is None:
        print(f"   q='{q}': GAGAL/403")
        return []
    hasil = []
    for div in soup.find_all("div", class_="affil-name"):
        a = div.find("a")
        if a and a.get("href"):
            wadah = div.find_parent("div", class_=lambda c: c and ("list-item" in c or "row" in c)) or div.parent
            hasil.append((a.text.strip(), a["href"], ambil_issn(wadah.get_text(" ")) if wadah else []))
    print(f"   q='{q}': {len(hasil)} hasil")
    for nama, href, issn_kartu in hasil[:6]:
        print(f"      - {nama[:70]} | ISSN di kartu: {issn_kartu or '-'} | {href.rsplit('/', 1)[-1]}")
    return hasil


def main():
    for jurnal, issns in KASUS.items():
        print("\n" + "=" * 78)
        print(f"{jurnal}  | ISSN data: {issns}")
        print("=" * 78)
        kueri = [jurnal.lower()] + issns + [f"{i[:4]}-{i[4:]}" for i in issns] + EKSTRA[jurnal]
        dibuka = set()
        for q in kueri:
            for nama, href, _ in cari(q):
                cocok = jenis_cocok(jurnal, nama)
                if href in dibuka or (not cocok and q not in issns):
                    continue
                dibuka.add(href)
                prof = buka_profil(href)
                if prof is None:
                    print(f"      [profil] {nama[:50]}: GAGAL")
                    continue
                issn, tiers = prof
                irisan = set(issn) & set(issns)
                print(f"      [profil] {nama[:50]} | cocok nama: {cocok or 'tidak'} | ISSN SINTA: {issn or '-'}"
                      f" | irisan: {sorted(irisan) or 'TIDAK ADA'} | tier: {tiers}")


if __name__ == "__main__":
    main()