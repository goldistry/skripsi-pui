# import pandas as pd
# d = pd.read_csv(r"C:\Users\ASUS\Downloads\TA_Jessica\pcu-research-topic-mapping-main\data\publikasi\final\corpus_gabungan.csv", keep_default_na=False)
# print(d[d["layak_topik"].astype(str) == "False"]["sumber"].value_counts())


# import requests, pandas as pd
# w = requests.get("https://api.openalex.org/works/W4412361334").json()
# src = (w.get("primary_location") or {}).get("source") or {}
# print("OPENALEX:", w["title"], "|", w["doi"], "|", src.get("display_name"), "|", w["publication_year"])

# g = pd.read_csv(r"C:\Users\ASUS\Downloads\TA_Jessica\pcu-research-topic-mapping-main\data\publikasi\garuda\garuda_petra_only_2.csv",
#                 dtype=str, keep_default_na=False)
# m = g[g["judul"].str.contains("Fostering innovation", case=False)]
# print(m[["judul", "doi", "jurnal", "tahun", "link_external"]].to_string())