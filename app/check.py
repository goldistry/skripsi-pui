import pandas as pd
k = pd.read_csv("../data/review/keputusan_atribusi_2.csv", dtype=str, keep_default_na=False)
r = k[k["paper_id"] == "GRD_ac8a7ffe6c7a"]
print(r[["dosen_dicek", "keputusan", "judul"]].to_string())
c = pd.read_csv("../data/publikasi/final/corpus_siap_topik.csv", dtype=str, keep_default_na=False)
j = r["judul"].iloc[0][:40].lower()
print(c[c["judul"].str.lower().str.contains(j, regex=False)][["paper_id", "sumber", "dosen_cocok"]])