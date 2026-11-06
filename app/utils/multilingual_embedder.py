"""
app/utils/multilingual_embedder.py

Wrapper LaBSE (Language-Agnostic BERT Sentence Embedding, Feng et al. 2022)
-- dipilih karena dirancang KHUSUS untuk perbandingan semantik lintas-bahasa
(dilatih pada miliaran pasangan kalimat terjemahan, 109 bahasa termasuk
Indonesia), berbeda dari SPECTER2 yang English-centric.

Dipakai sbg analisis TAMBAHAN/pembanding terhadap validasi SPECTER2 utama
(sesuai proposal 7.4.6) -- bukan pengganti, krn proposal sudah menetapkan
SPECTER2 sbg metode resmi. Kegunaan model ini murni utk memperkuat
kepercayaan hasil validasi, terutama utk baris yg ditandai ambigu.
"""

from sentence_transformers import SentenceTransformer


class MultilingualEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/LaBSE"):
        self.model = SentenceTransformer(model_name)
        print(f"LaBSE dimuat: {model_name}")

    def embed(self, titles: list[str], abstracts: list[str], batch_size: int = 32):
        """
        titles, abstracts: list sejajar. Digabung title + '. ' + abstract --
        LaBSE tidak punya konvensi separator khusus seperti SPECTER2, jadi
        concatenation sederhana sudah sesuai penggunaan wajarnya.
        """
        texts = [f"{(t or '').strip()}. {(a or '').strip()}" for t, a in zip(titles, abstracts)]
        return self.model.encode(texts, batch_size=batch_size, show_progress_bar=True)