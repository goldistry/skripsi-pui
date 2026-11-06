"""
app/utils/specter2_embedder.py

Wrapper pemuatan model SPECTER2 (base + adapter proximity) sesuai proposal
7.5.1.1. Dipakai bersama oleh:
  - app/preprocessing/translation/validate_translation.py (jalur translate
    genuine saja -- baris hasil ekstraksi/split TIDAK melalui modul ini,
    lihat validate_translation.py untuk pemisahannya)
  - app/modeling/topic_modeling.py (nanti, tahap BERTopic)

Konvensi input WAJIB mengikuti spesifikasi resmi SPECTER2: title + abstract
digabung dengan tokenizer.sep_token (BUKAN spasi/concat manual biasa)
"""

import numpy as np
import torch
from adapters import AutoAdapterModel
from transformers import AutoTokenizer


class Specter2Embedder:
    def __init__(self, model_name="allenai/specter2_base", adapter_name="allenai/specter2", device=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoAdapterModel.from_pretrained(model_name)
        self.model.load_adapter(adapter_name, source="hf", load_as="proximity", set_active=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        print(f"SPECTER2 dimuat di device: {self.device}")

    def embed(self, titles: list[str], abstracts: list[str], batch_size: int = 16) -> np.ndarray:
        """
        titles, abstracts: list sejajar (index-nya harus cocok satu sama lain).
        Digabung title + sep_token + abstract sesuai konvensi resmi SPECTER2.
        """
        text_batch_all = [
            (t or "") + self.tokenizer.sep_token + (a or "")
            for t, a in zip(titles, abstracts)
        ]

        all_embeddings = []
        for i in range(0, len(text_batch_all), batch_size):
            batch = text_batch_all[i:i + batch_size]
            inputs = self.tokenizer(
                batch, padding=True, truncation=True,
                return_tensors="pt", return_token_type_ids=False, max_length=512
            ).to(self.device)

            with torch.no_grad():
                output = self.model(**inputs)
            # Ambil token [CLS] pertama sbg representasi dokumen (konvensi SPECTER)
            batch_embeddings = output.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(batch_embeddings)
            print(f"  Embedded {min(i+batch_size, len(text_batch_all))}/{len(text_batch_all)}")

        return np.vstack(all_embeddings)