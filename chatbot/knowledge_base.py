# chatbot/knowledge_base.py
import pandas as pd
import faiss
import numpy as np
from .embedder import Embedder

class KnowledgeBase:
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self.embedder = Embedder()
        self.index = None
        self.build_index()

    def build_index(self):
        embs = self.embedder.encode(self.df["question"].tolist())
        embs = np.array(embs).astype("float32")
        dim = embs.shape[1]

        faiss.normalize_L2(embs)              # cosine prep
        self.index = faiss.IndexFlatIP(dim)   # inner product
        self.index.add(embs)                  # ✅ ADD!

        print(f"Indexed {len(self.df)} FAQs.")

    def search(self, query, top_k=5):
        q = self.embedder.encode([query])
        q = np.array(q).astype("float32")
        faiss.normalize_L2(q)
        distances, indices = self.index.search(q, top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            results.append({
                "question": self.df.iloc[idx]["question"],
                "answer": self.df.iloc[idx]["answer"],
                "distance": float(dist),   # cosine similarity [0..1]
            })
        return results
