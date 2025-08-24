# chatbot/chatbot.py
import numpy as np
import faiss
from .knowledge_base import KnowledgeBase
from .rephraser import Rephraser

class ChatBot:
    def __init__(self, csv_path):
        self.kb = KnowledgeBase(csv_path)

    def ask(self, query: str, top_k: int = 5, min_sim: float = 0.35) -> str:
        """
        1) Retrieve top_k with cosine similarity.
        2) Filter by similarity threshold.
        3) Rephrase into a natural answer using only those facts.
        """
        # 1) Retrieve
        query_emb = self.kb.embedder.encode([query])
        query_emb = np.array(query_emb).astype("float32")
        faiss.normalize_L2(query_emb)
        distances, indices = self.kb.index.search(query_emb, top_k)

        # 2) Build facts list
        facts = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            if float(dist) >= min_sim:
                facts.append({
                    "question": self.kb.df.iloc[idx]["question"],
                    "answer": self.kb.df.iloc[idx]["answer"],
                    "score": float(dist),
                })

        # If nothing crosses threshold, lower it slightly as a gentle fallback
        if not facts:
            for dist, idx in zip(distances[0], indices[0]):
                if idx == -1:
                    continue
                if float(dist) >= (min_sim - 0.08):
                    facts.append({
                        "question": self.kb.df.iloc[idx]["question"],
                        "answer": self.kb.df.iloc[idx]["answer"],
                        "score": float(dist),
                    })
            # still nothing?
            if not facts:
                return "Sorry, I don’t know the answer to that."

        # 3) Rephrase into a natural, consolidated answer
        # Sort by similarity descending (optional, for determinism)
        facts.sort(key=lambda x: x["score"], reverse=True)
        # Instead of slicing [:top_k], use all relevant facts
        compact = [{"question": f["question"], "answer": f["answer"]} for f in facts]
        # pick top 2 most relevant only
        top_facts = compact[:2]
        print("top_facts:", top_facts)
        return Rephraser(top_facts, query)
