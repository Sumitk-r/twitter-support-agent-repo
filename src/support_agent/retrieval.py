from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import pandas as pd


@dataclass
class RetrievedCase:
    rank: int
    score: float
    pair_id: str
    customer_text: str
    reply_text: str


class TfidfRetriever:
    def __init__(self, pairs: pd.DataFrame):
        if pairs.empty:
            raise ValueError("Cannot build retriever with an empty pair dataframe.")
        self.pairs = pairs.reset_index(drop=True)
        self.doc_vectors: list[dict[str, float]] = []
        self.doc_norms: list[float] = []
        tokenized = [self._tokens(text) for text in self.pairs["customer_text"].fillna("")]
        doc_freq: Counter[str] = Counter()
        for tokens in tokenized:
            doc_freq.update(set(tokens))
        n_docs = len(tokenized)
        self.idf = {
            token: math.log((1 + n_docs) / (1 + df)) + 1.0
            for token, df in doc_freq.items()
        }
        for tokens in tokenized:
            vec = self._vectorize_tokens(tokens)
            self.doc_vectors.append(vec)
            self.doc_norms.append(math.sqrt(sum(value * value for value in vec.values())))

    @staticmethod
    def _tokens(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9']{2,}", text.lower())
        bigrams = [f"{a} {b}" for a, b in zip(words, words[1:])]
        return words + bigrams

    def _vectorize_tokens(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        if not counts:
            return {}
        max_count = max(counts.values())
        return {
            token: (count / max_count) * self.idf.get(token, 0.0)
            for token, count in counts.items()
            if token in self.idf
        }

    @staticmethod
    def _cosine(
        query_vec: dict[str, float],
        doc_vec: dict[str, float],
        query_norm: float,
        doc_norm: float,
    ) -> float:
        if query_norm == 0.0 or doc_norm == 0.0:
            return 0.0
        if len(query_vec) > len(doc_vec):
            query_vec, doc_vec = doc_vec, query_vec
        dot = sum(value * doc_vec.get(token, 0.0) for token, value in query_vec.items())
        return dot / (query_norm * doc_norm)

    def query(self, text: str, top_k: int = 4) -> list[RetrievedCase]:
        query_vec = self._vectorize_tokens(self._tokens(text))
        query_norm = math.sqrt(sum(value * value for value in query_vec.values()))
        if not self.doc_vectors:
            return []
        scores = [
            self._cosine(query_vec, doc_vec, query_norm, doc_norm)
            for doc_vec, doc_norm in zip(self.doc_vectors, self.doc_norms)
        ]
        top_idx = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:top_k]
        results = []
        for rank, idx in enumerate(top_idx, start=1):
            row = self.pairs.iloc[int(idx)]
            results.append(
                RetrievedCase(
                    rank=rank,
                    score=float(scores[idx]),
                    pair_id=str(row["pair_id"]),
                    customer_text=str(row["customer_text"]),
                    reply_text=str(row["reply_text"]),
                )
            )
        return results
