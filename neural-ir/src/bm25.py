"""Sparse BM25 retrieval over title + abstract."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the "
    "this to was were with which who".split()
)


def tokenize(text: str) -> list:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Index:
    def __init__(self, docs, k1: float = 1.2, b: float = 0.75):
        self.index = BM25Okapi([tokenize(d) for d in docs], k1=k1, b=b)

    def topk(self, queries, k: int = 100) -> np.ndarray:
        out = np.zeros((len(queries), k), dtype=np.int64)
        for i, q in enumerate(queries):
            scores = self.index.get_scores(tokenize(q))
            idx = np.argpartition(-scores, k)[:k]
            out[i] = idx[np.argsort(-scores[idx])]
        return out
