"""Reciprocal rank fusion of several ranked lists per query."""
from collections import defaultdict

import numpy as np


def rrf_fuse(rank_lists, k: int = 60, depth: int = 100) -> np.ndarray:
    n_q = rank_lists[0].shape[0]
    out = np.zeros((n_q, depth), dtype=np.int64)
    for q in range(n_q):
        score = defaultdict(float)
        for ranks in rank_lists:
            for r, doc in enumerate(ranks[q]):
                score[int(doc)] += 1.0 / (k + r + 1)
        best = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:depth]
        out[q] = [d for d, _ in best]
    return out
