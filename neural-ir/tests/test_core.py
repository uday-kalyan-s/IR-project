import numpy as np

from src.fuse import rrf_fuse
from src.metrics import mrr_at_k


def test_mrr_at_5():
    gold = {"1": "a", "2": "b"}
    pred = {"1": ["x", "a"], "2": ["c"]}
    assert abs(mrr_at_k(gold, pred, 5) - 0.25) < 1e-9


def test_rrf_prefers_agreement():
    a = np.array([[1, 2, 3]])
    b = np.array([[3, 1, 4]])
    out = rrf_fuse([a, b], k=60, depth=3)
    assert list(out[0][:3]) == [1, 3, 2]
