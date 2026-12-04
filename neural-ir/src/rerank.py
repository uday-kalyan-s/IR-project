"""Cross-encoder reranking of a candidate list per query."""
import numpy as np
from sentence_transformers import CrossEncoder


class CrossReranker:
    def __init__(self, model_path, batch_size: int = 64):
        self.model = CrossEncoder(str(model_path), max_length=256)
        self.batch_size = batch_size

    def rerank(self, queries, candidates: np.ndarray, doc_texts) -> np.ndarray:
        n_q, depth = candidates.shape
        pairs = [(queries[q], doc_texts[d]) for q in range(n_q) for d in candidates[q]]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=True)
        scores = np.asarray(scores).reshape(n_q, depth)
        order = np.argsort(-scores, axis=1)
        return np.take_along_axis(candidates, order, axis=1)
