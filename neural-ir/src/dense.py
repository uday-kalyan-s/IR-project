"""Dense retrieval with E5 (or a fine-tuned E5). Uses the query:/passage: prefixes E5 expects."""
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import CACHE_DIR


class DenseIndex:
    def __init__(self, model_path, doc_texts, batch_size: int = 64):
        self.model = SentenceTransformer(str(model_path))
        self.batch_size = batch_size
        name = Path(str(model_path)).name
        cache = CACHE_DIR / f"docs_{name}_{len(doc_texts)}.npy"
        if cache.exists():
            self.doc_emb = np.load(cache)
        else:
            self.doc_emb = self.model.encode(
                ["passage: " + t for t in doc_texts],
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            ).astype(np.float32)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.doc_emb)

    def topk(self, queries, k: int = 100, chunk: int = 512) -> np.ndarray:
        q_emb = self.model.encode(
            ["query: " + q for q in queries],
            batch_size=self.batch_size,
            normalize_embeddings=True,
        ).astype(np.float32)
        out = np.zeros((len(queries), k), dtype=np.int64)
        for s in range(0, len(queries), chunk):
            sims = q_emb[s:s + chunk] @ self.doc_emb.T
            idx = np.argpartition(-sims, k, axis=1)[:, :k]
            part = np.take_along_axis(sims, idx, axis=1)
            order = np.argsort(-part, axis=1)
            out[s:s + chunk] = np.take_along_axis(idx, order, axis=1)
        return out
