"""Lexical retrieval, exact embedding search, and reciprocal rank fusion."""

from __future__ import annotations

import hashlib
import math
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


_TOKEN = re.compile(r"[^\W_]+")
_E5_MODEL = re.compile(r"\be5\b", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Split normalized text into words and numbers for lexical matching."""
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


class BM25:
    """Okapi BM25 with precomputed term weights in an inverted index."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.size = len(texts)
        counts_by_term = defaultdict(list)
        lengths = np.empty(self.size, dtype=np.float64)

        for index, text in enumerate(texts):
            tokens = tokenize(text)
            lengths[index] = len(tokens)
            for term, count in Counter(tokens).items():
                counts_by_term[term].append((index, count))

        average_length = lengths.mean() if self.size else 0.0
        length_norm = k1 * (1.0 - b + b * lengths / (average_length or 1.0))
        self.idf: dict[str, float] = {}
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for term, counts in counts_by_term.items():
            document_frequency = len(counts)
            idf = math.log1p((self.size - document_frequency + 0.5) / (document_frequency + 0.5))
            indices, frequencies = np.asarray(counts, dtype=np.intp).T
            weights = idf * frequencies * (k1 + 1.0) / (frequencies + length_norm[indices])
            self.idf[term] = idf
            self._postings[term] = indices, weights

    def score(self, query: str) -> np.ndarray:
        """Return the BM25 scores for all papers in collection order."""
        scores = np.zeros(self.size, dtype=np.float64)
        for term, frequency in Counter(tokenize(query)).items():
            if term in self._postings:
                indices, weights = self._postings[term]
                scores[indices] += frequency * weights

        return scores

    def rank(self, query: str, depth: int) -> list[int]:
        if depth <= 0:
            return []
        return np.argsort(-self.score(query), kind="stable")[:depth].tolist()


def _cache_path(cache_dir: Path, model_name: str, prefix: str, documents: list[str]) -> Path:
    digest = hashlib.sha256(b"normalized-sentence-transformer-documents-v1")
    for value in (model_name, prefix, *documents):
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return cache_dir / f"documents-{digest.hexdigest()}.npy"


def _cache_embeddings(path: Path, embeddings: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy.tmp", delete=False) as file:
            temporary_path = Path(file.name)
            np.save(file, embeddings, allow_pickle=False)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _read_embeddings(path: Path, document_count: int) -> np.ndarray | None:
    try:
        with path.open("rb") as file:
            embeddings = np.load(file, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None

    if (
        isinstance(embeddings, np.ndarray)
        and embeddings.ndim == 2
        and embeddings.shape[0] == document_count
        and embeddings.dtype == np.float32
        and np.isfinite(embeddings).all()
    ):
        return embeddings
    return None


def dense_rankings(
    documents: list[str],
    queries: list[str],
    *,
    model_name: str,
    depth: int,
    device: str | None,
    batch_size: int,
    cache_dir: Path | None,
) -> list[list[int]]:
    """Encode texts locally and rank each query by exact cosine similarity."""
    if not queries:
        return []
    if not documents or depth <= 0:
        return [[] for _ in queries]
    if batch_size <= 0:
        raise ValueError("Embedding batch_size must be positive.")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError("Dense retrieval requires sentence-transformers and PyTorch.") from error

    model = SentenceTransformer(model_name, device=device)
    is_e5 = bool(_E5_MODEL.search(model_name))
    document_prefix = "passage: " if is_e5 else ""
    query_prefix = "query: " if is_e5 else ""
    encode_options = {
        "batch_size": batch_size,
        "convert_to_numpy": True,
        "normalize_embeddings": True,
        "show_progress_bar": True,
    }

    path = _cache_path(cache_dir, model_name, document_prefix, documents) if cache_dir is not None else None
    query_vectors = np.asarray(model.encode([query_prefix + text for text in queries], **encode_options), dtype=np.float32)
    document_vectors = _read_embeddings(path, len(documents)) if path is not None else None
    if document_vectors is None or document_vectors.shape[1] != query_vectors.shape[1]:
        document_vectors = np.asarray(
            model.encode([document_prefix + text for text in documents], **encode_options),
            dtype=np.float32,
        )
        if path is not None:
            _cache_embeddings(path, document_vectors)

    rankings = []
    for offset in range(0, len(queries), 128):
        scores = query_vectors[offset : offset + 128] @ document_vectors.T
        rankings.extend(np.argsort(-scores, axis=1, kind="stable")[:, :depth].tolist())
    return rankings


def fuse_rankings(rankings: list[list[int]], depth: int, k: int = 60) -> list[int]:
    """Fuse ranked candidate lists using their one-based ranks."""
    if depth <= 0:
        return []
    if k < 0:
        raise ValueError("RRF k cannot be negative.")

    contributions = defaultdict(list)
    for ranking in rankings:
        for rank, index in enumerate(dict.fromkeys(ranking), start=1):
            contributions[index].append(1.0 / (k + rank))

    return sorted(contributions, key=lambda index: (-math.fsum(contributions[index]), index))[:depth]
