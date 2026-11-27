"""Compare lexical retrieval, latent semantic indexing, and rank fusion."""

from __future__ import annotations

import hashlib
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .data import Paper, Query
from .project_types import RunResult
from .retrieval import BM25, fuse_rankings, tokenize


DIMENSIONS = (32, 64, 128)
FUSION_CONSTANTS = (20, 60)
FUSION_DEPTH = 100
SEED = 2025
OVERSAMPLING = 16

LSI = {f"lsi_{dimensions}": dimensions for dimensions in DIMENSIONS}
HYBRID = {
    f"bm25_lsi_{dimensions}_rrf_{k}": (dimensions, k)
    for dimensions in DIMENSIONS
    for k in FUSION_CONSTANTS
}
FAMILIES = {
    **{name: "lsi" for name in LSI},
    **{name: "bm25_lsi_rrf" for name in HYBRID},
}
METHODS = ("bm25", "tfidf", *LSI, *HYBRID)


@dataclass(frozen=True)
class SparseRows:
    """Row offsets, column indices, and values for a sparse TF-IDF matrix."""

    offsets: np.ndarray
    columns: np.ndarray
    weights: np.ndarray
    width: int

    @property
    def height(self) -> int:
        return len(self.offsets) - 1

    def row(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        start, stop = self.offsets[i : i + 2]
        return self.columns[start:stop], self.weights[start:stop]

    def transpose(self) -> SparseRows:
        order = np.argsort(self.columns, kind="stable")
        rows = np.repeat(np.arange(self.height, dtype=np.intp), np.diff(self.offsets))
        counts = np.bincount(self.columns, minlength=self.width)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        return SparseRows(offsets, rows[order], self.weights[order], self.height)

    def multiply_dense(self, right: np.ndarray) -> np.ndarray:
        result = np.zeros((self.height, right.shape[1]), dtype=np.float32)
        filled = np.flatnonzero(np.diff(self.offsets))
        starts = self.offsets[filled]
        first = 0
        while first < len(starts):
            begin = starts[first]
            stop = max(first + 1, np.searchsorted(starts, begin + 32_768))
            end = starts[stop] if stop < len(starts) else len(self.weights)
            rows = right[self.columns[begin:end]] * self.weights[begin:end, None]
            result[filled[first:stop]] = np.add.reduceat(rows, starts[first:stop] - begin, axis=0)
            first = stop
        return result


@dataclass(frozen=True)
class Tfidf:
    vocabulary: dict[str, int]
    idf: np.ndarray

    @classmethod
    def fit(cls, documents: list[str]) -> Tfidf:
        frequencies: Counter[str] = Counter()
        for document in documents:
            frequencies.update(set(tokenize(document)))
        terms = sorted(frequencies)
        df = np.asarray([frequencies[term] for term in terms], dtype=np.float32)
        idf = 1.0 + np.log((1.0 + len(documents)) / (1.0 + df))
        return cls({term: i for i, term in enumerate(terms)}, idf)

    def transform(self, documents: list[str]) -> SparseRows:
        offsets = [0]
        columns = []
        counts = []
        for document in documents:
            for term, count in Counter(tokenize(document)).items():
                index = self.vocabulary.get(term)
                if index is not None:
                    columns.append(index)
                    counts.append(count)
            offsets.append(len(columns))

        indices = np.asarray(columns, dtype=np.intp)
        weights = (1.0 + np.log(np.asarray(counts, dtype=np.float32))) * self.idf[indices]
        for start, stop in zip(offsets, offsets[1:]):
            row = weights[start:stop]
            if len(row):
                row /= np.linalg.norm(row)
        return SparseRows(np.asarray(offsets, dtype=np.intp), indices, weights, len(self.vocabulary))


def _orthogonalize(matrix: np.ndarray) -> np.ndarray:
    return np.linalg.qr(matrix, mode="reduced")[0]


def _fit_lsi(matrix: SparseRows, transpose: SparseRows) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the right singular vectors from a randomized range of the document matrix."""
    rank = min(max(DIMENSIONS) + OVERSAMPLING, matrix.height, matrix.width)
    if rank == 0:
        return np.empty((matrix.width, 0), dtype=np.float32), np.empty((matrix.height, 0), dtype=np.float32)

    sketch = np.random.default_rng(SEED).standard_normal((matrix.width, rank), dtype=np.float32)
    basis = _orthogonalize(matrix.multiply_dense(sketch))
    # One power iteration sharpens the leading singular subspace.
    term_basis = _orthogonalize(transpose.multiply_dense(basis))
    basis = _orthogonalize(matrix.multiply_dense(term_basis))
    small = transpose.multiply_dense(basis)
    eigenvalues, eigenvectors = np.linalg.eigh(small.T @ small)
    nonzero = np.flatnonzero(eigenvalues > eigenvalues[-1] * np.finfo(np.float32).eps)
    selected = nonzero[::-1][: max(DIMENSIONS)]
    components = (small @ eigenvectors[:, selected]) / np.sqrt(eigenvalues[selected])
    return components, matrix.multiply_dense(components)


def _cache_path(cache_dir: Path, texts: list[str]) -> Path:
    digest = hashlib.sha256(b"word-tfidf-randomized-lsi-v1")
    for text in texts:
        raw = text.encode("utf-8")
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return cache_dir / f"lsi-{digest.hexdigest()}.npz"


def _load_lsi(path: Path, matrix: SparseRows) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        with np.load(path, allow_pickle=False) as cached:
            components = cached["components"]
            embeddings = cached["embeddings"]
    except (OSError, ValueError, EOFError, KeyError, BadZipFile, TypeError):
        return None
    if (
        components.ndim == 2
        and components.shape[0] == matrix.width
        and components.shape[1] <= max(DIMENSIONS)
        and embeddings.shape == (matrix.height, components.shape[1])
        and components.dtype == embeddings.dtype == np.float32
        and np.isfinite(components).all()
        and np.isfinite(embeddings).all()
    ):
        return components, embeddings
    return None


def _write_lsi(path: Path, components: np.ndarray, embeddings: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz.tmp", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez(handle, components=components, embeddings=embeddings)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _tfidf_rank(transpose: SparseRows, queries: SparseRows, depth: int) -> list[list[int]]:
    rankings = []
    for i in range(queries.height):
        scores = np.zeros(transpose.width, dtype=np.float32)
        terms, weights = queries.row(i)
        for term, weight in zip(terms, weights, strict=True):
            documents, doc_weights = transpose.row(term)
            scores[documents] += weight * doc_weights
        rankings.append(np.argsort(-scores, kind="stable")[:depth].tolist())
    return rankings


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0.0)


def _lsi_rank(
    embeddings: np.ndarray,
    queries: np.ndarray,
    dimensions: int,
    depth: int,
) -> list[list[int]]:
    documents = _normalize(embeddings[:, :dimensions])
    query_vectors = _normalize(queries[:, :dimensions])
    rankings = []
    for start in range(0, len(queries), 128):
        scores = query_vectors[start : start + 128] @ documents.T
        rankings.extend(np.argsort(-scores, axis=1, kind="stable")[:, :depth].tolist())
    return rankings


def run(
    papers: list[Paper],
    queries: list[Query],
    *,
    train_queries: list[Query],
    variants: list[str] | None,
    cache_dir: Path,
    device: str | None,
    batch_size: int,
    profile: str,
) -> RunResult:
    wanted = METHODS if variants is None else variants
    unknown = set(wanted) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown project 2 variants: {', '.join(sorted(unknown))}")

    texts = [paper.text for paper in papers]
    query_texts = [query.text for query in queries]
    dimension_choices = {LSI[name] for name in wanted if name in LSI}
    dimension_choices.update(HYBRID[name][0] for name in wanted if name in HYBRID)
    use_fusion = any(name in HYBRID for name in wanted)
    depth = FUSION_DEPTH if use_fusion else 5

    results = {}
    if "bm25" in wanted or use_fusion:
        bm25 = BM25(texts)
        results["bm25"] = [bm25.rank(query, depth) for query in query_texts]

    if dimension_choices or "tfidf" in wanted:
        vectorizer = Tfidf.fit(texts)
        document_matrix = vectorizer.transform(texts)
        query_matrix = vectorizer.transform(query_texts)
        transpose = document_matrix.transpose()
        if "tfidf" in wanted:
            results["tfidf"] = _tfidf_rank(transpose, query_matrix, 5)

        if dimension_choices:
            path = _cache_path(cache_dir, texts)
            latent = _load_lsi(path, document_matrix)
            if latent is None:
                print(f"Fitting LSI on {len(papers):,} papers and {document_matrix.width:,} terms", flush=True)
                latent = _fit_lsi(document_matrix, transpose)
                _write_lsi(path, *latent)
            components, document_embeddings = latent
            query_embeddings = query_matrix.multiply_dense(components[:, : max(dimension_choices)])
            latent_ranks = {
                dimensions: _lsi_rank(document_embeddings, query_embeddings, dimensions, depth)
                for dimensions in sorted(dimension_choices)
            }
            for name in wanted:
                if name in LSI:
                    results[name] = latent_ranks[LSI[name]]
                if name in HYBRID:
                    dimensions, k = HYBRID[name]
                    results[name] = [
                        fuse_rankings([lexical, semantic], 5, k)
                        for lexical, semantic in zip(results["bm25"], latent_ranks[dimensions], strict=True)
                    ]

    return RunResult(
        rankings={name: [[papers[i].uid for i in row[:5]] for row in results[name]] for name in wanted},
        families={name: FAMILIES[name] for name in wanted if name in FAMILIES},
    )
