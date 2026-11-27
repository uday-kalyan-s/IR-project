"""Supervised BM25 reranking with a linear pairwise logistic objective."""

from __future__ import annotations

import hashlib
import math
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import Paper, Query
from .project_types import RunResult
from .retrieval import BM25, tokenize


_K1 = 1.2
_B = 0.75
_DEPTH = 30
_DEEP = 100
_NEGATIVE_RANKS = (0, 1, 2, 3, 7, 15, 23, 39)
_REGULARIZATION = (0.01, 0.1)
_FEATURE_COUNT = 8


@dataclass(frozen=True)
class Method:
    depth: int = _DEPTH
    regularization: float | None = None
    bm25_weight: float = 0.0
    family: str | None = None


def _method_grid() -> dict[str, Method]:
    methods = {"bm25": Method()}
    for regularization in _REGULARIZATION:
        suffix = str(regularization).replace(".", "p")
        methods[f"pairwise_l2_{suffix}"] = Method(
            regularization=regularization, family="pairwise_at_30",
        )
        methods[f"pairwise_deep_l2_{suffix}"] = Method(
            depth=_DEEP, regularization=regularization, family="pairwise_at_100",
        )
        for weight in (0.25, 0.5):
            blend = str(weight).replace(".", "p")
            methods[f"pairwise_blend_l2_{suffix}_bm25_{blend}"] = Method(
                regularization=regularization, bm25_weight=weight, family="pairwise_bm25_blend_at_30",
            )
    return methods


def _char_trigrams(tokens: list[str]) -> set[str]:
    trigrams = set()
    for token in tokens:
        if len(token) >= 3:
            bounded = f"^{token}$"
            trigrams.update(bounded[start : start + 3] for start in range(len(bounded) - 2))
    return trigrams


class FeatureIndex:
    def __init__(self, papers: list[Paper], bm25: BM25) -> None:
        titles = [tokenize(paper.title) for paper in papers]
        abstracts = [tokenize(paper.abstract) for paper in papers]
        self.title_counts = [Counter(tokens) for tokens in titles]
        self.abstract_counts = [Counter(tokens) for tokens in abstracts]
        self.title_text = [" " + " ".join(tokens) + " " for tokens in titles]
        self.abstract_text = [" " + " ".join(tokens) + " " for tokens in abstracts]
        self.title_chars = [_char_trigrams(tokens) for tokens in titles]
        title_lengths = np.array([len(tokens) for tokens in titles], dtype=np.float64)
        abstract_lengths = np.array([len(tokens) for tokens in abstracts], dtype=np.float64)
        self.length_norms = [
            tuple(row) for row in zip(
                self._norm(title_lengths).tolist(),
                self._norm(abstract_lengths).tolist(),
                self._norm(title_lengths + abstract_lengths).tolist(),
                strict=True,
            )
        ]
        self.idf = bm25.idf

    @staticmethod
    def _norm(lengths: np.ndarray) -> np.ndarray:
        return _K1 * (1.0 - _B + _B * lengths / (lengths.mean() or 1.0))

    def features(self, text: str, candidates: list[int]) -> np.ndarray:
        tokens = tokenize(text)
        terms = [
            (term, self.idf[term], count * self.idf[term] * (_K1 + 1.0))
            for term, count in Counter(tokens).items() if term in self.idf
        ]
        total_idf = sum(idf for _, idf, _ in terms) or 1.0
        phrases = sorted({f" {a} {b} " for a, b in zip(tokens, tokens[1:])})
        query_chars = _char_trigrams(tokens)
        values = np.empty((len(candidates), _FEATURE_COUNT), dtype=np.float64)

        for row, index in enumerate(candidates):
            title_counts, abstract_counts = self.title_counts[index], self.abstract_counts[index]
            title_norm, abstract_norm, full_norm = self.length_norms[index]
            full_score = title_score = abstract_score = title_cover = abstract_cover = 0.0
            for term, idf, weight in terms:
                title_tf, abstract_tf = title_counts.get(term, 0), abstract_counts.get(term, 0)
                full_tf = title_tf + abstract_tf
                if full_tf:
                    full_score += weight * full_tf / (full_tf + full_norm)
                if title_tf:
                    title_score += weight * title_tf / (title_tf + title_norm)
                    title_cover += idf
                if abstract_tf:
                    abstract_score += weight * abstract_tf / (abstract_tf + abstract_norm)
                    abstract_cover += idf
            values[row] = (
                math.log1p(full_score),
                math.log1p(title_score),
                math.log1p(abstract_score),
                title_cover / total_idf,
                abstract_cover / total_idf,
                sum(phrase in self.title_text[index] for phrase in phrases) / max(1, len(phrases)),
                sum(phrase in self.abstract_text[index] for phrase in phrases) / max(1, len(phrases)),
                len(query_chars.intersection(self.title_chars[index])) / max(1, len(query_chars)),
            )
        return values


def _cache_path(cache_dir: Path, papers: list[Paper], train: list[Query]) -> Path:
    digest = hashlib.sha256(b"pairwise-bm25-v1")
    rows = (
        ((paper.uid, paper.title, paper.abstract) for paper in papers),
        ((query.post_id, query.text, query.gold or "") for query in train),
    )
    for group in rows:
        digest.update(b"\x00group\x00")
        for row in group:
            for value in row:
                encoded = value.encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "little"))
                digest.update(encoded)
    return cache_dir / f"pairwise-{digest.hexdigest()}.npy"


def _read_weights(path: Path) -> np.ndarray | None:
    try:
        with path.open("rb") as handle:
            weights = np.load(handle, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    if (
        isinstance(weights, np.ndarray)
        and weights.dtype == np.float64
        and weights.shape == (len(_REGULARIZATION), _FEATURE_COUNT)
        and np.isfinite(weights).all()
    ):
        return weights
    return None


def _save_weights(path: Path, weights: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            np.save(handle, weights, allow_pickle=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _pairwise_examples(
    index: FeatureIndex, bm25: BM25, papers: list[Paper], train: list[Query],
) -> np.ndarray:
    paper_index = {paper.uid: position for position, paper in enumerate(papers)}
    if not train or any(query.gold not in paper_index for query in train):
        raise ValueError("Reranker training requires labeled queries with gold IDs in the collection.")

    differences = np.empty((len(train) * len(_NEGATIVE_RANKS), _FEATURE_COUNT), dtype=np.float64)
    filled = 0
    for number, query in enumerate(train, start=1):
        positive = paper_index[query.gold]
        ranking = bm25.rank(query.text, _NEGATIVE_RANKS[-1] + 2)
        without_positive = [candidate for candidate in ranking if candidate != positive]
        negatives = [without_positive[rank] for rank in _NEGATIVE_RANKS if rank < len(without_positive)]
        rows = index.features(query.text, [positive, *negatives])
        differences[filled : filled + len(negatives)] = rows[0] - rows[1:]
        filled += len(negatives)
        if number % 2000 == 0 or number == len(train):
            print(f"Built pairwise examples for {number:,}/{len(train):,} training queries", flush=True)
    return differences[:filled]


def _fit_ridge_logistic(x: np.ndarray, regularization: float) -> np.ndarray:
    count, feature_count = x.shape
    weights = np.zeros(feature_count, dtype=np.float64)
    penalty = regularization * np.eye(feature_count)

    def loss(weights: np.ndarray) -> float:
        return float(np.logaddexp(0, -(x @ weights)).mean() + 0.5 * regularization * (weights @ weights))

    for _ in range(25):
        probability = 1.0 / (1.0 + np.exp(np.clip(x @ weights, -40, 40)))
        gradient = -(x.T @ probability) / count + regularization * weights
        if np.linalg.norm(gradient, ord=np.inf) < 1e-8:
            break
        curvature = probability * (1.0 - probability)
        hessian = (x.T @ (x * curvature[:, None])) / count + penalty
        step = np.linalg.solve(hessian, gradient)
        current_loss = loss(weights)
        rate = 1.0
        for _ in range(20):
            proposal = weights - rate * step
            if loss(proposal) < current_loss:
                weights = proposal
                break
            rate *= 0.5
        else:
            break
    return weights


def _weights(
    index: FeatureIndex, bm25: BM25, papers: list[Paper], train: list[Query], cache_dir: Path,
) -> dict[float, np.ndarray]:
    path = _cache_path(cache_dir, papers, train)
    weights = _read_weights(path)
    if weights is None:
        differences = _pairwise_examples(index, bm25, papers, train)
        if len(differences) == 0:
            raise ValueError("No positive and negative pairs are available for reranker training.")
        scales = np.sqrt(np.mean(np.square(differences), axis=0))
        scales[scales < 1e-12] = 1.0
        standardized = differences / scales
        print(f"Fitting pairwise logistic models on {len(differences):,} training pairs", flush=True)
        weights = np.vstack([_fit_ridge_logistic(standardized, value) / scales for value in _REGULARIZATION])
        _save_weights(path, weights)
    else:
        print("Loaded the cached pairwise models for this collection and training split", flush=True)
    return dict(zip(_REGULARIZATION, weights, strict=True))


def _unit_range(values: np.ndarray) -> np.ndarray:
    span = np.ptp(values)
    return (values - values.min()) / span if span > 0.0 else np.zeros_like(values)


def run(
    papers: list[Paper], queries: list[Query], *, train_queries: list[Query],
    variants: list[str] | None, cache_dir: Path, device: str | None, batch_size: int, profile: str,
) -> RunResult:
    if len(papers) < 5:
        raise ValueError("At least five distinct papers are required.")
    methods = _method_grid()
    if variants is not None:
        unknown = set(variants) - methods.keys()
        if unknown:
            raise ValueError(f"Unknown trained reranker methods: {', '.join(sorted(unknown))}")
        methods = {name: methods[name] for name in variants}
    if not methods:
        return RunResult(rankings={})

    print(f"Building the supervised reranker's BM25 index for {len(papers):,} papers", flush=True)
    bm25 = BM25([paper.text for paper in papers], k1=_K1, b=_B)
    needs_model = any(method.regularization is not None for method in methods.values())
    feature_index = FeatureIndex(papers, bm25) if needs_model else None
    weights = _weights(feature_index, bm25, papers, train_queries, cache_dir) if needs_model else {}
    rankings = {name: [] for name in methods}
    depths = sorted({method.depth for method in methods.values()} | {_DEPTH})
    candidate_sets = {f"bm25_at_{depth}": [] for depth in depths}
    paper_uids = [paper.uid for paper in papers]
    for number, query in enumerate(queries, start=1):
        candidates = bm25.rank(query.text, depths[-1])
        candidate_uids = [paper_uids[index] for index in candidates]
        for depth in depths:
            candidate_sets[f"bm25_at_{depth}"].append(candidate_uids[:depth])
        values = feature_index.features(query.text, candidates) if feature_index is not None else None
        learned = {value: values @ coef for value, coef in weights.items()}
        for name, method in methods.items():
            if method.regularization is None:
                rankings[name].append(candidate_uids[:5])
                continue
            scores = learned[method.regularization][:method.depth]
            if method.bm25_weight:
                bm25_scores = _unit_range(np.expm1(values[:method.depth, 0]))
                scores = (1.0 - method.bm25_weight) * _unit_range(scores) + method.bm25_weight * bm25_scores
            order = np.argsort(-scores, kind="stable")[:5]
            rankings[name].append([candidate_uids[position] for position in order])
        if number % 250 == 0 or number == len(queries):
            print(f"Reranked {number:,}/{len(queries):,} queries", flush=True)

    families = {name: method.family for name, method in methods.items() if method.family is not None}
    return RunResult(rankings=rankings, families=families, candidate_sets=candidate_sets)
