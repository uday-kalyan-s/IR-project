"""Field-aware BM25 and pseudo relevance feedback for scientific claims."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data import Paper, Query
from .project_types import RunResult
from .retrieval import BM25, tokenize


TITLE_WEIGHTS = (1.0, 2.0, 3.0)
FEEDBACK_WEIGHTS = (0.15, 0.30, 0.45)
FEEDBACK_DOCS = 5
FEEDBACK_TERMS = 12

FIELD_VARIANTS = {f"bm25f_title_{weight:g}": weight for weight in TITLE_WEIGHTS}
FEEDBACK_VARIANTS = {
    f"bm25f_prf_title_{title:g}_alpha_{alpha:g}": (title, alpha)
    for title in TITLE_WEIGHTS
    for alpha in FEEDBACK_WEIGHTS
}
STOP_TERMS = frozenset(
    "about also and are been but can could did does down for from had has have her him how "
    "into its may more most new not now off one only our out over per said see she should "
    "some than that the their them then there these they this those through too under upon "
    "use used using very was were what when where which who will with would you your http https www".split()
)


class FieldIndex:
    def __init__(self, papers: list[Paper], title_weights: tuple[float, ...]):
        title_counts = [Counter(tokenize(paper.title)) for paper in papers]
        abstract_counts = [Counter(tokenize(paper.abstract)) for paper in papers]
        title_lengths = np.asarray([sum(counts.values()) for counts in title_counts])
        abstract_lengths = np.asarray([sum(counts.values()) for counts in abstract_counts])
        title_norm = 0.7 + 0.3 * title_lengths / (title_lengths.mean() or 1.0)
        abstract_norm = 0.25 + 0.75 * abstract_lengths / (abstract_lengths.mean() or 1.0)

        counts_by_term = defaultdict(list)
        for index, (title, abstract) in enumerate(zip(title_counts, abstract_counts, strict=True)):
            for term in title.keys() | abstract.keys():
                counts_by_term[term].append((index, title.get(term, 0), abstract.get(term, 0)))

        self.size = len(papers)
        self.postings: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {weight: {} for weight in title_weights}
        self.feedback_vocabulary: set[str] = set()
        self.documents = [title + abstract for title, abstract in zip(title_counts, abstract_counts, strict=True)]
        self.document_lengths = title_lengths + abstract_lengths
        self.vocabulary = set(counts_by_term)
        for term, counts in counts_by_term.items():
            indices, title_tf, abstract_tf = np.asarray(counts, dtype=np.intp).T
            title_tf = title_tf / title_norm[indices]
            abstract_tf = abstract_tf / abstract_norm[indices]
            df = len(indices)
            idf = math.log1p((self.size - df + 0.5) / (df + 0.5))
            for weight in title_weights:
                # BM25F combines normalized field counts before saturation with k1 = 1.2.
                frequency = weight * title_tf + abstract_tf
                self.postings[weight][term] = indices, idf * 2.2 * frequency / (1.2 + frequency)
            if df * 2 <= self.size and len(term) >= 3 and term not in STOP_TERMS and any(c.isalpha() for c in term):
                self.feedback_vocabulary.add(term)

    def score(self, model: dict[str, float], title_weight: float) -> np.ndarray:
        scores = np.zeros(self.size)
        postings = self.postings[title_weight]
        for term, weight in model.items():
            found = postings.get(term)
            if found is not None:
                indices, contribution = found
                scores[indices] += weight * contribution
        return scores

    def feedback_model(self, initial: list[int], scores: np.ndarray) -> dict[str, float]:
        model: dict[str, float] = defaultdict(float)
        for rank, index in enumerate(initial[:FEEDBACK_DOCS], start=1):
            if scores[index] <= 0.0:
                break
            term_scale = 1.0 / (rank * self.document_lengths[index])
            for term, count in self.documents[index].items():
                if term in self.feedback_vocabulary:
                    model[term] += count * term_scale
        best = sorted(model.items(), key=lambda item: (-item[1], item[0]))[:FEEDBACK_TERMS]
        total = math.fsum(value for _, value in best)
        return {term: value / total for term, value in best}


def top_five(scores: np.ndarray) -> list[int]:
    return np.argsort(-scores, kind="stable")[:5].tolist()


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
    families = {name: "bm25f" for name in FIELD_VARIANTS}
    families.update({name: "bm25f_prf" for name in FEEDBACK_VARIANTS})
    methods = ["bm25", *families] if variants is None else variants
    rankings: dict[str, list[list[str]]] = {name: [] for name in methods}
    by_title_weight: dict[float, list[tuple[str, float]]] = defaultdict(list)
    for name in methods:
        if name in FIELD_VARIANTS:
            by_title_weight[FIELD_VARIANTS[name]].append((name, 0.0))
        elif name in FEEDBACK_VARIANTS:
            title, alpha = FEEDBACK_VARIANTS[name]
            by_title_weight[title].append((name, alpha))
        elif name != "bm25":
            raise ValueError(f"Unknown field-feedback variant: {name}")

    if len(papers) < 5:
        raise ValueError("Field feedback requires at least five distinct papers.")
    print(f"Building field feedback indexes for {len(papers):,} papers", flush=True)
    bm25 = BM25([paper.text for paper in papers]) if "bm25" in rankings else None
    field_index = FieldIndex(papers, tuple(by_title_weight)) if by_title_weight else None
    uses_feedback = {
        weight: any(alpha for _, alpha in methods_for_weight)
        for weight, methods_for_weight in by_title_weight.items()
    }
    uids = [paper.uid for paper in papers]

    for i, query in enumerate(queries, start=1):
        if bm25 is not None:
            rankings["bm25"].append([uids[index] for index in bm25.rank(query.text, 5)])
        if field_index is not None:
            query_counts = Counter(tokenize(query.text))
            known_counts = {term: count for term, count in query_counts.items() if term in field_index.vocabulary}
            total = sum(known_counts.values())
            model = {term: count / total for term, count in known_counts.items()}
            for title, methods_for_weight in by_title_weight.items():
                original = field_index.score(model, title)
                initial = top_five(original)
                expansion = None
                if uses_feedback[title]:
                    feedback = field_index.feedback_model(initial, original)
                    if feedback:
                        expansion = field_index.score(feedback, title)
                for name, alpha in methods_for_weight:
                    ranking = initial
                    if alpha and expansion is not None:
                        ranking = top_five((1.0 - alpha) * original + alpha * expansion)
                    rankings[name].append([uids[index] for index in ranking])
        if i % 250 == 0 or i == len(queries):
            print(f"Ranked {i:,}/{len(queries):,} queries with field feedback", flush=True)

    return RunResult(rankings=rankings, families={name: families[name] for name in methods if name in families})
