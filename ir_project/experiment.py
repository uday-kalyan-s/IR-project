from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .data import Paper, Query
from .metrics import summarize
from .quantities import extract_quantities, match_quantities
from .rerank import PairScorer, select_evidence, sentences
from .retrieval import BM25, dense_rankings, fuse_rankings, tokenize


@dataclass(frozen=True)
class Settings:
    depth: int = 30
    retrieval_depth: int = 100
    dense_model: str | None = "intfloat/e5-small-v2"
    cross_encoder: str | None = "cross-encoder/ms-marco-MiniLM-L6-v2"
    max_length: int = 384

    def __post_init__(self) -> None:
        if not 5 <= self.depth <= self.retrieval_depth:
            raise ValueError("Require 5 <= depth <= retrieval_depth")
        if self.max_length < 32:
            raise ValueError("Cross-encoder input length must be at least 32")


@dataclass
class Rankings:
    variants: dict[str, list[list[str]]]
    candidates: list[list[str]]
    has_quantity: list[bool]


def quantity_variant(weight: float) -> str:
    return f"sentence_quantity_{weight:g}"


def normalized(scores: list[float]) -> list[float]:
    low, high = min(scores), max(scores)
    if high == low:
        return [0.0] * len(scores)
    return [(score - low) / (high - low) for score in scores]


def rescored(candidates: list[int], scores: list[float]) -> list[int]:
    # A stable sort retains candidate order for ties.
    ordered = sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])
    return [index for index, _ in ordered[:5]]


def run_experiment(
    papers: list[Paper],
    queries: list[Query],
    settings: Settings,
    weights: list[float],
    *,
    cache_dir: Path,
    device: str | None,
    batch_size: int,
) -> Rankings:
    texts = [paper.text for paper in papers]
    query_texts = [query.text for query in queries]
    print(f"Building BM25 index for {len(papers):,} papers", flush=True)
    bm25 = BM25(texts)
    lexical = [bm25.rank(text, settings.retrieval_depth) for text in query_texts]
    variants = defaultdict(list, bm25=[ranking[:5] for ranking in lexical])
    if settings.dense_model:
        print(f"Encoding queries and papers with {settings.dense_model}", flush=True)
        dense = dense_rankings(
            texts, query_texts, model_name=settings.dense_model, depth=settings.retrieval_depth,
            device=device, batch_size=batch_size, cache_dir=cache_dir,
        )
        candidates = [
            fuse_rankings([sparse, semantic], settings.depth)
            for sparse, semantic in zip(lexical, dense, strict=True)
        ]
        variants["dense"] = [ranking[:5] for ranking in dense]
        variants["hybrid"] = [ranking[:5] for ranking in candidates]
    else:
        candidates = [ranking[:settings.depth] for ranking in lexical]

    paper_sentences = [sentences(paper.abstract) for paper in papers]
    scorer = PairScorer(settings.cross_encoder, device, batch_size, settings.max_length) if settings.cross_encoder else None
    document_quantities = lru_cache(maxsize=32768)(extract_quantities)
    query_quantities = [extract_quantities(text) for text in query_texts]
    matched_query = [bool(quantities) for quantities in query_quantities]

    block_size = 64
    for start in range(0, len(queries), block_size):
        end = min(start + block_size, len(queries))
        full_pairs = []
        sentence_pairs = []
        bonuses = []
        lexical_scores = []
        for query, cues, ranking in zip(query_texts[start:end], query_quantities[start:end], candidates[start:end], strict=True):
            query_words = set(tokenize(query))
            for index in ranking:
                paper = papers[index]
                evidence = select_evidence(query, paper_sentences[index], bm25.idf)
                title_and_evidence = "\n".join(part for part in (paper.title, evidence) if part)
                if scorer is None:
                    overlap = query_words.intersection(tokenize(title_and_evidence))
                    lexical_scores.append(sum(bm25.idf.get(term, 0.0) for term in sorted(overlap)))
                else:
                    full_pairs.append((query, texts[index]))
                    sentence_pairs.append((query, title_and_evidence))
                bonuses.append(match_quantities(cues, document_quantities(evidence)) if cues else 0.0)

        full_scores = scorer.score(full_pairs) if scorer is not None else []
        sentence_scores = scorer.score(sentence_pairs) if scorer is not None else lexical_scores
        offset = 0
        for ranking in candidates[start:end]:
            next_offset = offset + len(ranking)
            if scorer is not None:
                variants["whole_abstract"].append(rescored(ranking, full_scores[offset:next_offset]))
            relevance = normalized(sentence_scores[offset:next_offset])
            variants["sentence"].append(rescored(ranking, relevance))
            for weight in weights:
                augmented = [
                    score + weight * bonus
                    for score, bonus in zip(relevance, bonuses[offset:next_offset], strict=True)
                ]
                variants[quantity_variant(weight)].append(rescored(ranking, augmented))
            offset = next_offset
        print(f"Reranked {end:,}/{len(queries):,} queries", flush=True)

    def ids(rows: list[list[int]]) -> list[list[str]]:
        return [[papers[index].uid for index in row] for row in rows]

    return Rankings({name: ids(rows) for name, rows in variants.items()}, ids(candidates), matched_query)


def dev_metrics(run: Rankings, queries: list[Query], depth: int) -> dict:
    gold = [query.gold for query in queries]
    groups = {
        "all": list(range(len(gold))),
        "quantity": [i for i, present in enumerate(run.has_quantity) if present],
        "other": [i for i, present in enumerate(run.has_quantity) if not present],
    }
    return {
        "candidate_depth": depth,
        "candidate_recall": sum(uid in candidates for uid, candidates in zip(gold, run.candidates, strict=True)) / len(gold),
        "methods": {
            name: {
                group: summarize([gold[i] for i in indices], [rankings[i] for i in indices])
                for group, indices in groups.items()
            }
            for name, rankings in run.variants.items()
        },
    }
