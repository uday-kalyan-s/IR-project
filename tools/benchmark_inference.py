"""Time CPU retrieval on sampled dev tweets, without evaluating relevance.

Run from the repository root. Index construction and pairwise model fitting
are recorded separately from warm inference. No test files are opened.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
from collections import Counter
from functools import lru_cache

# Bound BLAS parallelism before importing NumPy for reproducible small batches.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from ir_project.data import COLLECTION, DEV, TRAIN, Query, read_papers, read_queries, read_predictions
from ir_project.experiment import normalized, rescored
from ir_project.field_feedback import FieldIndex, top_five
from ir_project import latent_semantic as latent
from ir_project import trained_reranker as pairwise
from ir_project.quantities import extract_quantities, match_quantities
from ir_project.rerank import select_evidence, sentences
from ir_project.retrieval import BM25, fuse_rankings, tokenize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/runtime/cpu.json")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.samples < 1 or args.repeats < 2:
        parser.error("Require positive samples and at least two repeats")

    papers = read_papers(args.data_dir / COLLECTION)
    # Deliberately retain only the ID and text columns; no dev gold is used.
    with (args.data_dir / DEV).open(encoding="utf-8-sig", newline="") as handle:
        queries = [Query(row["post_id"], row["tweet_text"])
                   for row in csv.DictReader(handle, delimiter="\t")]
    queries = random.Random(42).sample(queries, min(args.samples, len(queries)))
    texts = [paper.text for paper in papers]
    query_texts = [query.text for query in queries]
    report = dict(
        cpu=platform.processor(), platform=platform.platform(),
        numpy_version=np.__version__, python_version=platform.python_version(),
        blas_threads=1, paper_count=len(papers), samples=len(queries), seed=42,
        repeats=args.repeats, query_ids=[q.post_id for q in queries],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest()
                      for name in (COLLECTION, DEV, TRAIN)},
        setup_seconds={}, methods={},
    )
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        report["cpu"] = next((line.split(":", 1)[1].strip()
                              for line in cpuinfo.read_text().splitlines()
                              if line.startswith("model name")), report["cpu"])

    def setup(name, operation):
        start = time.perf_counter()
        result = operation()
        report["setup_seconds"][name] = time.perf_counter() - start
        return result

    def bench(name, operation):
        # Warm the full sampled workload, including any bounded evidence caches.
        operation()
        durations = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            rankings = operation()
            durations.append(time.perf_counter() - start)
            assert len(rankings) == len(queries)
            assert all(len(row) == 5 and len(set(row)) == 5 for row in rankings)
        median = statistics.median(durations)
        report["methods"][name] = dict(
            block_seconds=durations, median_seconds_per_query=median / len(queries),
            estimated_1446_query_seconds=median / len(queries) * 1446,
        )
        archive = {
            "bm25": "runs/nikilesh_runs/field-feedback/dev_bm25.tsv",
            "legacy_bm25": "runs/e5_neural/predictions/dev_bm25.tsv",
            "bm25f_title_3": "runs/nikilesh_runs/field-feedback/dev_bm25f_title_3.tsv",
            "bm25f_prf_title_3_alpha_0.15": "runs/nikilesh_runs/field-feedback/dev_bm25f_prf_title_3_alpha_0.15.tsv",
            "tfidf": "runs/nikilesh_runs/latent-semantic/dev_tfidf.tsv",
            "lsi_128": "runs/nikilesh_runs/latent-semantic/dev_lsi_128.tsv",
            "bm25_lsi_128_rrf_20": "runs/nikilesh_runs/latent-semantic/dev_bm25_lsi_128_rrf_20.tsv",
            "pairwise_blend_l2_0p1_bm25_0p5": "runs/nikilesh_runs/trained-reranker/dev_pairwise_blend_l2_0p1_bm25_0p5.tsv",
            "sentence": "runs/nikilesh_runs/quantity-evidence/dev_sentence.tsv",
            "sentence_quantity_0.2": "runs/nikilesh_runs/quantity-evidence/dev_sentence_quantity_0.2.tsv",
        }[name]
        if (ROOT / archive).exists():
            saved = read_predictions(ROOT / archive)
            matched = sum([papers[i].uid for i in row] == saved[q.post_id]
                          for q, row in zip(queries, rankings, strict=True))
            report["methods"][name]["archived_predictions_matched"] = matched
            report["methods"][name]["archive"] = archive
            if matched != len(queries):
                print(f"  Archive agreement: {matched}/{len(queries)}; inspect numerical/preprocessing differences.")
        print(f"{name}: {median / len(queries) * 1000:.3f} ms/query", flush=True)

    bm25 = setup("bm25_index", lambda: BM25(texts))
    bench("bm25", lambda: [bm25.rank(q, 5) for q in query_texts])

    # Import the older pipeline's distinct tokenizer and rank_bm25 implementation.
    spec = importlib.util.spec_from_file_location("legacy_bm25", ROOT / "neural-ir/src/bm25.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy_index = setup("legacy_bm25_index", lambda: legacy.BM25Index(texts))
    bench("legacy_bm25", lambda: legacy_index.topk(query_texts)[:, :5].tolist())

    fields = setup("bm25f_index", lambda: FieldIndex(papers, (3.0,)))

    def field_rank(feedback=False):
        rankings = []
        for query in query_texts:
            counts = Counter(tokenize(query))
            counts = {term: n for term, n in counts.items() if term in fields.vocabulary}
            total = sum(counts.values())
            scores = fields.score({term: n / total for term, n in counts.items()}, 3.0)
            ranking = top_five(scores)
            if feedback:
                expansion = fields.feedback_model(ranking, scores)
                if expansion:
                    ranking = top_five(0.85 * scores + 0.15 * fields.score(expansion, 3.0))
            rankings.append(ranking)
        return rankings

    bench("bm25f_title_3", field_rank)
    bench("bm25f_prf_title_3_alpha_0.15", lambda: field_rank(True))

    vectorizer = setup("tfidf_vocabulary", lambda: latent.Tfidf.fit(texts))
    matrix = setup("tfidf_document_matrix", lambda: vectorizer.transform(texts))
    transpose = setup("tfidf_postings", matrix.transpose)
    components, embeddings = setup("lsi_fit", lambda: latent._fit_lsi(matrix, transpose))
    bench("tfidf", lambda: latent._tfidf_rank(transpose, vectorizer.transform(query_texts), 5))

    def lsi_rank(hybrid=False):
        query_matrix = vectorizer.transform(query_texts)
        dense = latent._lsi_rank(embeddings, query_matrix.multiply_dense(components), 128,
                                 100 if hybrid else 5)
        if hybrid:
            return [fuse_rankings([bm25.rank(q, 100), d], 5, 20)
                    for q, d in zip(query_texts, dense, strict=True)]
        return dense

    bench("lsi_128", lsi_rank)
    bench("bm25_lsi_128_rrf_20", lambda: lsi_rank(True))

    features = setup("pairwise_features", lambda: pairwise.FeatureIndex(papers, bm25))
    train = read_queries(args.data_dir / TRAIN, labeled=True)
    # Cached weights are reused. A fresh checkout fits train-only weights once,
    # outside the timed inference blocks, as the production implementation does.
    weights = setup("pairwise_weights_load_or_fit", lambda: pairwise._weights(
        features, bm25, papers, train, ROOT / "runs/runtime/cache"))[0.1]

    def pair_rank():
        rankings = []
        for query in query_texts:
            candidates = bm25.rank(query, 30)
            values = features.features(query, candidates)
            scores = (0.5 * pairwise._unit_range(values @ weights)
                      + 0.5 * pairwise._unit_range(np.expm1(values[:, 0])))
            rankings.append([candidates[i] for i in np.argsort(-scores, kind="stable")[:5]])
        return rankings

    bench("pairwise_blend_l2_0p1_bm25_0p5", pair_rank)
    paper_sentences = setup("sentence_splitting", lambda: [sentences(p.abstract) for p in papers])
    document_quantities = lru_cache(maxsize=32768)(extract_quantities)

    def sentence_rank(quantity=False):
        rankings = []
        for query in query_texts:
            candidates = bm25.rank(query, 100)[:30]
            words = set(tokenize(query))
            cues = extract_quantities(query)
            relevance, bonuses = [], []
            for index in candidates:
                evidence = select_evidence(query, paper_sentences[index], bm25.idf)
                text = "\n".join(part for part in (papers[index].title, evidence) if part)
                relevance.append(sum(bm25.idf.get(term, 0.0)
                                     for term in sorted(words.intersection(tokenize(text)))))
                bonuses.append(match_quantities(cues, document_quantities(evidence)) if cues else 0.0)
            scores = [score + (0.2 * bonus if quantity else 0.0)
                      for score, bonus in zip(normalized(relevance), bonuses, strict=True)]
            rankings.append(rescored(candidates, scores))
        return rankings

    bench("sentence", sentence_rank)
    bench("sentence_quantity_0.2", lambda: sentence_rank(True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
