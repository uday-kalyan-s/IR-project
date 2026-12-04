"""Produce top-5 predictions for one system on dev or test.

Dev: also scores against the dev labels and writes results/dev_<name>.json.
Test: only writes predictions. The gold file is scored separately with evaluate_4b.py, once.

Examples:
  python -m src.run --split dev --system bm25
  python -m src.run --split dev --system hybrid_ft_rerank --reranker models/cross-ft-hybrid --tag _v2
"""
import argparse
import json

import pandas as pd

from src.bm25 import BM25Index
from src.config import (
    CROSS_FT_DIR, DENSE_BASE, DENSE_FT_DIR, PRED_DIR, RERANK_DEPTH, RESULTS_DIR,
    RRF_K, TOP_K, ensure_dirs, set_seed,
)
from src.data import DATA_DIR, SPLIT_FILES, load_collection, load_queries
from src.fuse import rrf_fuse
from src.metrics import evaluate, recall_at_k, write_predictions

SYSTEMS = ["bm25", "dense_zs", "hybrid_zs", "dense_ft", "hybrid_ft", "hybrid_ft_rerank"]


def retrieve(system, col, queries, rrf_k, rerank_depth, reranker_path):
    if system == "bm25":
        return BM25Index(col.texts).topk(queries, TOP_K)

    from src.dense import DenseIndex      # imported only when needed
    from src.rerank import CrossReranker  # imported only when needed

    model = DENSE_BASE if "_zs" in system else str(DENSE_FT_DIR)
    if system.startswith("dense_"):
        return DenseIndex(model, col.texts).topk(queries, TOP_K)

    bm = BM25Index(col.texts).topk(queries, TOP_K)
    de = DenseIndex(model, col.texts).topk(queries, TOP_K)
    fused = rrf_fuse([bm, de], k=rrf_k, depth=TOP_K)
    if system == "hybrid_ft_rerank":
        ce = CrossReranker(reranker_path)
        return ce.rerank(queries, fused[:, :rerank_depth], col.texts)
    return fused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--rrf_k", type=int, default=RRF_K)
    ap.add_argument("--rerank_depth", type=int, default=RERANK_DEPTH)
    ap.add_argument("--reranker", default=str(CROSS_FT_DIR), help="cross-encoder folder")
    ap.add_argument("--tag", default="", help="suffix for output names, e.g. _v2")
    args = ap.parse_args()
    ensure_dirs()
    set_seed()

    name = args.system + args.tag
    col = load_collection()
    q = load_queries(args.split)
    ranked = retrieve(args.system, col, q["tweet_text"].tolist(),
                      args.rrf_k, args.rerank_depth, args.reranker)
    top5 = [[col.cord_ids[i] for i in row[:5]] for row in ranked]

    out = PRED_DIR / f"{args.split}_{name}.tsv"
    write_predictions(q["post_id"].tolist(), top5, out)
    print(f"Predictions written to {out}")

    if args.split == "dev":
        gold_df = pd.read_csv(DATA_DIR / SPLIT_FILES["dev"], sep="\t", dtype=str, keep_default_na=False)
        gold = dict(zip(gold_df["post_id"], gold_df["cord_uid"]))
        pred = dict(zip(q["post_id"], top5))
        cand = {pid: [col.cord_ids[i] for i in row] for pid, row in zip(q["post_id"], ranked)}
        metrics = evaluate(gold, pred)
        metrics[f"Recall@{ranked.shape[1]}"] = recall_at_k(gold, cand, ranked.shape[1])
        is_rerank = args.system == "hybrid_ft_rerank"
        result = {
            "system": name,
            "split": "dev",
            "config": {
                "dense_model": DENSE_BASE if "_zs" in args.system else str(DENSE_FT_DIR),
                "reranker": args.reranker if is_rerank else None,
                "rrf_k": args.rrf_k,
                "rerank_depth": args.rerank_depth if is_rerank else None,
                "top_k": TOP_K,
                "seed": 42,
            },
            "metrics": metrics,
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_DIR / f"dev_{name}.json", "w") as f:
            json.dump(result, f, indent=2)
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
    else:
        print("Test run done. Score once at the end with:")
        print(f"python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --pred {out}")


if __name__ == "__main__":
    main()