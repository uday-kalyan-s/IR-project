"""Mine hard negatives from the HYBRID candidate list (BM25 + dense), train split only.

Usage:
  python -m src.build_rerank_triples --n_neg 3 --depth 30
Writes cache/rerank_triples_n{n}_d{depth}.jsonl with rows {"query", "pos", "neg"},
the same format train_rerank.py already reads.
"""
import argparse
import json

import numpy as np

from src.bm25 import BM25Index
from src.config import CACHE_DIR, DENSE_FT_DIR, RRF_K, SEED, TOP_K, ensure_dirs, set_seed
from src.data import load_collection, load_queries
from src.dense import DenseIndex
from src.fuse import rrf_fuse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_neg", type=int, default=3)
    ap.add_argument("--depth", type=int, default=30)
    ap.add_argument("--dense", default=str(DENSE_FT_DIR),
                    help="dense model used for mining; default matches inference candidates")
    args = ap.parse_args()
    ensure_dirs()
    set_seed()

    col = load_collection()
    train = load_queries("train")
    queries = train["tweet_text"].tolist()
    cid_to_idx = {c: i for i, c in enumerate(col.cord_ids)}

    bm = BM25Index(col.texts).topk(queries, TOP_K)
    de = DenseIndex(args.dense, col.texts).topk(queries, TOP_K)
    cands = rrf_fuse([bm, de], k=RRF_K, depth=args.depth)

    rng = np.random.default_rng(SEED)
    out = CACHE_DIR / f"rerank_triples_n{args.n_neg}_d{args.depth}.jsonl"
    rows = 0
    with open(out, "w", encoding="utf-8") as f:
        for text, uid, cand in zip(queries, train["cord_uid"], cands):
            g = cid_to_idx[uid]
            pool = [int(d) for d in cand if int(d) != g]
            if not pool:
                continue
            k = min(args.n_neg, len(pool))
            for d in rng.choice(pool, size=k, replace=False):
                rec = {"query": text, "pos": col.texts[g], "neg": col.texts[int(d)]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows += 1
    print(f"Wrote {rows} triples to {out}")


if __name__ == "__main__":
    main()