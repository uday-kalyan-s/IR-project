"""Mine BM25 hard negatives from the TRAIN split only.

Writes one JSON line per (tweet, negative): {"query", "pos", "neg"}.
Positive is always the gold paper. Negatives come from BM25 ranks 1..pool, gold removed.

Usage: python -m src.build_negatives --n_neg 1
"""
import argparse
import json

import numpy as np

from src.bm25 import BM25Index
from src.config import CACHE_DIR, SEED, ensure_dirs, set_seed
from src.data import load_collection, load_queries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_neg", type=int, default=1)
    ap.add_argument("--pool", type=int, default=30)
    args = ap.parse_args()
    ensure_dirs()
    set_seed()

    col = load_collection()
    train = load_queries("train")
    cid_to_idx = {c: i for i, c in enumerate(col.cord_ids)}
    tops = BM25Index(col.texts).topk(train["tweet_text"].tolist(), k=args.pool)

    rng = np.random.default_rng(SEED)
    out = CACHE_DIR / f"train_triples_n{args.n_neg}.jsonl"
    rows = 0
    with open(out, "w", encoding="utf-8") as f:
        for text, uid, top in zip(train["tweet_text"], train["cord_uid"], tops):
            g = cid_to_idx[uid]
            pool = [int(d) for d in top if int(d) != g]
            if not pool:
                continue
            picks = rng.choice(pool, size=min(args.n_neg, len(pool)), replace=False)
            for d in picks:
                rec = {"query": text, "pos": col.texts[g], "neg": col.texts[int(d)]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows += 1
    print(f"Wrote {rows} triples to {out}")


if __name__ == "__main__":
    main()
