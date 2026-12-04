"""Fine-tune E5 with MultipleNegativesRankingLoss on (query, gold, BM25 hard negative) triples.

Usage: python -m src.train_dense --triples cache/train_triples_n1.jsonl
"""
import argparse

from sentence_transformers import InputExample, SentenceTransformer, losses
from sentence_transformers.datasets import NoDuplicatesDataLoader

from src.config import CACHE_DIR, DENSE_BASE, DENSE_FT_DIR, ensure_dirs, set_seed
from src.data import load_triples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", default=str(CACHE_DIR / "train_triples_n1.jsonl"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default=str(DENSE_FT_DIR))
    args = ap.parse_args()
    ensure_dirs()
    set_seed()

    rows = load_triples(args.triples)
    examples = [
        InputExample(texts=["query: " + r["query"], "passage: " + r["pos"], "passage: " + r["neg"]])
        for r in rows
    ]
    model = SentenceTransformer(DENSE_BASE)
    loader = NoDuplicatesDataLoader(examples, batch_size=args.batch)
    loss = losses.MultipleNegativesRankingLoss(model)
    warmup = int(0.1 * len(loader) * args.epochs)

    model.fit(
        train_objectives=[(loader, loss)],
        epochs=args.epochs,
        warmup_steps=warmup,
        optimizer_params={"lr": args.lr},
        output_path=args.out,
        show_progress_bar=True,
    )
    # Invalidate cached document embeddings of any previous fine-tuned model.
    for stale in CACHE_DIR.glob("docs_dense-ft_*.npy"):
        stale.unlink()
    print("Saved fine-tuned dense model to", args.out)


if __name__ == "__main__":
    main()
