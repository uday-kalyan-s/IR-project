"""Train a cross-encoder with binary labels: gold pair = 1, hard negative pair = 0.

Usage: python -m src.train_rerank --triples cache/train_triples_n1.jsonl
"""
import argparse

from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader

from src.config import CACHE_DIR, CROSS_BASE, CROSS_FT_DIR, ensure_dirs, set_seed
from src.data import load_triples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", default=str(CACHE_DIR / "train_triples_n1.jsonl"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default=str(CROSS_FT_DIR))
    args = ap.parse_args()
    ensure_dirs()
    set_seed()

    rows = load_triples(args.triples)
    samples = []
    for r in rows:
        samples.append(InputExample(texts=[r["query"], r["pos"]], label=1.0))
        samples.append(InputExample(texts=[r["query"], r["neg"]], label=0.0))
    loader = DataLoader(samples, shuffle=True, batch_size=args.batch)

    ce = CrossEncoder(CROSS_BASE, num_labels=1, max_length=256)
    warmup = int(0.1 * len(loader) * args.epochs)
    ce.fit(
        train_dataloader=loader,
        epochs=args.epochs,
        warmup_steps=warmup,
        optimizer_params={"lr": args.lr},
        output_path=args.out,
        show_progress_bar=True,
    )
    print("Saved fine-tuned cross-encoder to", args.out)


if __name__ == "__main__":
    main()
