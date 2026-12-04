"""MRR@k and Recall@k, matching evaluate_4b.py."""
import pandas as pd


def mrr_at_k(gold: dict, pred: dict, k: int) -> float:
    total = 0.0
    for pid, uid in gold.items():
        ranked = pred.get(pid, [])[:k]
        total += 1.0 / (ranked.index(uid) + 1) if uid in ranked else 0.0
    return total / len(gold)


def recall_at_k(gold: dict, pred: dict, k: int) -> float:
    hits = sum(1 for pid, uid in gold.items() if uid in pred.get(pid, [])[:k])
    return hits / len(gold)


def evaluate(gold: dict, pred: dict) -> dict:
    return {
        "MRR@1": mrr_at_k(gold, pred, 1),
        "MRR@5": mrr_at_k(gold, pred, 5),
        "Recall@5": recall_at_k(gold, pred, 5),
    }


def write_predictions(post_ids, top5, path) -> None:
    df = pd.DataFrame({"post_id": post_ids, "preds": [str(list(x)) for x in top5]})
    df.to_csv(path, sep="\t", index=False)
