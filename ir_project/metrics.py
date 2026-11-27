def reciprocal_rank(gold: str, ranking: list[str], cutoff: int) -> float:
    for rank, uid in enumerate(ranking[:cutoff], start=1):
        if uid == gold:
            return 1.0 / rank
    return 0.0


def summarize(gold: list[str], rankings: list[list[str]]) -> dict[str, int | float | None]:
    pairs = list(zip(gold, rankings, strict=True))
    return {
        "queries": len(pairs),
        **{
            f"mrr_at_{k}": (sum(reciprocal_rank(uid, ranking, k) for uid, ranking in pairs) / len(pairs))
            if pairs else None
            for k in (1, 5)
        },
    }
