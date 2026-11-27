"""Compare sentence evidence and contextual quantity matching for claim retrieval."""

from pathlib import Path

from .data import Paper, Query
from .experiment import Settings, quantity_variant, run_experiment
from .project_types import RunResult


QUANTITY_WEIGHTS = (0.03, 0.06, 0.10, 0.20, 0.35)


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
    if profile == "cpu":
        settings = Settings(dense_model=None, cross_encoder=None)
        baselines = ["bm25", "sentence"]
        candidate_label = "bm25_top30"
    elif profile == "neural":
        settings = Settings()
        baselines = ["bm25", "dense", "hybrid", "whole_abstract", "sentence"]
        candidate_label = "hybrid_top30"
    else:
        raise ValueError(f"Unknown quantity evidence profile: {profile!r}")

    # The sentence baseline is the same system with quantity weight equal to zero.
    weight_by_variant = {quantity_variant(weight): weight for weight in QUANTITY_WEIGHTS}
    methods = baselines + list(weight_by_variant) if variants is None else variants
    unknown = set(methods) - set(baselines) - set(weight_by_variant)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown quantity evidence variants for the {profile} profile: {names}")

    result = run_experiment(
        papers,
        queries,
        settings,
        [weight_by_variant[name] for name in methods if name in weight_by_variant],
        cache_dir=cache_dir,
        device=device,
        batch_size=batch_size,
    )
    return RunResult(
        rankings={name: result.variants[name] for name in methods},
        families={name: "sentence_quantity" for name in methods if name in weight_by_variant},
        candidate_sets={candidate_label: result.candidates},
        subgroups={"has_quantity": result.has_quantity},
    )
