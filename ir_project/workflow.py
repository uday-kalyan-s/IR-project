"""Development, frozen prediction, and final reporting for Task 4b."""

from __future__ import annotations

import hashlib
import json
import tempfile
from importlib import import_module
from pathlib import Path
from time import perf_counter

from .data import COLLECTION, DEV, TEST, TRAIN, Paper, Query, read_papers, read_queries, write_predictions
from .metrics import summarize
from .project_types import RunResult


PROJECTS = {
    "field-feedback": "Field-aware BM25 and feedback",
    "latent-semantic": "Latent semantic retrieval",
    "trained-reranker": "Supervised pairwise reranking",
    "quantity-evidence": "Quantity and sentence evidence",
    "coil": "Contextualized exact match (COIL)",
    "deep-retrieval": "Deep Retrieval reimplementation",
    "learned-sparse": "Learned sparse retrieval (SPLADE)",
}
# These need PyTorch and large model downloads, so "all" leaves them out unless requested.
OPTIONAL_PROJECTS = {"coil", "deep-retrieval", "learned-sparse"}
# Projects that learn from the training split.
TRAINED_PROJECTS = {"trained-reranker", "deep-retrieval", "learned-sparse"}
OFFICIAL_COUNTS = {COLLECTION: 7_718, TRAIN: 12_853, DEV: 1_400, TEST: 1_446}
CONFIG_NAME = "dev_config.json"
MANIFEST_NAME = "prediction_manifest.json"
RESULTS_START = "<!-- BENCHMARK_RESULTS_START -->"
RESULTS_END = "<!-- BENCHMARK_RESULTS_END -->"


def write_text(path: Path, value: str) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(value.encode("utf-8"))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See README.md for the data setup and run commands.")
    return path


def check_count(dataset: str, name: str, rows: list) -> None:
    if dataset == "checkthat" and len(rows) != OFFICIAL_COUNTS[name]:
        raise ValueError(f"{name}: expected {OFFICIAL_COUNTS[name]:,} rows, found {len(rows):,}")


def check_gold(queries: list[Query], paper_ids: set[str], split: str) -> None:
    missing = {query.gold for query in queries} - paper_ids
    if missing:
        raise ValueError(f"{split} references {len(missing):,} paper IDs outside the collection")


def load_inputs(
    data_dir: Path, projects: list[str], dataset: str,
) -> tuple[list[Paper], list[Query], dict[str, str]]:
    corpus = require_file(data_dir / COLLECTION)
    papers = read_papers(corpus)
    check_count(dataset, COLLECTION, papers)
    signatures = {COLLECTION: sha256(corpus)}
    train = []
    if TRAINED_PROJECTS.intersection(projects):
        source = require_file(data_dir / TRAIN)
        train = read_queries(source, labeled=True)
        check_count(dataset, TRAIN, train)
        check_gold(train, {paper.uid for paper in papers}, TRAIN)
        signatures[TRAIN] = sha256(source)
    if "coil" in projects:
        from .coil import checkpoint_signature

        signatures["coil_checkpoint"] = checkpoint_signature()
    return papers, train, signatures


def run_method(
    project: str, papers: list[Paper], unlabeled: list[Query], train: list[Query],
    variants: list[str] | None, folder: Path, profile: str, device: str | None, batch_size: int,
    deep_profile: str = "small",
    *,
    deep_keep_hashtags: bool | None = None,
) -> RunResult:
    module = import_module(f".{project.replace('-', '_')}", __package__)
    options = {"keep_hashtags": deep_keep_hashtags} if project == "deep-retrieval" else {}
    return module.run(
        papers, unlabeled, train_queries=train if project in TRAINED_PROJECTS else [],
        variants=variants, cache_dir=folder / "cache", device=device, batch_size=batch_size,
        profile=deep_profile if project == "deep-retrieval" else profile,
        **options,
    )


def validate_rankings(
    rankings: dict[str, list[list[str]]], nqueries: int, paper_ids: set[str], variants: list[str] | None,
) -> None:
    if not rankings or (variants is not None and set(rankings) != set(variants)):
        raise ValueError("The retrieval method did not return the requested variants")
    for method, rows in rankings.items():
        if len(rows) != nqueries or any(
            len(row) != 5 or len(set(row)) != 5 or not paper_ids.issuperset(row) for row in rows
        ):
            raise ValueError(f"{method} must return five distinct collection paper IDs for every query")


def dev_report(result: RunResult, queries: list[Query]) -> dict:
    groups = {"all": list(range(len(queries)))}
    for name, mask in result.subgroups.items():
        if len(mask) != len(queries):
            raise ValueError(f"Invalid subgroup mask for {name}")
        groups[name] = [i for i, present in enumerate(mask) if present]
        groups[f"without_{name}"] = [i for i, present in enumerate(mask) if not present]
    gold = [query.gold for query in queries]
    recall = {
        label: sum(uid in row for uid, row in zip(gold, rows, strict=True)) / len(queries)
        for label, rows in result.candidate_sets.items()
    }
    return {
        "candidate_recall": recall,
        "methods": {
            method: {
                group: summarize([gold[i] for i in indices], [rows[i] for i in indices])
                for group, indices in groups.items()
            }
            for method, rows in result.rankings.items()
        },
    }


def dev_key(scores: dict) -> tuple[float, float]:
    return scores["mrr_at_5"], scores["mrr_at_1"]


def freeze(result: RunResult, report: dict) -> dict:
    leaders = {}
    for method in result.rankings:
        family = result.families.get(method, method)
        current = leaders.get(family)
        if current is None or dev_key(report["methods"][method]["all"]) > dev_key(report["methods"][current]["all"]):
            leaders[family] = method
    methods = list(leaders.values())
    selected = max(methods, key=lambda method: dev_key(report["methods"][method]["all"]))
    return {"methods": methods, "selected": selected}


def render_results(config: dict, dev: dict, test: dict | None = None) -> str:
    header = "| Project | Method | Dev MRR@1 | Dev MRR@5 |"
    alignment = "|---|---|---:|---:|"
    if test is not None:
        header += " Test MRR@1 | Test MRR@5 |"
        alignment += "---:|---:|"
    project, method = config["selected_project"], config["selected_method"]
    mode = "Synthetic smoke fixture" if config["dataset"] == "synthetic" else "CheckThat! 2025 Task 4b"
    rows = [
        f"Dataset: {mode}. Quantity profile: `{config['profile']}`."
        + (f" Deep Retrieval profile: `{config['deep_profile']}`." if "deep_profile" in config else ""),
        "",
        f"Selected on dev: **{PROJECTS[project]}** (`{method}`).",
        "",
        header,
        alignment,
    ]
    for project, entry in config["projects"].items():
        for method in entry["methods"]:
            scores = dev["projects"][project]["methods"][method]["all"]
            label = f"`{method}`"
            if method == entry["selected"]:
                label = f"**{label}**"
            row = f"| {PROJECTS[project]} | {label} | {scores['mrr_at_1']:.4f} | {scores['mrr_at_5']:.4f} |"
            if test is not None:
                scores = test["projects"][project][method]
                row += f" {scores['mrr_at_1']:.4f} | {scores['mrr_at_5']:.4f} |"
            rows.append(row)
    recalls = [
        f"{PROJECTS[project]} (`{label}`) {score:.4f}"
        for project, report in dev["projects"].items()
        for label, score in report["candidate_recall"].items()
    ]
    if recalls:
        rows.extend(["", f"Dev candidate recall: {', '.join(recalls)}."])
    return "\n".join(rows) + "\n"


def develop(
    data_dir: Path, output: Path, projects: list[str], profile: str, device: str | None, batch_size: int,
    *, dataset: str = "checkthat", deep_profile: str = "small",
) -> dict:
    if (output / CONFIG_NAME).exists():
        raise ValueError(f"Development is already frozen in {output}. Run predict there or choose a new output directory.")
    source = require_file(data_dir / DEV)
    queries = read_queries(source, labeled=True)
    check_count(dataset, DEV, queries)
    papers, train, signatures = load_inputs(data_dir, projects, dataset)
    paper_ids = {paper.uid for paper in papers}
    check_gold(queries, paper_ids, DEV)
    unlabeled = [Query(query.post_id, query.text) for query in queries]
    output.mkdir(parents=True, exist_ok=True)
    project_settings, reports, winning_rows = {}, {}, {}
    deep_keep_hashtags = deep_profile == "small"
    for project in projects:
        start = perf_counter()
        print(f"Dev: {PROJECTS[project]}", flush=True)
        directory = output / project
        directory.mkdir(exist_ok=True)
        result = run_method(
            project, papers, unlabeled, train, None, directory, profile, device, batch_size, deep_profile,
            deep_keep_hashtags=deep_keep_hashtags,
        )
        validate_rankings(result.rankings, len(queries), paper_ids, None)
        report = dev_report(result, queries)
        settings = freeze(result, report)
        for method in settings["methods"]:
            write_predictions(directory / f"dev_{method}.tsv", queries, result.rankings[method])
        winning_rows[project] = result.rankings[settings["selected"]]
        write_predictions(directory / "dev_predictions.tsv", queries, winning_rows[project])
        project_settings[project] = settings
        report["seconds"] = round(perf_counter() - start, 3)
        reports[project] = report

    def score_project(project: str) -> tuple[float, float]:
        method = project_settings[project]["selected"]
        return dev_key(reports[project]["methods"][method]["all"])

    selected = max(projects, key=score_project)
    config = {
        "schema": 1, "dataset": dataset, "profile": profile, "projects": project_settings,
        "selected_project": selected, "selected_method": project_settings[selected]["selected"],
        "inputs_sha256": {**signatures, DEV: sha256(source)},
    }
    if "deep-retrieval" in projects:
        config["deep_profile"] = deep_profile
        config["deep_keep_hashtags"] = deep_keep_hashtags
    dev = {"paper_count": len(papers), "train_queries": len(train), "dev_queries": len(queries), "projects": reports}
    write_predictions(output / "dev_predictions.tsv", queries, winning_rows[selected])
    write_json(output / "dev_metrics.json", dev)
    table = render_results(config, dev)
    write_text(output / "dev_results.md", table)
    write_json(output / CONFIG_NAME, config)
    print(table, flush=True)
    return config


def predict(data_dir: Path, output: Path, device: str | None, batch_size: int) -> None:
    if (output / MANIFEST_NAME).exists():
        raise ValueError(f"Test rankings are already frozen in {output}. Run the final scorer there.")
    config_path = require_file(output / CONFIG_NAME)
    config = read_json(config_path)
    if config.get("schema") != 1:
        raise ValueError(f"Unsupported development configuration in {config_path}")
    projects = config["projects"]
    source = require_file(data_dir / TEST)
    queries = read_queries(source, labeled=False)
    check_count(config["dataset"], TEST, queries)
    input_projects = list(projects)
    # Earlier SPLADE runs froze zero-shot variants without a training split.
    if "learned-sparse" in projects and TRAIN not in config["inputs_sha256"]:
        methods = projects["learned-sparse"]["methods"]
        if not any(method.startswith("splade_ft") for method in methods):
            input_projects.remove("learned-sparse")
    papers, train, signatures = load_inputs(data_dir, input_projects, config["dataset"])
    if any(config["inputs_sha256"].get(name) != signature for name, signature in signatures.items()):
        raise ValueError("The collection, training split, or COIL checkpoint changed since development. Use the frozen run's inputs.")
    paper_ids = {paper.uid for paper in papers}
    selected = config["selected_project"]
    for project, settings in projects.items():
        print(f"Predict: {PROJECTS[project]}", flush=True)
        directory = output / project
        methods = settings["methods"]
        result = run_method(
            project, papers, queries, train, methods, directory, config["profile"], device, batch_size,
            config.get("deep_profile", "small"),
            deep_keep_hashtags=config.get("deep_keep_hashtags", False),
        )
        validate_rankings(result.rankings, len(queries), paper_ids, methods)
        for method in methods:
            write_predictions(directory / f"test_{method}.tsv", queries, result.rankings[method])
        rows = result.rankings[settings["selected"]]
        write_predictions(directory / "test_predictions.tsv", queries, rows)
        if project == selected:
            write_predictions(output / "test_predictions.tsv", queries, rows)
    write_json(output / MANIFEST_NAME, {
        "dev_config_sha256": sha256(config_path), "test_queries_sha256": sha256(source),
        "queries": len(queries), "selected_predictions_sha256": sha256(output / "test_predictions.tsv"),
    })
    print(f"Saved {len(queries):,} frozen rankings to {output / 'test_predictions.tsv'}", flush=True)
