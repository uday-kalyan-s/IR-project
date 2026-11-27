"""Score frozen predictions with the Task 4b reciprocal-rank metric."""

import argparse
from pathlib import Path

from ir_project.data import Query, read_predictions, read_queries
from ir_project.metrics import reciprocal_rank, summarize
from ir_project.workflow import (
    CONFIG_NAME, MANIFEST_NAME, RESULTS_END, RESULTS_START, read_json, render_results, sha256, write_json, write_text,
)


def verified_predictions(path: Path, ids: set[str]) -> dict[str, list[str]]:
    predictions = read_predictions(path)
    if set(predictions) != ids or any(len(row) != 5 or len(set(row)) != 5 for row in predictions.values()):
        raise ValueError(f"{path} must contain five distinct predictions for every test post ID")
    return predictions


def score_run(gold_file: Path, run_dir: Path, readme: Path | None = None) -> dict:
    config_path = run_dir / CONFIG_NAME
    config = read_json(config_path)
    manifest = read_json(run_dir / MANIFEST_NAME)
    selected_path = run_dir / "test_predictions.tsv"
    if manifest["dev_config_sha256"] != sha256(config_path) or manifest["selected_predictions_sha256"] != sha256(selected_path):
        raise ValueError("The development configuration or selected predictions changed after test prediction")
    readme_text = None
    if readme is not None:
        if config["dataset"] != "checkthat":
            raise ValueError("Only the official dataset can populate the README results")
        readme_text = readme.read_text(encoding="utf-8")
        if readme_text.count(RESULTS_START) != 1 or readme_text.count(RESULTS_END) != 1:
            raise ValueError(f"Missing or repeated benchmark results markers in {readme}")

    queries = read_queries(gold_file, labeled=True)
    ids = {query.post_id for query in queries}
    if len(ids) != manifest["queries"]:
        raise ValueError(f"Expected {manifest['queries']:,} test gold rows, found {len(ids):,}")
    selected_predictions = verified_predictions(selected_path, ids)
    gold = [query.gold for query in queries]
    selected_project, selected_method = config["selected_project"], config["selected_method"]
    test = {"test_queries": len(queries), "projects": {}}
    for project, settings in config["projects"].items():
        methods = {}
        for method in settings["methods"]:
            predictions = verified_predictions(run_dir / project / f"test_{method}.tsv", ids)
            if (project, method) == (selected_project, selected_method) and predictions != selected_predictions:
                raise ValueError("The submission file differs from the method selected on development data")
            methods[method] = summarize(gold, [predictions[query.post_id] for query in queries])
        test["projects"][project] = methods

    table = render_results(config, read_json(run_dir / "dev_metrics.json"), test)
    if readme_text is not None:
        before, _, content = readme_text.partition(RESULTS_START)
        _, _, after = content.partition(RESULTS_END)
        if RESULTS_END in before:
            raise ValueError(f"Benchmark results markers are out of order in {readme}")
        write_text(readme, f"{before}{RESULTS_START}\n\n{table}\n{RESULTS_END}{after}")
    write_json(run_dir / "test_metrics.json", test)
    write_text(run_dir / "results.md", table)
    print(table, flush=True)
    return test


def single_score(gold_file: Path, prediction_file: Path) -> None:
    queries: list[Query] = read_queries(gold_file, labeled=True)
    preds = read_predictions(prediction_file)
    missing = sum(query.post_id not in preds for query in queries)
    if missing:
        print(f"WARNING: {missing:,} tweets have no prediction (scored 0)")
    for cutoff in (1, 5, 10):
        score = sum(reciprocal_rank(query.gold, preds.get(query.post_id, []), cutoff) for query in queries) / len(queries)
        print(f"MRR@{cutoff}: {score:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--pred", type=Path, help="score one Task 4b prediction TSV")
    targets.add_argument("--run-dir", type=Path, help="score every ablation frozen on dev")
    parser.add_argument("--readme", type=Path, help="update the README results between its benchmark markers")
    args = parser.parse_args()
    if args.readme is not None and args.run_dir is None:
        parser.error("--readme requires --run-dir")
    try:
        if args.run_dir is not None:
            score_run(args.gold, args.run_dir, args.readme)
        else:
            single_score(args.gold, args.pred)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
