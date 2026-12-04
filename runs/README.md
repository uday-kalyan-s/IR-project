# Runs

Each folder is one frozen run. [results.md](results.md) ranks every method across all runs.

- **Shared workflow runs** ([nikilesh_runs/](nikilesh_runs/), [coil/](coil/), [deep_retrieval_small/](deep_retrieval_small/), [splade_zeroshot/](splade_zeroshot/), [splade_ft/](splade_ft/)): config, metrics, manifest, `results.md`, selected predictions, plus one subfolder per project with per-variant `dev_*.tsv` and `test_*.tsv`.
- **[e5_neural/](e5_neural/)**: outputs of the separate [neural-ir/](../neural-ir/) pipeline, with `predictions/` and `results/` subfolders.
- **[e5_bge_budget/](e5_bge_budget/)** (current submission): Kaggle E5 + BM25 + BGE run with per-variant `dev_*.tsv`, `test_predictions.tsv`, configs, timing, and `plots/`. See its [README](e5_bge_budget/README.md).
