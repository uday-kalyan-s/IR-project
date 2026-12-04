# Scientific Claim Source Retrieval

This project ranks the five scientific papers most likely to be referenced by a tweet in CheckThat! 2025 Task 4b. The collection contains 7,718 CORD-19 papers. There are 12,853 labeled training tweets, 1,400 dev tweets, and 1,446 test tweets. Rankers return five distinct paper IDs per tweet.

## Submission

**Deep Retrieval small** is the submission choice because it ranked first on dev. [Submission predictions](runs/deep_retrieval_small/test_predictions.tsv)

## Methods

- **Deep Retrieval** combines BPE BM25 and dense INF-Retriever candidates, then reranks them with a cross-encoder. [Details](methods/deep_retrieval.md)
- **E5 neural pipeline** uses cosine retrieval and fine-tunes E5 on BM25 hard negatives. The selected hybrid uses reciprocal rank fusion (RRF).
- **SPLADE** uses learned sparse vocabulary weights. The selected variant combines zero-shot SPLADE with metadata-aware BM25.
- **Supervised pairwise reranking** learns from positive papers and hard negatives using field scores and lexical overlap, then blends its score with BM25.
- **COIL** scores exact token matches with contextual embeddings and fuses the full contextual ranker with BM25. [Details](methods/coil.md)
- **Field weighting** uses BM25F to weight the title and abstract separately. It also evaluates pseudo-relevance feedback.
- **Latent semantic retrieval** compares TF-IDF, truncated SVD, and rank fusion. Shared BM25 remained the dev choice.
- **Quantity and sentence evidence** compares sentence overlap and contextual quantity matches. Shared BM25 remained the dev choice.

## Results

Sorted by descending dev MRR@5. The table highlights dev-selected variants, the two BM25 baselines, the strongest LSI-based variant on dev, and the fine-tuned E5 ablation with the highest test score. Shared BM25 was the dev selection for the latent semantic and quantity experiments.

| Method | Variant | Dev MRR@5 | Test MRR@5 |
|---|---|---:|---:|
| Deep Retrieval small (submission) | `rerank` | 0.6981 | 0.5988 |
| E5 neural pipeline | `hybrid_ft` | 0.6850 | 0.5928 |
| SPLADE | `splade_meta_blend_0p6` | 0.6841 | 0.5829 |
| E5 dense ablation (highest test score) | `dense_ft` | 0.6645 | 0.6049 |
| Supervised pairwise reranking | `pairwise_blend_l2_0p1_bm25_0p5` | 0.6554 | 0.5438 |
| COIL | `bm25_coil_rrf_60` | 0.6519 | 0.5412 |
| Field weighting | `bm25f_title_3` | 0.6430 | 0.5349 |
| E5 pipeline BM25 baseline | `bm25` | 0.6353 | 0.5136 |
| Shared BM25 baseline | `bm25` | 0.6350 | 0.5191 |
| Latent semantic retrieval (BM25 + LSI) | `bm25_lsi_128_rrf_20` | 0.5443 | 0.4285 |

MRR@5 averages the reciprocal rank of the correct paper across tweets, with zero assigned when it falls outside the top five. Models use the train split when supervised. The shared workflow breaks dev MRR@5 ties using dev MRR@1. [Full ablations, candidate recall, and runtimes](runs/results.md)

<!-- BENCHMARK_RESULTS_START -->
<!-- BENCHMARK_RESULTS_END -->

## Reproduce or score the results

Start from the repository root with Python 3.10 or newer. The course files can be placed in `data/`. The shared workflow can also download them by stage. [Dataset and scorer](https://gitlab.com/checkthat_lab/clef2025-checkthat-lab/-/tree/main/task4/subtask_4b)

### Score the submitted predictions

```bash
python -m pip install -r requirements.txt
python fetch_data.py score --data-dir data
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --run-dir runs/deep_retrieval_small
```

`runs/test_predictions.tsv` belongs to the four-project CPU run. The submission link above points to the dev-selected system across all archived runs.

### Run the shared workflow

```bash
python -m pip install -r requirements.txt
python -m ir_project smoke
python -m ir_project full --output-dir reproduce
```

Use a fresh output directory for new runs. Add `--skip-download --data-dir data` to `full` when the official files are already present. The workflow also supports separate `dev` and `predict` stages. [Kaggle CPU and neural quantity notebook](run_on_kaggle.ipynb)

### Optional neural experiments

- **Quantity evidence with neural retrieval** uses E5-small for candidate retrieval and MiniLM for reranking. Install `requirements-neural.txt` and run `python -m ir_project full --project quantity-evidence --profile neural --device cuda --output-dir reproduce_quantity_neural`.
- **COIL** uses the authors' model class and an MS MARCO checkpoint. Set up the model with the commands below. [COIL implementation](https://github.com/luyug/COIL) · [Saved COIL report](runs/coil_runs/results.md)
- **Deep Retrieval** needs `requirements-deep.txt`. Run `python -m ir_project full --project deep-retrieval --device cuda --batch-size 8 --output-dir reproduce_deep_small`. The saved `small` run is the lightweight reimplementation. The optional `paper` profile uses a 7B retriever with LoRA and a larger reranker. [Profile differences](external/DeepRetrieval/NOTES.md)
- **SPLADE** needs `requirements-neural.txt` and PyTorch 2.6 or newer. Use the public Hugging Face checkpoint to replay the frozen run. A fresh dev run can train it again with `python -m ir_project dev --project learned-sparse --data-dir data --device cuda --batch-size 16 --output-dir reproduce_splade`. [Checkpoint and replay instructions](runs/splade_ft/reproduction/README.md)
- **E5 neural pipeline** runs from `neural-ir/` with its own requirements, model training, and scoring commands. [Neural pipeline instructions](neural-ir/README.md)

```bash
python -m pip install -r requirements-neural.txt
git clone https://github.com/luyug/COIL.git external/COIL/repo
git -C external/COIL/repo checkout 6d15679f9ddb8f29c814d19e674333511c45feb3
python fetch_coil.py
python -m ir_project full --project coil --device cuda --output-dir reproduce_coil
```

## Repository layout

| Path | Contents |
|---|---|
| [methods/](methods/) | Method write-ups with citations and architecture diagrams |
| [ir_project/](ir_project/) | Shared CPU and optional neural workflow |
| [neural-ir/](neural-ir/) | Independent E5 experiments, training scripts, and saved outputs |
| [runs/](runs/) | Frozen configurations, per-variant predictions, and results |
| [runs/splade_ft/reproduction/](runs/splade_ft/reproduction/) | Hugging Face checkpoint restore script and replay metadata |

## Team

Nikilesh Thotamsetty (24AI10012)
