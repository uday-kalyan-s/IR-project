# Scientific Claim Source Retrieval

This project ranks the five scientific papers most likely to be referenced by a tweet in CheckThat! 2025 Task 4b. The collection contains 7,718 CORD-19 papers. There are 12,853 labeled training tweets, 1,400 dev tweets, and 1,446 test tweets. Rankers return five distinct paper IDs per tweet.

## Submission

**E5-base + BM25 + BGE** is the current dev-selected system, with **0.6450
MRR@1** and **0.7031 MRR@5** on the 1,400 development tweets. Its
[frozen test predictions](runs/e5_bge_budget/test_predictions.tsv) contain five
distinct paper IDs for each of the 1,446 test tweets. Final scoring of these
frozen predictions gives **0.5477 test MRR@1** and **0.6120 test MRR@5**.
[Saved scorer output](runs/e5_bge_budget/test_score.txt)

The successful run finished in **51.3 minutes** on one Tesla T4, including
**12.4 minutes** of E5 training. These timings exclude earlier failed attempts.
[Run report and artifacts](runs/e5_bge_budget/README.md) ·
[Previously scored Deep Retrieval predictions](runs/deep_retrieval_small/test_predictions.tsv)

## Methods

- **Deep Retrieval** combines BPE BM25 and dense INF-Retriever candidates, then reranks them with a cross-encoder. [Details](methods/deep_retrieval.md)
- **E5 neural pipeline** uses cosine retrieval and fine-tunes E5 on BM25 hard negatives. The selected hybrid uses reciprocal rank fusion (RRF).
- **E5 + BGE budget experiment** fine-tunes E5-base for one epoch with hard negatives and masks repeated-gold false negatives. Dev selects BM25/E5 fusion followed by BGE-M3 reranking at depth 20, blended equally with the initial ranks. [Settings and protocol](remote_training/README.md)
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
| E5 + BM25 + BGE (current submission) | `hybrid_trained_rerank_d20_w0.5` | 0.7031 | 0.6120 |
| Deep Retrieval small (previous scored submission) | `rerank` | 0.6981 | 0.5988 |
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

### New E5-base + BM25 + BGE run

The retriever starts from `intfloat/e5-base-v2` and trains for one epoch on all
12,853 training tweets using one BM25 hard negative per tweet and in-batch
negatives. Other documents sharing a query's gold paper are masked to prevent
false negatives. Training uses batch size 8, maximum input length 384, AdamW at
`1e-5`, 10% warmup followed by linear decay, FP16 model computation with an FP32
contrastive loss, and seed 42. All **1,607 optimizer steps** completed.

BM25 and E5 each retrieve 100 candidates. Their reciprocal rank fusion uses
`k=60`. The strongest retrieval variant on dev supplies the first 40 candidates
to the pretrained `BAAI/bge-reranker-v2-m3`, which runs in FP16 with a 512-token
limit and batch size 8. Reusing these scores, dev compares reranking depths
10, 20, and 40 and BGE rank weights 0.5 and 1.0. The selected variant reranks
**20 candidates** and combines the retrieval and BGE reciprocal ranks with
**equal weight**. The BGE model is used with released weights and is not
fine-tuned in this run.

| Variant | Dev MRR@1 | Dev MRR@5 |
|---|---:|---:|
| BM25 | 0.5871 | 0.6350 |
| E5 pretrained | 0.5443 | 0.6029 |
| BM25 + pretrained E5 | 0.6050 | 0.6639 |
| E5 trained | 0.5907 | 0.6532 |
| BM25 + trained E5 | 0.6350 | 0.6925 |
| BGE depth 10, rank weight 0.5 | 0.6414 | 0.7018 |
| BGE depth 10, rank weight 1.0 | 0.6414 | 0.6972 |
| **BGE depth 20, rank weight 0.5 (selected)** | **0.6450** | **0.7031** |
| BGE depth 20, rank weight 1.0 | 0.6371 | 0.6949 |
| BGE depth 40, rank weight 0.5 | 0.6414 | 0.7006 |
| BGE depth 40, rank weight 1.0 | 0.6350 | 0.6917 |

The selected method improves dev MRR@5 by **0.0681** over BM25 and **0.0105**
over BM25 + trained E5. It exceeds the previous best recorded dev result,
Deep Retrieval small at 0.6981, by **0.0050**. In this run, keeping part of the
retrieval ranking consistently outperforms pure BGE reranking at the same
depth.

| Frozen selected system | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| E5 + BM25 + BGE, depth 20, rank weight 0.5 | 0.6450 | 0.7031 | 0.5477 | 0.6120 |

The frozen system was scored once after development finished. Its test MRR@5
improves on the previously scored Deep Retrieval small submission (0.5988) by
**0.0132**. The other variants in the new experiment were evaluated on dev only.
[Final test metrics and artifact hashes](runs/e5_bge_budget/test_metrics.json)

Training and hard-negative mining use train labels only. Model selection,
reranking depth, and blend weight use dev only. Open weights run directly on
Kaggle, with no LLM inference APIs. Test predictions were generated only after
the dev choice was frozen. All 11 saved dev scores were independently
recomputed, and the selected configuration and test prediction hashes were
verified after download and again before final scoring. Test gold was downloaded
only for that final scoring step; no model or ranking settings were changed
after seeing the test score. [Frozen selection](runs/e5_bge_budget/selection.json) ·
[Training record](runs/e5_bge_budget/training.json) ·
[Runtime record](runs/e5_bge_budget/job_status.json)

### Runtime and inference estimates

Times below come from the successful run on **one Tesla T4**, using E5 batch
size 16 at 384 tokens and BGE FP16 batch size 8 at 512 tokens. Training batch
size is 8. The saved event log provides repeated timing intervals, so no extra
GPU run or test scoring was needed.

| Stage | Workload | Time | Basis |
|---|---|---:|---|
| Full experiment | Setup, training, dev selection, and test prediction | **51.3 min** | Measured job runtime |
| E5 fine-tuning | 12,853 tweets, one epoch / 1,607 steps | **12.4 min** | Measured training runtime |
| Encode paper collection | 7,718 papers, trained E5 | **~2.7 min** | Observed test-stage encoding |
| Encode test queries | 1,446 tweets, trained E5 | **~4.6 sec** | Observed batched encoding |
| BGE reranking, depth 40 | 1,400 dev tweets / 56,000 pairs | **~18.9 min** | Extrapolated from logged progress intervals |
| BGE reranking, selected depth 20 | 1,446 test tweets / 28,920 pairs | **~9.7 min** | Extrapolated from logged progress intervals |
| Complete test prediction stage | Reload models, rebuild paper embeddings, retrieve, rerank, save predictions | **~12.6 min** | Observed from frozen selection to saved predictions |
| BGE throughput, selected depth 20 | Per tweet, averaged across batches | **~0.40 sec/tweet (~2.49 tweets/sec)** | Four timed blocks of 320 tweets |

The per-tweet number describes **batch-amortized BGE throughput**, rather than
the latency of an individual interactive request. It excludes E5 encoding,
lexical retrieval, model loading, and document indexing. At that throughput,
the BGE stage alone would take approximately 4 seconds for 10 tweets,
40 seconds for 100, or 6.7 minutes for 1,000, subject to text length and batching.

The current script rebuilds paper embeddings for each prediction stage, so the
2.7-minute collection encoding is a per-stage cost. Queue time and previous
failed attempts are excluded; package/model downloads are included in the full
experiment time. Encoding durations use log boundaries and are approximate.
[Timing measurements, intervals, and derivation](runs/e5_bge_budget/timing.json)

### Plots

![Development ablations for the completed E5 and BGE experiment](runs/e5_bge_budget/plots/dev_ablations.png)

![Development MRR@5 by BGE reranking depth and rank weight](runs/e5_bge_budget/plots/reranking_grid.png)

[Training loss](runs/e5_bge_budget/plots/training_loss.png) ·
[Correct-paper rank distribution on dev](runs/e5_bge_budget/plots/dev_rank_distribution.png) ·
[Selected system on dev and test](runs/e5_bge_budget/plots/selected_dev_test.png) ·
[All PNG/PDF figures and CSV data](runs/e5_bge_budget/plots/)

<!-- BENCHMARK_RESULTS_START -->
<!-- BENCHMARK_RESULTS_END -->

## Reproduce or score the results

Start from the repository root with Python 3.10 or newer. The course files can be placed in `data/`. The shared workflow can also download them by stage. [Dataset and scorer](https://gitlab.com/checkthat_lab/clef2025-checkthat-lab/-/tree/main/task4/subtask_4b)

### Reproduce the new Kaggle experiment

From the VS Code terminal, with Kaggle authentication configured:

```bash
uv venv --python 3.11 .venv-kaggle
uv pip install --python .venv-kaggle/bin/python 'kaggle==2.2.5' six
python tools/kaggle_remote.py push --config remote_training/hybrid_bge.json
python tools/kaggle_remote.py logs --follow
python tools/kaggle_remote.py outputs --output kaggle-output/reproduction
```

The launcher submits the local source to a private Kaggle GPU job. It has a
90-minute training cutoff, a 3h45m process deadline, and a four-hour Kaggle
execution limit; the recorded successful run completed well before all three.
Run durations vary with hardware and download speed. Exact upstream model
revisions and software versions are recorded in
[config.json](runs/e5_bge_budget/config.json) and
[environment.txt](runs/e5_bge_budget/environment.txt).
[Authentication, job monitoring, checkpoint download, and full protocol](remote_training/README.md)

### Final scoring of the frozen predictions

The following separate final scoring step was run once on the frozen E5 + BGE
predictions. Its output is archived in
[test_score.txt](runs/e5_bge_budget/test_score.txt). These commands are provided
for independent reproduction; test scores must not be used for further tuning.

```bash
python -m pip install -r requirements.txt
python fetch_data.py score --data-dir data
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --pred runs/e5_bge_budget/test_predictions.tsv
```

`runs/test_predictions.tsv` belongs to the older four-project CPU run. The
current dev-selected predictions are in `runs/e5_bge_budget/test_predictions.tsv`;
the previously scored Deep Retrieval predictions remain in
`runs/deep_retrieval_small/test_predictions.tsv`.

### Run the shared workflow

```bash
python -m pip install -r requirements.txt
python -m ir_project smoke
python -m ir_project full --output-dir reproduce
```

Use a fresh output directory for new runs. Add `--skip-download --data-dir data` to `full` when the official files are already present. The workflow also supports separate `dev` and `predict` stages. [Kaggle CPU and neural quantity notebook](run_on_kaggle.ipynb)

### Optional neural experiments

- **Quantity evidence with neural retrieval** uses E5-small for candidate retrieval and MiniLM for reranking. Run `python -m ir_project full --project quantity-evidence --profile neural --device cuda --output-dir reproduce_quantity_neural`.
- **COIL** uses the authors' model class and an MS MARCO checkpoint. Set up the model with the commands below. [COIL implementation](https://github.com/luyug/COIL) · [Saved COIL report](runs/coil_runs/results.md)
- **Deep Retrieval**: run `python -m ir_project full --project deep-retrieval --device cuda --batch-size 8 --output-dir reproduce_deep_small`. The saved `small` run is the lightweight reimplementation. The optional `paper` profile uses a 7B retriever with LoRA and a larger reranker. [Profile differences](external/DeepRetrieval/NOTES.md)
- **SPLADE** needs PyTorch 2.6 or newer. Use the public Hugging Face checkpoint to replay the frozen run. A fresh dev run can train it again with `python -m ir_project dev --project learned-sparse --data-dir data --device cuda --batch-size 16 --output-dir reproduce_splade`. [Checkpoint and replay instructions](runs/splade_ft/reproduction/README.md)
- **E5 neural pipeline** runs from `neural-ir/` with its own requirements, model training, and scoring commands. [Neural pipeline instructions](neural-ir/README.md)

```bash
git clone https://github.com/luyug/COIL.git external/COIL/repo
git -C external/COIL/repo checkout 6d15679f9ddb8f29c814d19e674333511c45feb3
python fetch_coil.py
python -m ir_project full --project coil --device cuda --output-dir reproduce_coil
```

## Repository layout

To submit an E5-base + BM25 + BGE experiment from VS Code to a private Kaggle GPU
job, see [remote training setup](remote_training/README.md). E5 trains on train
only; dev selects retrieval, reranking depth, and rank blending. The launcher
includes live logs and output download with a four-hour run limit. The completed
run's dev results and plots are archived in [runs/e5_bge_budget/](runs/e5_bge_budget/).

| Path | Contents |
|---|---|
| [methods/](methods/) | Method write-ups with citations and architecture diagrams |
| [ir_project/](ir_project/) | Shared CPU and optional neural workflow |
| [neural-ir/](neural-ir/) | Independent E5 experiments, training scripts, and saved outputs |
| [runs/](runs/) | Frozen configurations, per-variant predictions, and results |
| [runs/splade_ft/reproduction/](runs/splade_ft/reproduction/) | Hugging Face checkpoint restore script and replay metadata |

## Team

Nikilesh Thotamsetty (24AI10012)
