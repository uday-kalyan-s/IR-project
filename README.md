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
- **E5 + BGE budget experiment** fine-tunes E5-base for one epoch with hard negatives and masks repeated-gold false negatives. Dev selects BM25/E5 fusion followed by BGE-M3 reranking at depth 20, blended equally with the initial ranks. [Details](methods/e5_bge.md)
- **SPLADE** uses learned sparse vocabulary weights. The selected variant combines zero-shot SPLADE with metadata-aware BM25.
- **Supervised pairwise reranking** learns from positive papers and hard negatives using field scores and lexical overlap, then blends its score with BM25.
- **COIL** scores exact token matches with contextual embeddings and fuses the full contextual ranker with BM25. [Details](methods/coil.md)
- **Field weighting** uses BM25F to weight the title and abstract separately. It also evaluates pseudo-relevance feedback.
- **Latent semantic retrieval** compares TF-IDF, truncated SVD, and rank fusion. Shared BM25 remained the dev choice.
- **Quantity and sentence evidence** compares sentence overlap and contextual quantity matches. Shared BM25 remained the dev choice.

## Results

Sorted by descending dev MRR@5. The table highlights dev-selected variants, the two BM25 baselines, the strongest LSI-based variant on dev, and the strongest test-scoring ablation from the older E5 pipeline. Shared BM25 was the dev selection for the latent semantic and quantity experiments.

| Method | Variant | Dev MRR@5 | Test MRR@5 |
|---|---|---:|---:|
| E5 + BM25 + BGE (current submission) | `hybrid_trained_rerank_d20_w0.5` | 0.7031 | 0.6120 |
| Deep Retrieval small (previous scored submission) | `rerank` | 0.6981 | 0.5988 |
| E5 neural pipeline | `hybrid_ft` | 0.6850 | 0.5928 |
| SPLADE | `splade_meta_blend_0p6` | 0.6841 | 0.5829 |
| E5 dense ablation (older pipeline) | `dense_ft` | 0.6645 | 0.6049 |
| Supervised pairwise reranking | 2.20 ms | 3.19 sec | CPU sample; warm indexes |
| COIL | `bm25_coil_rrf_60` | 0.6519 | 0.5412 |
| Field weighting | `bm25f_title_3` | 0.6430 | 0.5349 |
| E5 pipeline BM25 baseline | `bm25` | 0.6353 | 0.5136 |
| Shared BM25 baseline | `bm25` | 0.6350 | 0.5191 |
| Latent semantic retrieval (BM25 + LSI) | `bm25_lsi_128_rrf_20` | 0.5443 | 0.4285 |

MRR@5 averages the reciprocal rank of the correct paper across tweets, with zero assigned when it falls outside the top five. Models use the train split when supervised. The shared workflow breaks dev MRR@5 ties using dev MRR@1. [Full ablations, candidate recall, and runtimes](runs/results.md)

The current E5 + BM25 + BGE system improves test MRR@5 over Deep Retrieval
small by **0.0132**. Its other variants were evaluated on dev only.
[Method and architecture](methods/e5_bge.md) ·
[All 11 dev ablations and final test score](runs/e5_bge_budget/results.md) ·
[Frozen selection and protocol](runs/e5_bge_budget/README.md)

### Inference estimates across methods

CPU estimates use 64 sampled dev tweets against all 7,718 papers, one warmup,
and five timed repeats on an **Intel i7-14650HX** with one BLAS thread. They
exclude index construction and training. Neural rows use the saved run timings
and are labeled separately: **whole-stage proxies include setup and multiple
variants**, so they are budget estimates rather than comparable inference
benchmarks. The older E5 row is an architecture estimate using the current
384-token recipe, not a timing measurement of that older implementation.

| Method | Per tweet / batch average | 1,446 tweets | Basis and scope |
|---|---:|---:|---|
| Shared BM25 | 0.65 ms | 0.94 sec | CPU sample; warm indexes |
| Older E5 pipeline: BM25 | 24.56 ms | 35.52 sec | CPU sample; warm indexes |
| Field weighting: BM25F | 0.69 ms | 0.99 sec | CPU sample; warm indexes |
| BM25F + feedback | 1.51 ms | 2.19 sec | CPU sample; warm indexes |
| TF-IDF | 0.63 ms | 0.91 sec | CPU sample; warm indexes |
| LSI-128 | 0.49 ms | 0.70 sec | CPU sample; warm indexes |
| BM25 + LSI-128 | 1.24 ms | 1.79 sec | CPU sample; warm indexes |
| Supervised pairwise reranking | 2.20 ms | 3.19 sec | CPU sample; warm indexes |
| Sentence evidence | 3.69 ms | 5.34 sec | CPU sample; warm indexes |
| Sentence + quantity evidence | 3.71 ms | 5.37 sec | CPU sample; warm indexes |
| Older E5 dense / BM25 + E5 | ~120 ms averaged | ~2.9 min | T4 architecture proxy including corpus encoding; **not the older run measured** |
| COIL + BM25 | ~57 ms averaged | ~83 sec | Whole dev-stage budget proxy; hardware unrecorded |
| Deep Retrieval small | ~2.70 sec averaged | ~65.1 min | Whole dev-stage budget proxy; hardware unrecorded |
| SPLADE zero-shot / lexical fusion | ~148 ms averaged | ~3.6 min | Whole zero-shot dev-stage budget proxy; hardware unrecorded |
| Current E5 + BM25 + BGE | ~522 ms averaged | **~12.6 min** | T4 observed full prediction stage, including paper encoding |

The full prediction-stage averages include fixed setup costs; they are not
interactive request latency. Current BGE alone averages ~0.40 sec/tweet across
batches. No test gold or relevance scores were used for these timing tests.
[Protocol, setup costs, caveats, raw measurements, and reproduction](runs/runtime/README.md).

### Current E5/BGE stage timings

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

[Training loss, dev ablations, reranking grid, and dev/test comparison](runs/e5_bge_budget/README.md#figures)
are available as PNG and PDF, with the underlying CSV data in the
[plot archive](runs/e5_bge_budget/plots/).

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

### Run the shared workflow

```bash
python -m pip install -r requirements.txt
python -m ir_project smoke
python -m ir_project full --output-dir reproduce
```

Use a fresh output directory for new runs. Add `--skip-download --data-dir data` to `full` when the official files are already present. The workflow also supports separate `dev` and `predict` stages. [Kaggle CPU and neural quantity notebook](run_on_kaggle.ipynb)

### Optional neural experiments

- **Quantity evidence with neural retrieval** uses E5-small for candidate retrieval and MiniLM for reranking. Run `python -m ir_project full --project quantity-evidence --profile neural --device cuda --output-dir reproduce_quantity_neural`.
- **COIL** uses the authors' model class and an MS MARCO checkpoint. Set up the model with the commands below. [COIL implementation](https://github.com/luyug/COIL) · [Saved COIL report](runs/coil/results.md)
- **Deep Retrieval**: run `python -m ir_project full --project deep-retrieval --device cuda --batch-size 8 --output-dir reproduce_deep_small`. The saved `small` run is the lightweight reimplementation. The optional `paper` profile uses a 7B retriever with LoRA and a larger reranker. [Profile differences](methods/deep_retrieval.md#profile-differences)
- **SPLADE** needs PyTorch 2.6 or newer. Use the public Hugging Face checkpoint to replay the frozen run. A fresh dev run can train it again with `python -m ir_project dev --project learned-sparse --data-dir data --device cuda --batch-size 16 --output-dir reproduce_splade`. [Checkpoint and replay instructions](runs/splade_ft/reproduction/README.md)
- **E5 neural pipeline** runs from `neural-ir/` with its own requirements, model training, and scoring commands. [Neural pipeline instructions](neural-ir/README.md)

```bash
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
| [neural-ir/](neural-ir/) | Independent E5 pipeline code and training scripts. Its frozen outputs are in [runs/e5_neural/](runs/e5_neural/) |
| [remote_training/](remote_training/) | E5/BGE training recipe, experiment configs, tests, and analysis helpers |
| [tools/](tools/) | Kaggle submission, monitoring, and output download launcher |
| [runs/](runs/) | Frozen configurations, per-variant predictions, and results |
| [runs/splade_ft/reproduction/](runs/splade_ft/reproduction/) | Hugging Face checkpoint restore script and replay metadata |

## Team

Nikilesh Thotamsetty (24AI10012)
