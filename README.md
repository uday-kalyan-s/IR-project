# Scientific Claim Source Retrieval

## Introduction

This project ranks the five scientific papers most likely to be referenced by a tweet in CheckThat! 2025 Task 4b. The collection contains 7,718 CORD-19 papers. There are 12,853 labeled training tweets, 1,400 dev tweets, and 1,446 test tweets. Rankers return five distinct paper IDs per tweet. Our final system combines BM25 with a fine-tuned E5 retriever, then reranks a short candidate list with BGE.

## Method

<a id="methods"></a>

### Final system: E5-base + BM25 + BGE

1. **Represent the inputs.** Use each tweet as the query and concatenate each
   paper's title and abstract. Build a BM25 inverted index with `k1=1.2`,
   `b=0.75`, Unicode normalization, case folding, and word/number tokenization.
2. **Mine train-only hard negatives.** For each labeled training tweet, retrieve
   the top 30 BM25 papers and choose the highest-ranked non-gold paper.
3. **Fine-tune the dense retriever.** Start from `intfloat/e5-base-v2` through
   Sentence Transformers. Prefix tweets with `query: ` and papers with
   `passage: `. Train on positive papers, BM25 hard negatives, and in-batch
   negatives using cross-entropy over normalized cosine scores multiplied by
   20. Mask repeated gold papers elsewhere in the batch to avoid false negatives.
4. **Retrieve and fuse.** Encode all 7,718 papers and each tweet with the same
   trained E5. BM25 and cosine search each return 100 candidates. Fuse their
   lists with reciprocal rank fusion, `RRF(d) = sum(1 / (60 + rank(d)))`,
   including only retrievers that returned the paper.
5. **Rerank a prefix.** Score tweet–paper pairs using the released
   `BAAI/bge-reranker-v2-m3` cross-encoder, without task fine-tuning. The selected
   system reranks the first 20 fused candidates, blending their retrieval and
   BGE reciprocal ranks equally:
   `score(d) = 0.5 / (60 + retrieval_rank(d)) + 0.5 / (60 + BGE_rank(d))`.
   Both ranks start at 1 within the prefix; ties retain retrieval order and
   candidates beyond the prefix keep their order. Return five distinct paper IDs.
6. **Select on dev, then freeze.** Compare BM25, pretrained/trained E5, their
   BM25 fusions, and reranking depths 10/20/40 with BGE weights 0.5/1.0.
   Score 40 dev candidates once and reuse their logits for the depth/weight
   grid. Select by dev MRR@5, breaking ties with MRR@1. Generate test predictions
   only after freezing the selected variant; use test gold for final scoring only.

| Hyperparameter | Recorded value |
|---|---|
| Training examples / epochs / steps | 12,853 / 1 / 1,607 |
| Training batch size / E5 inference batch size | 8 / 16 |
| Maximum E5 input length | 384 tokens |
| Optimizer / learning rate | AdamW / `1e-5` |
| Learning-rate schedule | 10% warmup, then linear decay |
| Similarity scale / gradient clipping | 20 / norm 1.0 |
| Precision | FP16 forward pass; FP32 contrastive similarities, masking, and loss |
| BGE maximum input length / inference batch size | 512 tokens / 8, FP16 |
| Retrieval depth / RRF constant | 100 per retriever / 60 |
| Selected BGE depth / blend weight | 20 / 0.5 |
| Random seed | 42 |

[Implementation](remote_training/train.py) ·
[Experiment settings](remote_training/hybrid_bge.json) ·
[Recorded model revisions](runs/e5_bge_budget/config.json) ·
[Architecture diagram and detailed methodology](methods/e5_bge.md)

The successful run used one Tesla T4 and took **51.3 minutes**, including
**12.4 minutes** of E5 training. Open model weights execute directly on the
GPU. No LLM inference APIs or additional labeled training datasets are used;
training labels supply gradient updates and hard negatives, and dev labels
supply all model and hyperparameter selection.

### Other implemented methods

- **Deep Retrieval** combines BPE BM25 and dense INF-Retriever candidates, then reranks them with a cross-encoder. [Details](methods/deep_retrieval.md)
- **E5 neural pipeline** uses cosine retrieval and fine-tunes E5 on BM25 hard negatives. The selected hybrid uses reciprocal rank fusion (RRF). [Details](methods/e5_neural.md)
- **E5 + BGE budget experiment** fine-tunes E5-base for one epoch with hard negatives and masks repeated-gold false negatives. Dev selects BM25/E5 fusion followed by BGE-M3 reranking at depth 20, blended equally with the initial ranks. [Details](methods/e5_bge.md)
- **SPLADE** uses learned sparse vocabulary weights. The selected variant combines zero-shot SPLADE with metadata-aware BM25. [Details](methods/splade.md)
- **Supervised pairwise reranking** learns from positive papers and hard negatives using field scores and lexical overlap, then blends its score with BM25. [Details](methods/pairwise_reranking.md)
- **COIL** scores exact token matches with contextual embeddings and fuses the full contextual ranker with BM25. [Details](methods/coil.md)
- **Field weighting** uses BM25F to weight the title and abstract separately. It also evaluates pseudo-relevance feedback. [Details](methods/field_weighting.md)
- **Latent semantic retrieval** compares TF-IDF, truncated SVD, and rank fusion. Shared BM25 remained the dev choice. [Details](methods/latent_semantic.md)
- **Quantity and sentence evidence** compares sentence overlap and contextual quantity matches. Shared BM25 remained the dev choice. [Details](methods/quantity_evidence.md)

## Results

<a id="submission"></a>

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

### Final system and component ablations

The final experiment used 1,400 dev tweets and 1,446 test tweets. Higher MRR is
better. A dash means **not scored on test**: only the dev-selected final system
was scored in this experiment, after freezing its settings. The same split
sizes apply to the historical comparison below.

| Variant | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| `bm25` | 0.5871 | 0.6350 | — | — |
| `dense_zero_shot` | 0.5443 | 0.6029 | — | — |
| `hybrid_zero_shot` | 0.6050 | 0.6639 | — | — |
| `dense_trained` | 0.5907 | 0.6532 | — | — |
| `hybrid_trained` | 0.6350 | 0.6925 | — | — |
| `hybrid_trained_rerank_d10_w0.5` | 0.6414 | 0.7018 | — | — |
| `hybrid_trained_rerank_d10_w1` | 0.6414 | 0.6972 | — | — |
| **`hybrid_trained_rerank_d20_w0.5` (final)** | 0.6450 | 0.7031 | 0.5477 | 0.6120 |
| `hybrid_trained_rerank_d20_w1` | 0.6371 | 0.6949 | — | — |
| `hybrid_trained_rerank_d40_w0.5` | 0.6414 | 0.7006 | — | — |
| `hybrid_trained_rerank_d40_w1` | 0.6350 | 0.6917 | — | — |

Training raises standalone E5 dev MRR@5 from 0.6029 to 0.6532. Adding BM25
fusion to trained E5 raises it to 0.6925, and depth-20 blended BGE reranking
raises it to 0.7031. The final gain over BM25 is 0.0681. At each tested depth,
retaining retrieval ranks outperforms pure BGE reranking. The larger depth-40
prefix did not improve dev MRR@5 over depth 20.

The historical runs below already contained test scores for several variants;
these are retained as archived results. They were not used to change the final
experiment's settings, and no additional test scoring was run for this README.

### Comparison with the other methods

Sorted by descending dev MRR@5. The table highlights dev-selected variants, the two BM25 baselines, the strongest LSI-based variant on dev, and the strongest test-scoring ablation from the older E5 pipeline. Shared BM25 was the dev selection for the latent semantic and quantity experiments.

| Method | Variant | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---|---:|---:|---:|---:|
| E5 + BM25 + BGE (current submission) | `hybrid_trained_rerank_d20_w0.5` | 0.6450 | 0.7031 | 0.5477 | 0.6120 |
| Deep Retrieval small (previous scored submission) | `rerank` | 0.6486 | 0.6981 | 0.5346 | 0.5988 |
| E5 neural pipeline | `hybrid_ft` | 0.6229 | 0.6850 | 0.5242 | 0.5928 |
| SPLADE | `splade_meta_blend_0p6` | 0.6364 | 0.6841 | 0.5249 | 0.5829 |
| E5 dense ablation (older pipeline) | `dense_ft` | 0.6079 | 0.6645 | 0.5311 | 0.6049 |
| Supervised pairwise reranking | `pairwise_blend_l2_0p1_bm25_0p5` | 0.6136 | 0.6554 | 0.4945 | 0.5438 |
| COIL | `bm25_coil_rrf_60` | 0.6043 | 0.6519 | 0.4834 | 0.5412 |
| Field weighting | `bm25f_title_3` | 0.6000 | 0.6430 | 0.4834 | 0.5349 |
| E5 pipeline BM25 baseline | `bm25` | 0.5850 | 0.6353 | 0.4585 | 0.5136 |
| Shared BM25 baseline | `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| Latent semantic retrieval (BM25 + LSI) | `bm25_lsi_128_rrf_20` | 0.4750 | 0.5443 | 0.3520 | 0.4285 |

MRR@5 averages the reciprocal rank of the correct paper across tweets, with zero assigned when it falls outside the top five. Models use the train split when supervised. The shared workflow breaks dev MRR@5 ties using dev MRR@1. [Full ablations, candidate recall, and runtimes](runs/results.md)

The current E5 + BM25 + BGE system improves test MRR@5 over Deep Retrieval
small by **0.0132**. Its other variants were evaluated on dev only.
[Method and architecture](methods/e5_bge.md) ·
[All 11 dev ablations and final test score](runs/e5_bge_budget/results.md) ·
[Frozen selection and protocol](runs/e5_bge_budget/README.md)

### Inference estimates across methods

CPU estimates use 64 sampled dev tweets against all 7,718 papers, one warmup,
and five timed repeats on an **Intel i7-14650HX** with one BLAS thread. They
exclude index construction and training. COIL, Deep Retrieval, and SPLADE use
saved **whole-stage proxies including setup and multiple variants**; these are
budget estimates rather than comparable inference benchmarks. The current
E5/BGE row uses the measured full prediction stage. The older E5 row is an architecture estimate using the current
384-token recipe, not a timing measurement of that older implementation.

| Method | Per tweet / batch average | 1,446 tweets |
|---|---:|---:|
| Shared BM25 | 0.65 ms | 0.94 sec |
| Older E5 pipeline: BM25 | 24.56 ms | 35.52 sec |
| Field weighting: BM25F | 0.69 ms | 0.99 sec |
| BM25F + feedback | 1.51 ms | 2.19 sec |
| TF-IDF | 0.63 ms | 0.91 sec |
| LSI-128 | 0.49 ms | 0.70 sec |
| BM25 + LSI-128 | 1.24 ms | 1.79 sec |
| Supervised pairwise reranking | 2.20 ms | 3.19 sec |
| Sentence evidence | 3.69 ms | 5.34 sec |
| Sentence + quantity evidence | 3.71 ms | 5.37 sec |
| Older E5 dense / BM25 + E5 | ~120 ms averaged | ~2.9 min |
| COIL + BM25 | ~57 ms averaged | ~83 sec |
| Deep Retrieval small | ~2.70 sec averaged | ~65.1 min |
| SPLADE zero-shot / lexical fusion | ~148 ms averaged | ~3.6 min |
| Current E5 + BM25 + BGE | ~522 ms averaged | **~12.6 min** |

The full prediction-stage averages include fixed setup costs; they are not
interactive request latency. Current BGE alone averages ~0.40 sec/tweet across
batches. No test gold or relevance scores were used for these timing tests.
[Protocol, setup costs, caveats, raw measurements, and reproduction](runs/runtime/README.md).

[Detailed E5/BGE stage timings](methods/e5_bge.md#stage-timings).

### Plots

[Training loss, dev ablations, reranking grid, and dev/test comparison](runs/e5_bge_budget/README.md#figures)
are available as PNG and PDF, with the underlying CSV data in the
[plot archive](runs/e5_bge_budget/plots/).

<!-- BENCHMARK_RESULTS_START -->
<!-- BENCHMARK_RESULTS_END -->

## Discussion

The project applies course concepts from indexing, term weighting, vector-space retrieval, learning to rank, and evaluation. BM25 provides the common lexical baseline, first-stage candidates, and training hard negatives; BM25F field weights, BPE subwords, and metadata fields test which lexical signals matter. E5 and INF-Retriever represent tweets and papers as normalized vectors compared by cosine similarity, with contrastive training on BM25 hard negatives adapting E5 to the task. The bi-encoder/cross-encoder distinction shapes the pipeline: paper embeddings can be computed offline for searching all 7,718 papers, while BGE and MiniLM jointly read tweet–paper pairs and are practical on short candidate lists; the final system reranks 20 fused candidates. Reciprocal rank fusion combines lexical and semantic evidence, and the supervised pairwise reranker applies learning to rank using field and overlap features. TF-IDF with truncated SVD tests latent semantic matching, but its weaker results suggest that projecting away rare exact terms loses useful source clues. COIL combines exact token matching with contextual BERT vectors, and fusion with BM25 outperformed either COIL or BM25 alone in that experiment. Candidate recall explains the limits of reranking, MRR@1 and MRR@5 assess ranking quality, and train/dev/test separation keeps selection distinct from final evaluation. Overall, the ablations support combining lexical and semantic signals and retaining retrieval evidence during cross-encoder reranking; LSI and quantity bonuses did not improve on their BM25 baseline.

## How to run

<a id="reproduce-or-score-the-results"></a>

### Get the repository

```bash
git clone https://github.com/uday-kalyan-s/IR-project.git
cd IR-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) for the
Kaggle launcher setup below. The final training workflow downloads the official
train/dev data and later the unlabeled test tweets by stage; test gold is fetched
only by the separate final scoring command.

Start from the repository root with Python 3.10 or newer. The course files can be placed in `data/`. The shared workflow can also download them by stage. [Dataset and scorer](https://gitlab.com/checkthat_lab/clef2025-checkthat-lab/-/tree/main/task4/subtask_4b)

### One-command reproduction

[reproduce.sh](reproduce.sh) fetches the data if it is missing, reruns or rescores each experiment, and checks every MRR@1 and MRR@5 against the tables above. It prints one row per variant, then `N/N rows match the README`. It exits with a nonzero status if any score differs.

```bash
./reproduce.sh            # rescore all archived predictions (CPU, under a minute)
./reproduce.sh cpu        # rerun the shared CPU workflow from scratch (~2 min)
./reproduce.sh gpu        # rerun COIL, Deep Retrieval, SPLADE replay, and the E5 neural pipeline (CUDA)
KAGGLE_KERNEL='YOUR_KAGGLE_USERNAME/ir-e5-budget-reproduction' ./reproduce.sh kaggle        # submit the final training job
KAGGLE_KERNEL='YOUR_KAGGLE_USERNAME/ir-e5-budget-reproduction' ./reproduce.sh kaggle-score  # download and check it
```

| Stage | What it checks | Runtime |
|---|---|---|
| `verify` (default) | All 21 rows of the two results tables above, from the archived dev/test predictions in [runs/](runs/), plus the saved [scorer output](runs/e5_bge_budget/test_score.txt) | ~30 sec, CPU |
| `cpu` | BM25, field weighting, LSI, pairwise reranking, and quantity evidence, retrained and re-predicted | ~2 min, CPU |
| `gpu` | COIL, Deep Retrieval small, SPLADE (public checkpoint), and the E5 neural pipeline | GPU |
| `kaggle`, `kaggle-score` | The final E5 + BM25 + BGE system, including its 11 dev ablations | ~1 h on a Kaggle T4 |

The script reads test gold only to score frozen predictions; no score feeds back into any setting. `PYTHON`, `DATA_DIR`, `OUT` (default `reproduce`), and `DEVICE` (default `cuda`) can be overridden. GPU retraining can differ slightly from the archived runs; the frozen predictions reproduce the reported scores exactly. The sections below describe each stage's commands individually.

### Reproduce the final Kaggle experiment

From the VS Code terminal, install the launcher dependencies below. Store
Kaggle credentials outside the repository at `~/.kaggle/kaggle.json` with mode
`600`, or use the browser login command. GPU access and quota must be enabled
on your Kaggle account. Replace `YOUR_KAGGLE_USERNAME` with your username;
the commands create a private reproduction notebook in that account.

```bash
uv venv --python 3.11 .venv-kaggle
uv pip install --python .venv-kaggle/bin/python 'kaggle==2.2.5' six
.venv-kaggle/bin/kaggle auth login
export KAGGLE_KERNEL='YOUR_KAGGLE_USERNAME/ir-e5-budget-reproduction'
python tools/kaggle_remote.py check
python tools/kaggle_remote.py push --kernel "$KAGGLE_KERNEL" --config remote_training/hybrid_bge.json
python tools/kaggle_remote.py status --kernel "$KAGGLE_KERNEL"
python tools/kaggle_remote.py logs --kernel "$KAGGLE_KERNEL" --follow
python tools/kaggle_remote.py outputs --kernel "$KAGGLE_KERNEL" --output kaggle-output/reproduction
```

The launcher submits the local source to a private Kaggle GPU job. It has a
90-minute training cutoff, a 3h45m process deadline, and a four-hour Kaggle
execution limit; the recorded successful run completed well before all three.
Run durations vary with hardware and download speed. Exact upstream model
revisions and software versions are recorded in
[config.json](runs/e5_bge_budget/config.json) and
[environment.txt](runs/e5_bge_budget/environment.txt).
[Authentication, job monitoring, checkpoint download, and full protocol](remote_training/README.md)

The job installs `sentence-transformers==3.4.1` and `transformers==4.48.3`,
retaining Kaggle's CUDA-enabled PyTorch. Local requirements for the other
workflows are separate from this remote environment. Check that the downloaded
`job_status.json` has `completed: true` and `training.json` records all 1,607
steps. The final run's archived upstream model revisions are
`f52bf8ec8c7124536f0efb74aca902b2995e5bcd` (E5) and
`953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` (BGE).
The launcher resolves model revisions at execution time and records them;
GPU retraining can vary with the runtime and upstream revisions. The frozen
prediction file below supports exact reproduction of the reported final score.

Each reproduction writes its own `selection.json`, all dev predictions,
`results.md`, `test_predictions.tsv`, source/input hashes, and trained
`model-latest/`. Look under the downloaded `ir_run/` folder; Kaggle can add
nesting. The repository excludes trained weights and credentials. Recreating
the final model requires the training run above; access to the original private
Kaggle checkpoint is not required.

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

The `full` command reproduces the older workflow including its archived scoring protocol. For new development, run `dev` and `predict` separately, freeze the final choice, and score test only once. Use a fresh output directory for new runs. Add `--skip-download --data-dir data` to `full` when the official files are already present. The workflow also supports separate `dev` and `predict` stages. [Kaggle CPU and neural quantity notebook](run_on_kaggle.ipynb)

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

### Repository layout

| Path | Contents |
|---|---|
| [reproduce.sh](reproduce.sh) | One-command reproduction and README score check |
| [methods/](methods/) | Method write-ups with citations and architecture diagrams |
| [ir_project/](ir_project/) | Shared CPU and optional neural workflow |
| [neural-ir/](neural-ir/) | Independent E5 pipeline code and training scripts. Its frozen outputs are in [runs/e5_neural/](runs/e5_neural/) |
| [remote_training/](remote_training/) | E5/BGE training recipe, experiment configs, tests, and analysis helpers |
| [tools/](tools/) | Kaggle submission, monitoring, and output download launcher |
| [runs/](runs/) | Frozen configurations, per-variant predictions, and results |
| [runs/splade_ft/reproduction/](runs/splade_ft/reproduction/) | Hugging Face checkpoint restore script and replay metadata |

## Team

| Name | Roll number | GitHub | Contribution |
|---|---|---|---|
| Ibtesam Ahmed | 24AI10027 | [ibte7](https://github.com/ibte7) | Implemented the final E5/BM25/BGE experiment, Kaggle remote training, evaluation artifacts, plots, runtime benchmarks, and submission documentation. |
| Nikilesh Thotamsetty | 24AI10047 | [Nikilesh Thotamsetty](https://github.com/Nilesh123786512) | Built the original four-project pipeline: shared data loading, BM25 baseline, MRR scorer and workflow runner; field-aware BM25F with pseudo relevance feedback, TF-IDF/LSI with rank fusion, the supervised pairwise reranker, and quantity/sentence evidence ranking; Kaggle notebook and the first frozen dev/test runs. |
| Sai Dharani dhar Ram | 24AI10004 | [Dharanidhar-17-09-2006](https://github.com/Dharanidhar-17-09-2006) | Built the separate neural pipeline: BM25 and E5 retrieval, dense fine-tuning, rank fusion, MiniLM reranking, and saved experiment results with dev and test evaluation. |
| Uday Kalyan S | 24AI10014 | [uday-kalyan-s](https://github.com/uday-kalyan-s) | Integrated the shared workflow, added COIL and Deep Retrieval, wrote method descriptions, and organized run archives. |
| Bala Siva | 24AI10012 | [balasiva2006](https://github.com/balasiva2006) | Implemented SPLADE experiments and fine-tuning, checkpoint restoration, and consolidated benchmark results. |
