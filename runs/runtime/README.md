# Runtime and inference estimates

The comparison below covers the method families in the main README, plus the
CPU ablations. **Rows with different scopes and hardware are not a speed ranking.**
Warm CPU timings measure online retrieval after setup. The current E5/BGE time
includes rebuilding embeddings and loading models. Older neural logs contain
only complete dev-stage durations; those rows are explicitly budget proxies.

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

## CPU benchmark protocol

The [benchmark](../../tools/benchmark_inference.py) samples 64 dev tweets with
seed 42 and searches the complete 7,718-paper collection. It warms each sampled
workload once, then records five repeated blocks. Reported per-tweet costs are
the median block duration divided by 64; the 1,446-tweet estimates multiply
that value by 1,446. These are extrapolations, not new test-set inference runs.
The sample texts and paper collection are real; no dummy embeddings or reduced
paper collection are used.

Hardware: Intel Core i7-14650HX, Linux, one OpenBLAS/OMP thread; Python 3.11.15,
NumPy 2.4.6, rank-bm25 0.2.2. Other CPU cores are not pinned or reserved, so
system load, cache warmth, query length, and batching affect results. Small
sub-millisecond differences should not be interpreted as reliable rankings.

The benchmark calls the retrieval implementations' scoring, feature extraction,
projection, fusion, and evidence helpers. It keeps reusable indexes in memory.
All **64 sampled top-five rankings matched the archived predictions for every
one of the 10 CPU variants**. This validates the timed paths without computing
new relevance scores. The repeated quantity workload warms its bounded evidence
cache; fresh traffic may have fewer cache hits. The small sentence-versus-quantity
timing difference is measurement variation, not evidence that quantity matching
speeds up inference.

[Raw blocks, hardware, sample IDs, input/source hashes, and archive checks](cpu.json).
The benchmark reads no test queries or test gold. Only the train split is read
for restoring/fitting the pairwise model; dev labels are discarded when reading
the sampled texts. Existing test predictions and method selections are unchanged.

## CPU setup costs

These costs are excluded from the warm table. Add the relevant components once
when constructing a service or processing a fresh batch; they are not per-query
charges. All times are from this benchmark invocation.

| Component | Seconds |
|---|---:|
| Shared BM25 index | 1.028 |
| Older pipeline BM25 index | 0.587 |
| BM25F index | 1.403 |
| TF-IDF vocabulary | 0.518 |
| TF-IDF document matrix | 0.631 |
| TF-IDF postings | 0.081 |
| LSI projection fitting | 2.565 |
| Pairwise feature index | 0.713 |
| Load cached pairwise weights | 0.028 |
| Sentence splitting | 3.713 |

The pairwise method also needs the shared BM25 index. LSI needs the TF-IDF
components; its hybrid also needs BM25. Sentence methods need BM25 and sentence
splitting. Loading input files and Python imports are outside these setup timings.
On a fresh checkout, train-only pairwise weights are fitted once and cached;
that fitting is outside the timed inference blocks. This report's run reused
the cache. No trained weights are committed with the benchmark.

## Neural measurements and proxies

- **Current E5/BGE:** the [saved T4 run](../e5_bge_budget/timing.json) records
  ~754.9 seconds from frozen selection to saved predictions, for 1,446 tweets.
  This includes model reloads, corpus encoding, query encoding, retrieval,
  BGE depth-20 reranking, and writing predictions. BGE alone is estimated at
  ~581.6 seconds from four logged 320-query intervals (~0.402 sec/tweet).
- **Older E5 dense/hybrid:** the ~173.3-second architecture proxy subtracts
  estimated BGE work from the current complete prediction stage. It includes
  ~162 seconds to encode the papers. It assumes the current E5-base 384-token
  recipe and batch settings, and retains some model-loading/other overhead.
  The older workflow has different batching and potentially different truncation;
  this is not a reconstruction of its actual elapsed time.
  [Formula and assumptions](e5_architecture_proxy.json).
- **COIL, Deep Retrieval, SPLADE:** each legacy budget is its archived
  `dev_metrics.json` duration multiplied by `1446 / 1400`. The stages include
  index/model setup, all evaluated variants, and possibly downloads or cache
  work; they do not isolate a selected method's inference. Hardware and cache
  state were not recorded. They can substantially overestimate warm inference
  and are not strict upper bounds on another machine.
  [Source paths, durations, and formulas](legacy_stage_proxies.json).
- **Fine-tuned SPLADE ablations:** the 3,871-second dev stage includes training,
  so it is not used as an inference estimate. The table's ~3.6-minute proxy
  refers to the zero-shot family, which includes the current dev-selected
  SPLADE variant. A separate fine-tuned inference measurement is unavailable.
- **Older E5 + MiniLM reranking ablation:** no isolated inference timing was
  archived; the ~2.9-minute E5 proxy excludes that additional reranker. Its
  runtime should not be inferred from the dense/hybrid estimate.

The local NVIDIA driver reports an NVML version mismatch. Therefore this task
ran CPU sample benchmarks and reused existing GPU evidence; no new GPU job was
submitted. Isolated warm timings for the older neural methods still require
measuring their restored indexes and models on a known GPU.

## Reproduce the CPU measurements

From the repository root, with the standard NumPy/pandas dependencies installed:

```bash
python -m pip install rank-bm25==0.2.2
python fetch_data.py dev --data-dir data
python tools/benchmark_inference.py --samples 64 --repeats 5 \
  --output reproduce_runtime/cpu.json
```

For the existing local environment, use `.venv-kaggle/bin/python` in place of
`python`. No neural package, model download, test scorer, or test-gold access
is needed. The script uses `runs/runtime/cache/` for pairwise weights, which
is ignored by Git. Full raw Kaggle logs remain outside tracked source.
