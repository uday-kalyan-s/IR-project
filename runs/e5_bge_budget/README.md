# E5-base + BM25 + BGE: completed Kaggle run

Kaggle notebook: `ibtesam7/ir-e5-budget-training`, version 3.

The run completed successfully on one Tesla T4 in **3,076.6 seconds (51.3 minutes)**.
E5 training completed all **1,607 steps** in **746.4 seconds (12.4 minutes)**,
without reaching the training cutoff. Mean loss across the epoch was 0.4601.
This is the successful run's runtime; earlier failed attempts are not included.

Dev selected **`hybrid_trained_rerank_d20_w0.5`**: BM25 + trained E5 RRF, BGE-M3
reranking of 20 papers, and an equal blend of retrieval and reranker reciprocal
ranks. **Dev MRR@1: 0.6450. Dev MRR@5: 0.7031.** This improves MRR@5 by 0.0681
over the run's BM25 baseline. [Full dev table](results.md)

Training uses train labels only. Dev selects the model variant, depth, and blend.
Test predictions were written after selection was frozen. Final scoring was
performed once: **test MRR@1 = 0.5477; test MRR@5 = 0.6120**. Test gold was used
only for that final scoring step. The submission has 1,446 unique
post IDs and five distinct predictions per tweet. Prediction and selection
hashes were verified after download, and all 11 dev scores were independently
recomputed from the saved rankings, agreeing within floating-point tolerance.

## Runtime and inference

| Stage | Workload | Duration |
|---|---|---:|
| Successful full experiment | Setup + training + dev selection + test prediction | 51.3 min measured |
| E5 training | 12,853 tweets, 1,607 steps | 12.4 min measured |
| Paper embedding pass | 7,718 papers | ~162 sec observed |
| Test query embedding pass | 1,446 tweets | ~4.6 sec observed |
| BGE dev reranking at depth 40 | 1,400 tweets | ~18.9 min estimated |
| BGE selected test reranking at depth 20 | 1,446 tweets | ~9.7 min estimated |
| Full test prediction stage | Model reloads, embeddings, retrieval, reranking, output | ~12.6 min observed |

The depth-20 BGE estimate uses four 320-tweet intervals (1,280 tweets):
514.85 seconds total, averaging **0.402 sec/tweet** or **2.49 tweets/sec**.
This is batch-amortized throughput with BGE batch size 8 and up to 512 tokens;
it is not an interactive single-query latency benchmark. It excludes collection
encoding, E5 query encoding, retrieval, and model-loading overhead. Collection
embeddings are rebuilt once per prediction stage in the current script.

The original successful run's event timestamps provide these measurements;
no additional GPU inference, training, or gold scoring was performed.
[Raw milestone timings and intervals](timing.json).

To regenerate the summary from the privately downloaded Kaggle event log:

```bash
python remote_training/summarize_timing.py \
  --log kaggle-output/version-3/ir-e5-budget-training.log \
  --run-dir runs/e5_bge_budget
```

## Figures

The dev/test comparison uses the final frozen system only. Other figures concern
train/dev only. PNGs are suitable for the README and PDFs
preserve vector graphics for a report or presentation.

| Figure | PNG | PDF |
|---|---|---|
| Training loss, averaged over each logged 25-step window | [PNG](plots/training_loss.png) | [PDF](plots/training_loss.pdf) |
| Dev ablations | [PNG](plots/dev_ablations.png) | [PDF](plots/dev_ablations.pdf) |
| Dev reranking depth and blend weights | [PNG](plots/reranking_grid.png) | [PDF](plots/reranking_grid.pdf) |
| Correct-paper rank distribution on dev | [PNG](plots/dev_rank_distribution.png) | [PDF](plots/dev_rank_distribution.pdf) |
| Selected system on dev and test | [PNG](plots/selected_dev_test.png) | [PDF](plots/selected_dev_test.pdf) |

![Dev ablations](plots/dev_ablations.png)

## Reproduce and inspect

[Method and architecture](../../methods/e5_bge.md) ·
[Settings and launch commands](../../remote_training/README.md).
`config.json` records the exact upstream model revisions; `environment.txt`
records the relevant remote package versions. `training.json`, `selection.json`,
`source_manifest.json`, `input_hashes.json`, and `prediction_manifest.json`
record the completed run and frozen artifacts.

The downloaded trained model is local at
`kaggle-output/version-3/ir_run/model-latest/`, outside tracked source. Obtain the
same checkpoint from your private Kaggle version 3 output, or rerun the training
recipe. No weights were uploaded to a public model service.

The archive keeps the logged loss values in `plots/training_loss.csv` instead
of the raw console log. Model downloads and redundant intermediate metrics are
excluded. The full original output remains in the private Kaggle run.

To regenerate these plots (requires matplotlib and numpy):

```bash
.venv-kaggle/bin/python remote_training/plot_results.py \
  --run-dir runs/e5_bge_budget \
  --dev-gold data/subtask4b_query_tweets_dev.tsv
```

`test_predictions.tsv` contains the frozen final rankings. The final
`evaluate_4b.py` output is saved in [test_score.txt](test_score.txt), with metrics,
scoring time, and artifact hashes in [test_metrics.json](test_metrics.json).
