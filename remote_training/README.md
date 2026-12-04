# Kaggle training from VS Code

## Recommended experiment: E5 + BM25 + BGE

The default launcher now uses [hybrid_bge.json](hybrid_bge.json). This combines
ideas from the published [AIRwaves system (second place)](https://ceur-ws.org/Vol-4038/paper_63.pdf)
and [Deep Retrieval system (third place)](https://ceur-ws.org/Vol-4038/paper_89.pdf).
AIRwaves uses trained E5 retrieval and a trained SciBERT reranker; Deep Retrieval
combines lexical and dense candidates and reranks with BGE-Gemma. SourceSniffers
won overall, but we have not located a public description of its exact solution.
This implementation uses smaller models to target the Kaggle budget; it is an
adaptation, not an exact reproduction of either published system.

1. Mine one BM25 hard negative for each labeled training tweet. Train E5-base-v2
   for one epoch, with a 90-minute training cutoff and repeated-gold masking.
2. Compare BM25, zero-shot E5, trained E5, and both BM25/E5 RRF fusions on dev.
3. Take the strongest retrieval variant on dev and score its first 40 candidates
   using **pretrained BAAI/bge-reranker-v2-m3**, in FP16 with a 512-token limit and
   inference batch size 8. This reranker is not further trained.
4. Reuse those scores to evaluate depths 10, 20, and 40 and reranker weights 0.5
   and 1.0. Blending uses weighted reciprocal ranks with `k=60` inside the scored
   prefix and preserves the remaining retrieval order. Weight 1 is pure BGE.
   This avoids six separate GPU scoring passes.
5. Choose the best method including retrieval-only baselines by dev MRR@5,
   breaking ties by MRR@1, and freeze that choice before predicting test.

All selection is on dev. Only training labels supply gradient updates and hard
negatives. Open model weights run on Kaggle; there are no LLM inference APIs,
external labeled training sets, or test-gold reads. Hugging Face is used only for
model metadata and weight downloads. Test gold remains for one final scoring
step, after development is complete.

Budget: target roughly **2–3.5 hours on one T4**, not a measured guarantee. Dense
training has a 90-minute cutoff. The process deadline is 3h45m including setup,
and Kaggle is configured for a four-hour execution limit. If setup or GPU
throughput is unusually slow, a partial checkpoint can be saved without a
finished evaluation. Check `job_status.json` and `training.json`. The job stops
at its deadline; that does not guarantee every phase completes.

```bash
python tools/kaggle_remote.py push --config remote_training/hybrid_bge.json
python tools/kaggle_remote.py logs --follow
python tools/kaggle_remote.py outputs
```

Run these commands in the VS Code integrated terminal. Settings and source
are uploaded from the current workspace, with source hashes saved in the
output. Existing archived test scores are not used to select this experiment.

The remainder documents the lighter initial baseline and the shared launcher.
To explicitly reproduce that baseline, pass `--config remote_training/experiment.json`.

## Initial MiniLM baseline

This experiment fine-tunes `intfloat/e5-base-v2` for one epoch on the 12,853 training
tweets with one BM25 hard negative per tweet and in-batch negatives. It masks other
documents with the same gold paper to avoid false negatives. Training uses FP16,
batch size 8, a 384-token limit, AdamW at `1e-5`, and 10% linear warmup followed by
linear decay. The training phase stops after 100 minutes even if the epoch is
incomplete; the actual step count is recorded. Model weights are saved every 200
steps and at the end. These are inference checkpoints, not optimizer-resume files.

Development compares BM25, pretrained/trained E5, their BM25 RRF fusions (`k=60`),
and both fusions reranked at depth 20 by pretrained
`cross-encoder/ms-marco-MiniLM-L6-v2`. The highest dev MRR@5 wins, with MRR@1 as a
tiebreaker. Only that frozen method predicts test. Test gold is never fetched or
read. This is a smaller experiment inspired by two-stage retrieval, not an
AIRwaves reproduction or a promise of its score.

The target is one run in roughly 1–3 hours on a T4, subject to measured throughput.
The remote process has a 3h45m deadline including package installation, with a
4-hour Kaggle execution limit. Queue time is outside that runtime. A timeout can
leave a useful partial checkpoint without completed evaluation; inspect
`job_status.json`, not just Kaggle's completion status. Only GPU 0 is used, even
when Kaggle allocates two T4s.

## Local setup

From the repository root (the VS Code integrated terminal works):

```bash
uv venv --python 3.11 .venv-kaggle
uv pip install --python .venv-kaggle/bin/python 'kaggle==2.2.5' six
```

Use [Kaggle API settings](https://www.kaggle.com/settings/api) to download legacy
credentials, then store them outside the repo:

```bash
mkdir -p ~/.kaggle
install -m 600 ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
python tools/kaggle_remote.py check
```

Alternatively, run `.venv-kaggle/bin/kaggle auth login` for the browser login flow.
GPU access, an available GPU quota, and account verification must already be
enabled in Kaggle. Internet access is enabled for public models and task data.

## Submit, monitor, download

```bash
# Optional: inspect the generated source and metadata without uploading.
python tools/kaggle_remote.py prepare

# Upload local source and launch a private job under ibtesam7.
python tools/kaggle_remote.py push
python tools/kaggle_remote.py status
python tools/kaggle_remote.py logs --follow

# After completion, download weights, logs, metrics, and predictions.
python tools/kaggle_remote.py outputs
```

These commands submit a remote batch job from the VS Code integrated terminal.
They do not create an SSH development server.
The job continues after the local terminal closes. Stopping the local log-follow
command only disconnects the log viewer; it does not stop the remote job.

Each push bundles the current local versions of seven explicitly allowlisted
source/config files, so no Git push is required. Credentials, local datasets,
other project files, and existing model weights are excluded. Inspect the
generated `.kaggle-remote/run.py` and `kernel-metadata.json` before submission if
needed. Kernel privacy is explicitly set to private. Different experiments can
use `--kernel ibtesam7/another-experiment`; commands remember the prepared kernel.

Baseline settings live in [experiment.json](experiment.json); the recommended
settings live in [hybrid_bge.json](hybrid_bge.json). Model revisions, package
versions, source/data hashes, training progress, and selected configuration are
saved with the results. Repeated pushes create new Kaggle versions and each starts
a fresh run; they do not resume an interrupted optimizer.

Downloaded outputs are under `kaggle-output/ir_run/` (Kaggle can add nesting).
Look for `results.md`, `selection.json`, `training.json`, `job_status.json`,
`model-latest/`, `training.log`, and `test_predictions.tsv`. Output downloads do
not overwrite existing files by default. Use a new `--output` directory per run.

After choosing the final experiment, score its saved predictions separately:

```bash
python fetch_data.py score --data-dir data
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv \
  --pred kaggle-output/ir_run/test_predictions.tsv
```

Official references: [CLI authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication),
[kernel commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md),
[kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md).
