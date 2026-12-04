#!/usr/bin/env bash
# Reproduce the results reported in README.md.
#
# Usage: ./reproduce.sh [stage ...]
#
#   verify   (default) Rescore every archived dev/test prediction behind the
#            README tables and check each MRR@1/MRR@5 against the README.
#            CPU only, takes seconds.
#   cpu      Rerun the shared CPU workflow (BM25, field weighting, LSI,
#            pairwise reranking, quantity evidence) and check it against the README.
#   gpu      Rerun the local GPU experiments (COIL, Deep Retrieval small,
#            SPLADE checkpoint replay, E5 neural pipeline) and check them.
#   kaggle   Submit the final E5 + BM25 + BGE training job to Kaggle (needs
#            KAGGLE_KERNEL=username/slug and Kaggle credentials).
#   kaggle-score
#            Download the finished Kaggle job's outputs, then check its dev
#            ablations and test score against the README.
#   all      verify + cpu + gpu.
#
# Environment: PYTHON (default python3), DATA_DIR (default data),
#              OUT (default reproduce), DEVICE (default cuda).
#
# Note: dev selection was frozen before test gold was used. This script reads
# test gold only for scoring and never feeds scores back into any setting.
set -euo pipefail

cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
DATA_DIR=${DATA_DIR:-data}
OUT=${OUT:-reproduce}
DEVICE=${DEVICE:-cuda}
GOLD="$DATA_DIR/subtask4b_query_tweets_test_gold.tsv"

log() { printf '\n==> %s\n' "$*"; }

ensure_data() {
    "$PYTHON" -m pip install -q -r requirements.txt
    for f in subtask4b_collection_data.pkl subtask4b_query_tweets_train.tsv subtask4b_query_tweets_dev.tsv; do
        [[ -f "$DATA_DIR/$f" ]] || { log "Fetching dev data"; "$PYTHON" fetch_data.py dev --data-dir "$DATA_DIR"; break; }
    done
    [[ -f "$DATA_DIR/subtask4b_query_tweets_test.tsv" ]] || "$PYTHON" fetch_data.py test --data-dir "$DATA_DIR"
}

ensure_gold() {
    [[ -f "$GOLD" ]] || "$PYTHON" fetch_data.py score --data-dir "$DATA_DIR"
}

# check GROUP=DIR ...  : score the README rows of each group from DIR.
check() {
    "$PYTHON" - "$DATA_DIR" "$@" <<'PY'
import sys
from pathlib import Path
from ir_project.data import read_predictions, read_queries
from ir_project.metrics import summarize

data_dir, *pairs = sys.argv[1:]
roots = dict(p.split("=", 1) for p in pairs)

# (group, README label, subdir, variant, dev@1, dev@5, test@1, test@5); None = not on test.
E5BGE = [
    ("bm25", .5871, .6350), ("dense_zero_shot", .5443, .6029), ("hybrid_zero_shot", .6050, .6639),
    ("dense_trained", .5907, .6532), ("hybrid_trained", .6350, .6925),
    ("hybrid_trained_rerank_d10_w0.5", .6414, .7018), ("hybrid_trained_rerank_d10_w1", .6414, .6972),
    ("hybrid_trained_rerank_d20_w1", .6371, .6949), ("hybrid_trained_rerank_d40_w0.5", .6414, .7006),
    ("hybrid_trained_rerank_d40_w1", .6350, .6917),
]
ROWS = [("final", "E5+BM25+BGE ablation", "", v, a, b, None, None) for v, a, b in E5BGE] + [
    ("final", "E5+BM25+BGE (submission)", "", "hybrid_trained_rerank_d20_w0.5", .6450, .7031, .5477, .6120),
    ("deep", "Deep Retrieval small", "deep-retrieval", "rerank", .6486, .6981, .5346, .5988),
    ("e5neural", "E5 neural pipeline", "predictions", "hybrid_ft", .6229, .6850, .5242, .5928),
    ("e5neural", "E5 dense ablation", "predictions", "dense_ft", .6079, .6645, .5311, .6049),
    ("e5neural", "E5 pipeline BM25", "predictions", "bm25", .5850, .6353, .4585, .5136),
    ("splade", "SPLADE", "learned-sparse", "splade_meta_blend_0p6", .6364, .6841, .5249, .5829),
    ("coil", "COIL", "coil", "bm25_coil_rrf_60", .6043, .6519, .4834, .5412),
    ("shared", "Supervised pairwise reranking", "trained-reranker", "pairwise_blend_l2_0p1_bm25_0p5", .6136, .6554, .4945, .5438),
    ("shared", "Field weighting", "field-feedback", "bm25f_title_3", .6000, .6430, .4834, .5349),
    ("shared", "Shared BM25 baseline", "latent-semantic", "bm25", .5871, .6350, .4654, .5191),
    ("shared", "BM25 + LSI", "latent-semantic", "bm25_lsi_128_rrf_20", .4750, .5443, .3520, .4285),
]

data = Path(data_dir)
gold = {
    "dev": read_queries(data / "subtask4b_query_tweets_dev.tsv", labeled=True),
    "test": read_queries(data / "subtask4b_query_tweets_test_gold.tsv", labeled=True),
}

def score(split, path):
    preds = read_predictions(path)
    qs = gold[split]
    missing = sum(q.post_id not in preds for q in qs)
    if missing:
        raise ValueError(f"{path}: {missing} {split} tweets have no prediction")
    m = summarize([q.gold for q in qs], [preds[q.post_id] for q in qs])
    return m["mrr_at_1"], m["mrr_at_5"]

failures = checked = 0
print(f"{'Method':32} {'Variant':34} {'Dev@1':>7} {'Dev@5':>7} {'Test@1':>7} {'Test@5':>7}  Status")
for group, label, sub, variant, *expected in ROWS:
    if group not in roots:
        continue
    base = Path(roots[group]) / sub
    got, status = [], "OK"
    for split, exp in (("dev", expected[:2]), ("test", expected[2:])):
        if exp[0] is None:
            got += [None, None]
            continue
        path = base / f"{split}_{variant}.tsv"
        if not path.exists() and group == "final":
            path = base / f"{split}_predictions.tsv"
        if not path.exists():
            got += [None, None]
            status = f"MISSING {path}"
            continue
        vals = score(split, path)
        got += list(vals)
        if any(abs(round(v, 4) - e) > 1e-9 for v, e in zip(vals, exp)):
            status = "MISMATCH (README: " + " ".join(f"{e:.4f}" for e in exp) + ")"
    checked += 1
    failures += status != "OK"
    cells = " ".join(f"{v:7.4f}" if v is not None else f"{'—':>7}" for v in got)
    print(f"{label:32} {variant:34} {cells}  {status}")

print(f"\n{checked - failures}/{checked} rows match the README.")
sys.exit(1 if failures or not checked else 0)
PY
}

stage_verify() {
    log "Rescoring archived predictions against README tables"
    ensure_data; ensure_gold
    check final=runs/e5_bge_budget deep=runs/deep_retrieval_small e5neural=runs/e5_neural \
          splade=runs/splade_ft coil=runs/coil shared=runs/nikilesh_runs
    # Exact scorer output for the submission file.
    "$PYTHON" evaluate_4b.py --gold "$GOLD" --pred runs/e5_bge_budget/test_predictions.tsv \
        | diff - runs/e5_bge_budget/test_score.txt && echo "Submission scorer output matches runs/e5_bge_budget/test_score.txt"
}

stage_cpu() {
    log "Rerunning the shared CPU workflow into $OUT/cpu"
    ensure_data
    rm -rf "$OUT/cpu"
    "$PYTHON" -m ir_project dev --data-dir "$DATA_DIR" --output-dir "$OUT/cpu"
    "$PYTHON" -m ir_project predict --data-dir "$DATA_DIR" --output-dir "$OUT/cpu"
    ensure_gold
    "$PYTHON" evaluate_4b.py --gold "$GOLD" --run-dir "$OUT/cpu"
    check shared="$OUT/cpu"
}

stage_gpu() {
    ensure_data
    log "COIL"
    if [[ ! -d external/COIL/repo ]]; then
        git clone https://github.com/luyug/COIL.git external/COIL/repo
    fi
    git -C external/COIL/repo checkout -q 6d15679f9ddb8f29c814d19e674333511c45feb3
    "$PYTHON" fetch_coil.py
    rm -rf "$OUT/coil"
    "$PYTHON" -m ir_project dev --project coil --data-dir "$DATA_DIR" --device "$DEVICE" --output-dir "$OUT/coil"
    "$PYTHON" -m ir_project predict --project coil --data-dir "$DATA_DIR" --device "$DEVICE" --output-dir "$OUT/coil"

    log "Deep Retrieval small"
    rm -rf "$OUT/deep"
    "$PYTHON" -m ir_project dev --project deep-retrieval --data-dir "$DATA_DIR" --device "$DEVICE" --batch-size 8 --output-dir "$OUT/deep"
    "$PYTHON" -m ir_project predict --project deep-retrieval --data-dir "$DATA_DIR" --device "$DEVICE" --batch-size 8 --output-dir "$OUT/deep"

    log "SPLADE (public fine-tuned checkpoint replay)"
    rm -rf reproduce_splade_checkpoint
    "$PYTHON" runs/splade_ft/reproduction/restore.py
    "$PYTHON" -m ir_project predict --data-dir "$DATA_DIR" --device "$DEVICE" --batch-size 16 --output-dir reproduce_splade_checkpoint

    log "E5 neural pipeline (neural-ir/)"
    for f in subtask4b_collection_data.pkl subtask4b_query_tweets_train.tsv subtask4b_query_tweets_dev.tsv subtask4b_query_tweets_test.tsv; do
        mkdir -p neural-ir/data; cp -n "$DATA_DIR/$f" neural-ir/data/
    done
    (
        cd neural-ir
        "$PYTHON" -m pip install -q -r requirements.txt
        "$PYTHON" -m src.build_negatives --n_neg 1
        "$PYTHON" -m src.train_dense --triples cache/train_triples_n1.jsonl --max_seq 256
        "$PYTHON" -m src.train_rerank --triples cache/train_triples_n1.jsonl
        for split in dev test; do
            for sys in bm25 dense_ft hybrid_ft; do
                "$PYTHON" -m src.run --split "$split" --system "$sys"
            done
        done
    )

    ensure_gold
    # The SPLADE replay reuses the frozen dev predictions, so its dev columns come from the restore.
    check coil="$OUT/coil" deep="$OUT/deep" splade=reproduce_splade_checkpoint e5neural=neural-ir/predictions
}

stage_kaggle() {
    : "${KAGGLE_KERNEL:?Set KAGGLE_KERNEL=YOUR_KAGGLE_USERNAME/ir-e5-budget-reproduction}"
    KAGGLE_PY=.venv-kaggle/bin/python
    if [[ ! -x $KAGGLE_PY ]]; then
        command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }
        uv venv --python 3.11 .venv-kaggle
        uv pip install --python "$KAGGLE_PY" 'kaggle==2.2.5' six
    fi
    [[ -f ~/.kaggle/kaggle.json ]] || .venv-kaggle/bin/kaggle auth login
    log "Submitting the final E5 + BM25 + BGE job to $KAGGLE_KERNEL"
    "$PYTHON" tools/kaggle_remote.py check
    "$PYTHON" tools/kaggle_remote.py push --kernel "$KAGGLE_KERNEL" --config remote_training/hybrid_bge.json
    echo "Job submitted (~1 h on a T4). Follow it with:"
    echo "  $PYTHON tools/kaggle_remote.py logs --kernel $KAGGLE_KERNEL --follow"
    echo "Then run: KAGGLE_KERNEL=$KAGGLE_KERNEL ./reproduce.sh kaggle-score"
}

stage_kaggle_score() {
    : "${KAGGLE_KERNEL:?Set KAGGLE_KERNEL to the kernel used for ./reproduce.sh kaggle}"
    "$PYTHON" tools/kaggle_remote.py status --kernel "$KAGGLE_KERNEL"
    "$PYTHON" tools/kaggle_remote.py outputs --kernel "$KAGGLE_KERNEL" --output kaggle-output/reproduction
    run_dir=$(dirname "$(find kaggle-output/reproduction -path '*ir_run*' -name test_predictions.tsv | head -1)")
    [[ -f "$run_dir/test_predictions.tsv" ]] || { echo "No ir_run/test_predictions.tsv in kaggle-output/reproduction" >&2; exit 1; }
    ensure_gold
    log "Checking $run_dir (GPU retraining may differ slightly from the archived run)"
    check final="$run_dir"
}

stages=("${@:-verify}")
[[ ${stages[0]} == all ]] && stages=(verify cpu gpu)
for s in "${stages[@]}"; do
    case $s in
        verify) stage_verify ;;
        cpu) stage_cpu ;;
        gpu) stage_gpu ;;
        kaggle) stage_kaggle ;;
        kaggle-score) stage_kaggle_score ;;
        *) echo "Unknown stage: $s (see the header of $0)" >&2; exit 2 ;;
    esac
done
