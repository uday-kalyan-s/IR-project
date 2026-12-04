# E5 + BM25 + BGE

This method retrieves papers using both lexical and semantic similarity, then
reranks a short candidate list with a cross-encoder. It is the current
dev-selected submission: **0.7031 dev MRR@5** and **0.6120 test MRR@5**.

The implementation is in [remote_training/train.py](../remote_training/train.py),
with settings in [hybrid_bge.json](../remote_training/hybrid_bge.json).
The completed experiment, frozen predictions, and plots are archived in
[runs/e5_bge_budget/](../runs/e5_bge_budget/README.md).

## Training the retriever

The shared Sentence Transformers bi-encoder starts from `intfloat/e5-base-v2`.
Paper text is the title followed by the abstract. Tweets receive the `query: `
prefix and papers the `passage: ` prefix. Normalized embeddings are compared
by cosine similarity.

For each of the 12,853 training tweets, BM25 retrieves 30 papers and the
highest-ranked paper other than the labeled source becomes the hard negative.
Each batch contains the tweets, their positive papers, and these hard negatives.
Cross-entropy trains each tweet to select its positive from all documents in
the batch, using cosine scores multiplied by 20. Documents matching the tweet's
gold paper elsewhere in the batch are masked so they do not become false
negatives. Mining and gradient updates use training labels only.

| Setting | Value |
|---|---|
| Epochs / optimizer steps | 1 / 1,607 |
| Training batch size | 8 |
| Maximum E5 input length | 384 tokens |
| Optimizer / learning rate | AdamW / `1e-5` |
| Schedule | 10% warmup, then linear decay |
| Precision | FP16 forward pass; FP32 similarities, masking, and loss |
| Gradient clipping | Norm 1.0 |
| Seed | 42 |

## Retrieval and reranking

BM25 and the trained E5 each retrieve 100 papers from the 7,718-paper
collection. Reciprocal rank fusion combines the two lists:

```text
RRF(paper) = sum over retrievers of 1 / (60 + rank(paper))
```

A paper contributes only through lists in which it appears. This lets BM25
retain exact scientific terms while E5 retrieves semantic matches.

The released `BAAI/bge-reranker-v2-m3` weights score each tweet and candidate
paper jointly. BGE receives no additional task training. It uses FP16,
512-token inputs, and batch size 8. For the selected system, only the first
20 fused candidates are reranked. Within that prefix, the final score is:

```text
score(paper) = 0.5 / (60 + retrieval_rank) + 0.5 / (60 + BGE_rank)
```

Ranks start at 1. BGE ranks come from descending cross-encoder scores within
the prefix. Equal scores retain the initial retrieval order. Candidates after
the prefix keep their order, and the system returns the first five distinct
paper IDs. The blend retains useful evidence from the retrieval ranking.

```text
                            Tweet
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
       BM25 lexical search           Fine-tuned E5 embedding
              │                      Cosine search over papers
              ▼                               ▼
           Top 100                         Top 100
              └───────────────┬───────────────┘
                              ▼
                Reciprocal rank fusion (k=60)
                              │
                              ▼
                 First 20 candidate papers
                              │
                              ▼
               Pretrained BGE cross-encoder
                              │
                              ▼
           Equal blend of retrieval and BGE reciprocal ranks
                              │
                              ▼
                       Top 5 paper IDs
```

## Development selection and evaluation

Development compares BM25, pretrained E5, trained E5, and both BM25/E5
fusions. The best retrieval variant supplies 40 candidates per dev tweet to
BGE. Those scores are reused to compare depths 10, 20, and 40 with BGE rank
weights 0.5 and 1.0; weight 1.0 uses pure BGE ordering within the prefix.
All retrieval and reranking variants compete by dev MRR@5, with dev MRR@1
as the tiebreaker.

Dev selected `hybrid_trained_rerank_d20_w0.5`. Its MRR@5 improves from
0.6350 for BM25 to 0.6925 for trained E5/BM25 fusion and 0.7031 after
reranking. [All 11 dev ablations](../runs/e5_bge_budget/results.md).

The choice was frozen before generating predictions for the 1,446 test
tweets. Those predictions were scored once, giving **0.5477 test MRR@1**
and **0.6120 test MRR@5**. Test gold was used only for final scoring; settings
were unchanged afterward. The workflow uses open weights on Kaggle, without
LLM inference APIs or additional labeled training sets.

## Runtime and reproduction

The successful experiment took **51.3 minutes on one Tesla T4**, including
**12.4 minutes of retriever training**. The complete test prediction stage
took about **12.6 minutes**. Depth-20 BGE reranking averaged approximately
**0.40 seconds per tweet across batches**; this is throughput, rather than
single-request latency. [Timing table and measurement basis](../runs/e5_bge_budget/README.md#runtime-and-inference).

Use the [remote training instructions](../remote_training/README.md) to launch
from the VS Code terminal. Exact model revisions and software versions are
saved in the run's [config](../runs/e5_bge_budget/config.json) and
[environment](../runs/e5_bge_budget/environment.txt); source and prediction
hashes remain in the archive.

## Relation to the other methods

This experiment combines trained E5 retrieval with lexical fusion and a
released BGE reranker. The [remote training overview](../remote_training/README.md#recommended-experiment-e5--bm25--bge)
records its AIRwaves and Deep Retrieval references. It is an adaptation for
the available compute budget. The separate
[Deep Retrieval implementation](deep_retrieval.md) uses INF-Retriever
candidates, and the [older E5 pipeline](../neural-ir/README.md) has its own
training recipe and results.
