# Scientific Claim Source Retrieval: Neural Pipeline (CheckThat! 2025 Task 4b)

[Back to the project submission and methods](../README.md) · [Combined results](../runs/results.md)

## 1. Introduction

Given a tweet that refers to a scientific paper without a link, this system returns the five most likely papers (`cord_uid`) from the 7,718-paper CORD-19 collection. The final system combines BM25 with a fine-tuned E5 dense retriever using reciprocal rank fusion. It reaches **0.6850 dev MRR@5** and **0.5928 test MRR@5**. All models are open-source, and no LLM API is used.

## 2. Method

Each paper is represented by `title + ". " + abstract`. Each tweet is used as the query. Every component is trained or tuned on the train and dev splits only. The test split is used once per system, after the system was chosen on dev.

1. **BM25 baseline** (`src/bm25.py`): `rank_bm25` BM25Okapi with `k1=1.2`, `b=0.75`. Text is lowercased, split into alphanumeric tokens, and filtered with a small stopword list.
2. **Dense retrieval** (`src/dense.py`): `intfloat/e5-base-v2`, cosine similarity on normalized embeddings. Papers use the `passage:` prefix and tweets use `query:`. The top 100 candidates are kept.
3. **Hybrid retrieval** (`src/fuse.py`): reciprocal rank fusion of the BM25 and dense top-100 lists with `k=60`.
4. **Fine-tuned dense retriever** (`src/build_negatives.py`, `src/train_dense.py`):
   - Hard negatives: for each training tweet, one paper is sampled from BM25 ranks 1 to 30, with the gold paper removed (`n_neg=1`, seed 42).
   - Loss: MultipleNegativesRankingLoss on (query, gold, hard negative) triples. The batch uses in-batch negatives as well.
   - Settings: 1 epoch over 12,853 triples, batch size 32, learning rate 2e-5, 10% warmup, max sequence length 256.
5. **Cross-encoder reranker** (`src/train_rerank.py`, `src/rerank.py`): `cross-encoder/ms-marco-MiniLM-L-6-v2` fine-tuned with binary labels (gold pair = 1, hard-negative pair = 0). Settings: 1 epoch, batch size 16, learning rate 2e-5, max length 256. It reranks the top 30 hybrid candidates.

The systems evaluated are:

| System | Components |
|---|---|
| `bm25` | BM25 |
| `dense_zs` | E5-base-v2, no training |
| `hybrid_zs` | BM25 + E5-base-v2 (zero-shot), RRF |
| `dense_ft` | Fine-tuned E5-base-v2 |
| `hybrid_ft` | BM25 + fine-tuned E5, RRF (**final system**) |
| `hybrid_ft_rerank` | `hybrid_ft` top 30 reranked by the fine-tuned cross-encoder |

Selection rule: the final system is the one with the highest dev MRR@5. That is `hybrid_ft`.

## 3. Results

Dev results use 1,400 tweets. The local scorer (`evaluate_4b.py`) applies the Task 4b reciprocal-rank metric to the 1,446 test predictions.

| System | Dev MRR@1 | Dev MRR@5 | Dev Recall@100 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|---:|
| `bm25` | 0.5850 | 0.6353 | 0.8686 | 0.4585 | 0.5136 |
| `dense_zs` | 0.5800 | 0.6375 | 0.9107 | 0.4454 | 0.5186 |
| `hybrid_zs` | 0.6250 | 0.6813 | 0.9214 | 0.4889 | 0.5601 |
| `dense_ft` | 0.6079 | 0.6645 | 0.9421 | 0.5311 | 0.6049 |
| **`hybrid_ft` (final)** | **0.6229** | **0.6850** | **0.9407** | **0.5242** | **0.5928** |
| `hybrid_ft_rerank` | 0.5586 | 0.6260 | 0.8871* | 0.5007 | 0.5657 |

\* `hybrid_ft_rerank` reranks only the top 30 candidates, so its recall is at depth 30 and is not directly comparable to the depth-100 values.

What each component adds on dev MRR@5:

- BM25 to zero-shot dense: +0.002
- BM25 to hybrid (zero-shot): +0.046
- Fine-tuning the dense model (zero-shot to fine-tuned): +0.027
- Hybrid zero-shot to hybrid fine-tuned (final): +0.004
- Adding the cross-encoder reranker to the final system: -0.059

The test `dense_ft` system scores higher than the final system on test (0.6049 vs 0.5928). It was not chosen because the choice was made on dev. Its numbers are reported as an ablation.

## 4. Discussion

The project uses several topics from the course. BM25 is an inverted-index ranking function built on term frequency, inverse document frequency, and length normalization. Dense retrieval represents tweets and papers as vectors and ranks by cosine similarity. Reciprocal rank fusion combines two rankings without needing comparable scores. Contrastive fine-tuning with hard negatives adapts the embedding model to this domain. Cross-encoder reranking scores each tweet-paper pair jointly.

Hybrid retrieval gave the largest gain over the baseline, and fine-tuning helped most for the dense model on test. Fine-tuning the dense model improved candidate recall at depth 100 from 0.9214 to 0.9407 on dev.

The reranker reduced dev MRR@5 by 0.059. A likely cause is a training mismatch: the reranker was trained on BM25 hard negatives, but at inference it reorders candidates from the hybrid system. The hybrid system's candidates are different, so the reranker sees a distribution it was not trained on. Training the reranker on hybrid candidates, using more epochs and more negatives per query, would be the first thing to test next. The reranker is reported as a negative result, not used as the final system.

## 5. How to run

Run the commands from `neural-ir/` using Python 3.10 or newer. The saved training runs used a Kaggle T4. Zero-shot and BM25 runs work on CPU.

### Setup

```bash
pip install -r requirements.txt
```

Copy these five files from the course data into `data/`:

- `subtask4b_collection_data.pkl`
- `subtask4b_query_tweets_train.tsv`
- `subtask4b_query_tweets_dev.tsv`
- `subtask4b_query_tweets_test.tsv`
- `subtask4b_query_tweets_test_gold.tsv` (only for the final scoring step)

Run the training commands below to recreate `models/dense-ft` and `models/cross-ft`. The repository includes frozen predictions and metrics for this E5 pipeline. Its trained checkpoints are local training outputs.

### Sanity check

```bash
python -m pytest -q
```

### Training (train split only)

```bash
python -m src.build_negatives --n_neg 1
python -m src.train_dense --triples cache/train_triples_n1.jsonl --max_seq 256
python -m src.train_rerank --triples cache/train_triples_n1.jsonl
```

### Dev experiments

```bash
python -m src.run --split dev --system bm25
python -m src.run --split dev --system dense_zs
python -m src.run --split dev --system hybrid_zs
python -m src.run --split dev --system dense_ft
python -m src.run --split dev --system hybrid_ft
python -m src.run --split dev --system hybrid_ft_rerank
python -m src.summarize
```

### Test predictions and scoring

The final system was chosen on dev. The test split was run once per system.

```bash
python -m src.run --split test --system hybrid_ft
cp predictions/test_hybrid_ft.tsv predictions/test_predictions.tsv
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --pred predictions/test_predictions.tsv
```

For the ablation test scores, run the same commands with `bm25`, `dense_zs`, `hybrid_zs`, `dense_ft`, and `hybrid_ft_rerank`, then score each file with `evaluate_4b.py`.

### Output files

- `results/dev_<system>.json`: dev metrics and configuration for each system
- `predictions/dev_<system>.tsv`, `predictions/test_<system>.tsv`: top-5 predictions
- `predictions/test_predictions.tsv`: final test predictions for the chosen system
- `results/summary_table.md`: the summary table

### Software versions

The runs used Python 3.13, `sentence-transformers` 3.x, `transformers`, `accelerate`, and `rank-bm25`. Record the exact versions with `pip freeze > results/environment.txt`.

### Reproduction notes

- Seed: 42 for Python, NumPy, and PyTorch.
- BM25 dev MRR@5 is 0.6353, close to the 0.635 reported by the group's BM25 baseline. Small differences come from the tokenizer.
- Results on a different GPU may differ slightly because of floating-point nondeterminism.
