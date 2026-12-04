# Scientific Claim Source Retrieval

## Introduction

Given a tweet that implicitly refers to a scientific paper, this project ranks five likely sources from the 7,718 papers in the CheckThat! 2025 Task 4b CORD-19 collection. Four CPU approaches and three optional projects (COIL, Deep Retrieval, and SPLADE) share the same data, BM25 baseline, prediction format, and MRR scorer.

## Method

| Project | Research question | Methods and development settings |
|---|---|---|
| `field-feedback` | Do title weighting and feedback help recover papers whose vocabulary differs from the tweet? | Compare BM25, BM25F, and BM25F with pseudo relevance feedback. BM25F uses `k1=1.2`, `b_title=0.30`, `b_abstract=0.75`, and title weight 1, 2, or 3. Feedback uses up to five initial results, retains 12 terms, and interpolates their weights with the query at 0.15, 0.30, or 0.45. |
| `latent-semantic` | Does a compact semantic space complement exact word matching? | Compare BM25, word TF-IDF cosine, LSI cosine, and BM25 plus LSI. Fit log-TF and smoothed IDF on the papers. Fit a seeded randomized truncated SVD and try 32, 64, and 128 dimensions. Reciprocal rank fusion combines each retriever's top 100 with `k=20` or `k=60`. |
| `trained-reranker` | Can labeled training pairs improve the ranking of BM25 candidates? | Fit a linear pairwise logistic ranker on the training split's gold IDs and up to eight hard negatives per tweet. Use full, title, and abstract BM25 scores, title and abstract term and phrase coverage, and title character trigram coverage. Compare BM25, reranking at depths 30 and 100, and a top-30 blend with BM25. Tune L2 at 0.01 and 0.10 and the blend's BM25 weight at 0.25 and 0.50. |
| `quantity-evidence` | Does contextual matching of study quantities improve sentence evidence ranking? | Retrieve 30 BM25 candidates and select one abstract sentence per paper by IDF-weighted overlap. Compare BM25, lexical sentence evidence, and a quantity bonus at weights 0.03, 0.06, 0.10, 0.20, and 0.35. The bonus matches durations, percentages, and explicit study sample sizes with nearby outcome and direction cues. |

The BM25 baseline in each project scores the joined title and abstract using `k1=1.2` and `b=0.75`. The supervised ranker uses all 12,853 training tweets. It includes each gold paper even when BM25 missed it. It mines negatives at ranks 1, 2, 3, 4, 8, 16, 24, and 40 after removing the gold paper from the top 41.

The optional `neural` profile for `quantity-evidence` adds E5-small-v2 cosine retrieval, rank fusion of the top 100 BM25 and dense candidates with `k=60`, and MiniLM-L6-v2 scoring of the full abstract and selected sentence. It reranks the same 30 fused candidates in the neural ablations. The released weights run locally and require no LLM API. [E5 model card](https://huggingface.co/intfloat/e5-small-v2) · [MiniLM model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)

Development evaluates every variant on 1,400 labeled tweets. It freezes the highest-MRR@5 variant in each ablation family and the best system across the projects included in the run. MRR@1 breaks ties, then the declared variant order. Prediction uses the 1,446 unlabeled test tweets. The scorer reads test gold after the frozen predictions have been saved.

## Results

### Default CPU benchmark

<!-- BENCHMARK_RESULTS_START -->

Dataset: CheckThat! 2025 Task 4b. Quantity profile: `cpu`.

Selected on dev: **Supervised pairwise reranking** (`pairwise_blend_l2_0p1_bm25_0p5`).

| Project | Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---|---:|---:|---:|---:|
| Field-aware BM25 and feedback | `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| Field-aware BM25 and feedback | **`bm25f_title_3`** | 0.6000 | 0.6430 | 0.4834 | 0.5349 |
| Field-aware BM25 and feedback | `bm25f_prf_title_3_alpha_0.15` | 0.5971 | 0.6392 | 0.4820 | 0.5360 |
| Latent semantic retrieval | **`bm25`** | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| Latent semantic retrieval | `tfidf` | 0.5521 | 0.6077 | 0.4156 | 0.4825 |
| Latent semantic retrieval | `lsi_128` | 0.3457 | 0.4095 | 0.2289 | 0.2936 |
| Latent semantic retrieval | `bm25_lsi_128_rrf_20` | 0.4750 | 0.5443 | 0.3520 | 0.4285 |
| Supervised pairwise reranking | `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| Supervised pairwise reranking | `pairwise_l2_0p1` | 0.5607 | 0.6043 | 0.4716 | 0.5135 |
| Supervised pairwise reranking | `pairwise_deep_l2_0p1` | 0.5443 | 0.5852 | 0.4689 | 0.5052 |
| Supervised pairwise reranking | **`pairwise_blend_l2_0p1_bm25_0p5`** | 0.6136 | 0.6554 | 0.4945 | 0.5438 |
| Quantity and sentence evidence | **`bm25`** | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| Quantity and sentence evidence | `sentence` | 0.5793 | 0.6240 | 0.4613 | 0.5145 |
| Quantity and sentence evidence | `sentence_quantity_0.2` | 0.5800 | 0.6244 | 0.4627 | 0.5156 |

Dev candidate recall: Supervised pairwise reranking (`bm25_at_30`) 0.8107, Supervised pairwise reranking (`bm25_at_100`) 0.8650, Quantity and sentence evidence (`bm25_top30`) 0.8107.

The benchmark ran on CPU with Python 3.14.0, NumPy 2.4.0, and pandas 2.3.3.

<!-- BENCHMARK_RESULTS_END -->

### Optional runs

Each row shows the method selected on dev in its own run. The reports include the shared BM25 baseline and the frozen variants.

| Run | Dev-selected method | Dev MRR@5 | Test MRR@5 |
|---|---|---:|---:|
| [COIL](runs/coil_runs/results.md) | `bm25_coil_rrf_60` | 0.6519 | 0.5412 |
| [Deep Retrieval small](runs/deep_retrieval_small/results.md) | `rerank` | 0.6981 | 0.5988 |
| [SPLADE zero-shot](runs/splade_zeroshot/results.md) | `bm25_splade_rrf_20` | 0.6500 | 0.5620 |
| [SPLADE fusion and fine-tuning](runs/splade_ft/results.md) | `splade_meta_blend_0p6` | 0.6841 | 0.5829 |

See the [combined results](runs/results.md) for the overall ranking and all dev variants.

## Discussion

The comparison uses inverse document frequency and BM25 for lexical relevance, SVD and cosine similarity for latent semantic indexing, reciprocal rank fusion for combining candidate rankings, and supervised learning to rank for adjusting candidate order. Candidate recall measures whether the correct paper is available to a reranker. Reciprocal rank measures how early it appears in the top five. The quantity experiment also reports MRR for development tweets with and without a detectable quantity in `runs/dev_metrics.json`.

The selected blend improves MRR@5 over BM25 by 0.0204 on dev and 0.0247 on test. Title weighting also improves BM25 on both splits. Feedback gives a small test gain over title weighting at the same title weight, while its dev score is lower. LSI fusion trails BM25 in this setting. On the 275 dev tweets with detected quantities, the quantity bonus moves sentence MRR@5 from 0.6065 to 0.6084.

## How to run

Open a terminal in this folder. Use Python 3.10 or newer. All four default projects run on CPU using NumPy and pandas.

```bash
python -m pip install -r requirements.txt
python -m ir_project full --output-dir reproduce --readme README.md
```

The full command fetches the appropriate files at each stage, tunes on dev, predicts test, scores the frozen predictions, and updates this README. Use a fresh output directory such as `reproduce`; the included `runs` directory holds the completed experiment.

If you already have the instructor's files, place them in a `data` folder and run `python -m ir_project full --data-dir data --output-dir reproduce --skip-download --readme README.md`. Use the original `subtask4b_collection_data.pkl` plus the `subtask4b_query_tweets_{train,dev,test,test_gold}.tsv` files. [Organizer's dataset and scorer](https://gitlab.com/checkthat_lab/clef2025-checkthat-lab/-/tree/main/task4/subtask_4b) · [Task definition and metric](https://checkthat.gitlab.io/clef2025/task4/)

Run the stages separately to inspect development before predicting or to resume after a data download fails:

```bash
python fetch_data.py dev --data-dir data
python -m ir_project dev --data-dir data --output-dir reproduce
python fetch_data.py test --data-dir data
python -m ir_project predict --data-dir data --output-dir reproduce
python fetch_data.py score --data-dir data
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --run-dir reproduce --readme README.md
```

To run one approach, add `--project field-feedback`, `--project latent-semantic`, `--project trained-reranker`, or `--project quantity-evidence` to `full` or `dev`, and use a separate output directory. `predict` reads the selected projects from that directory's `dev_config.json`.

You can run the neural quantity experiment in a separate directory on a CUDA machine. Install a CUDA-enabled PyTorch build in that environment. The model checkpoints download on the first run.

```bash
python -m pip install -r requirements-neural.txt
python -m ir_project full --project quantity-evidence --profile neural --device cuda --output-dir reproduce_neural
```

For a quick offline workflow check, run `python -m ir_project smoke`. On Kaggle, import `run_on_kaggle.ipynb` and attach `IR_Four_Projects.zip` as an input. The notebook runs the CPU experiment by default.

[`runs/test_predictions.tsv`](runs/test_predictions.tsv) contains the default CPU benchmark's selected predictions. Its header is `post_id` followed by `preds`, and each `preds` value is a Python list of five distinct `cord_uid` strings. The project subdirectories contain predictions for each frozen ablation. Keep the README and the selected prediction file in the repository you submit.

## COIL

The optional `coil` project ranks papers with contextualized exact lexical match ([Gao et al., 2021](https://arxiv.org/abs/2104.07186)). It uses the model class from the [authors' repository](https://github.com/luyug/COIL) and their MS MARCO passage checkpoint. The checkpoint is not fine-tuned on the tweet training split. Tweets are truncated to 128 tokens and title plus abstract to 512 tokens.

| Variant | Score |
|---|---|
| `bm25` | The shared BM25 baseline |
| `coil_tok_only` | Contextualized exact token match from the full checkpoint. This differs from the paper's separately trained COIL-tok. |
| `coil_cls_only` | CLS vector similarity |
| `coil_full` | Token match plus CLS similarity |
| `bm25_coil_rrf_60` | Reciprocal rank fusion of the top 100 from BM25 and `coil_full` |

Set it up once from the project folder, with `requirements-neural.txt` and a PyTorch build installed:

```bash
git clone https://github.com/luyug/COIL.git external/COIL/repo
git -C external/COIL/repo checkout 6d15679f9ddb8f29c814d19e674333511c45feb3
python fetch_coil.py
```

Then run COIL alone, or add `--with-coil` to compare it with the four other projects. Use a new output directory.

```bash
python -m ir_project full --project coil --skip-download --output-dir coil_runs
python -m ir_project full --with-coil --skip-download --output-dir coil_runs_all
```

Omit `--skip-download` if `data` does not yet hold the official files. Use `--batch-size` to fit GPU memory. `python fetch_coil.py --checkpoint base` fetches the model trained without mined hard negatives; select it by setting `COIL_CHECKPOINT=external/COIL/checkpoints/base`.

## Deep Retrieval reimplementation

The optional `deep-retrieval` project reimplements the third-placed CheckThat! 2025 Task 4b system ([Sager et al.](https://arxiv.org/abs/2505.23250)) from its paper, because the authors did not release code. It unions the top 30 from BM25 over BPE subwords with the top 100 from INF-Retriever dense search, then rescores them with a cross-encoder. `external/DeepRetrieval/NOTES.md` lists each difference from the paper.

| Profile | Dense retriever | Reranker | Hardware |
|---|---|---|---|
| `small` (default) | INF-Retriever-v1-1.5B, not fine-tuned, 1,024 tokens | bge-reranker-v2-m3 | GPU with about 6 GB |
| `paper` | INF-Retriever-v1 (7B), LoRA fine-tuned on the training tweets, 8,192 tokens | bge-reranker-v2-gemma | Large GPU; the authors used two A100s |

Variants: `bm25` (shared baseline), `bm25_bpe`, `dense`, and `rerank`. The retriever loads its own model code from Hugging Face at a pinned revision.

```bash
python -m pip install -r requirements-deep.txt
python -m ir_project full --project deep-retrieval --skip-download --batch-size 8 --output-dir runs/deep_retrieval_small
python -m ir_project full --project deep-retrieval --deep-profile paper --skip-download --batch-size 8 --output-dir runs/deep_retrieval_paper
```

## Learned sparse retrieval (SPLADE)

The optional `learned-sparse` project uses the pretrained NAVER SPLADE++ checkpoint. It encodes cleaned tweets up to 128 tokens and papers up to 512 tokens, then ranks by sparse dot product using cached document postings. `splade_text` indexes title and abstract. `splade_enriched` also indexes the available author, journal, and publication date fields. [Checkpoint and model card](https://huggingface.co/naver/splade-cocondenser-ensembledistil)

The original RRF variants combine the top 100 from `bm25_meta_clean` and `splade_enriched` at `k=20` or `k=60`. The added zero-shot variants combine metadata-aware BM25 with title-and-abstract SPLADE using RRF at `k=20` or a dev-selected weight of `0.5` or `0.6` on the SPLADE score. Blending scales each retriever's scores to [0, 1] per query over the union of both top-100 lists.

The `splade_ft` variants fine-tune on the labeled training split for two epochs using two hard negatives per tweet, in-batch negatives, and FLOPS sparsity regularization. They compare the fine-tuned retriever alone and fused with metadata-aware BM25. Prediction reuses the hard negatives and checkpoint from the dev run.

### Fusion and fine-tuning benchmark

Dev selected the zero-shot score blend (`splade_meta_blend_0p6`) with **0.6841 MRR@5**. Its frozen test score was **0.5829 MRR@5**, compared with **0.5191** for the shared BM25 baseline.

| Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| `bm25_meta_clean` | 0.5921 | 0.6371 | 0.4654 | 0.5216 |
| `splade_text` | 0.5957 | 0.6477 | 0.4931 | 0.5537 |
| `splade_enriched` | 0.5779 | 0.6290 | 0.4938 | 0.5536 |
| `bm25_splade_rrf_20` | 0.5936 | 0.6500 | 0.5007 | 0.5624 |
| `splade_meta_rrf_20` | 0.6093 | 0.6648 | 0.4979 | 0.5639 |
| **`splade_meta_blend_0p6`** | 0.6364 | 0.6841 | 0.5249 | 0.5829 |
| `splade_ft` | 0.4064 | 0.4645 | 0.3645 | 0.4191 |
| `splade_ft_meta_rrf_20` | 0.5643 | 0.6288 | 0.4896 | 0.5586 |
| `splade_ft_meta_blend_0p6` | 0.6136 | 0.6633 | 0.5346 | 0.5926 |

The fine-tuned score blend achieved the highest test MRR@5 within this SPLADE run (**0.5926**) and scored **0.6633** on dev. The frozen submission follows the dev selection. Standalone fine-tuning reduced dev MRR@5 from **0.6477** to **0.4645** and recall@100 from **0.8986** to **0.7964**, while mean training loss fell from **4.0214** to **0.8775** over two epochs.

| Dev candidate set | Recall@100 |
|---|---:|
| `bm25_meta_clean_top100` | 0.8686 |
| `splade_text_top100` | 0.8986 |
| `splade_enriched_top100` | 0.8764 |
| `splade_ft_top100` | 0.7964 |

[Run report](runs/splade_ft/results.md) · [All 12 dev variants](runs/splade_ft/dev_metrics.json) · [Frozen test predictions](runs/splade_ft/test_predictions.tsv) · [Fine-tuned blend predictions](runs/splade_ft/learned-sparse/test_splade_ft_meta_blend_0p6.tsv)

The fine-tuned checkpoint is public on Hugging Face. The restoration instructions pin the exact checkpoint for the frozen run. [Hugging Face model](https://huggingface.co/balasiva2006/checkthat-splade-finetuned) · [Restore instructions](models/splade-finetuned/README.md)

### Saved zero-shot benchmark

This table records the original zero-shot run.

| Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| `bm25_meta_clean` | 0.5921 | 0.6371 | 0.4654 | 0.5216 |
| `splade_text` | 0.5957 | 0.6477 | 0.4931 | 0.5537 |
| `splade_enriched` | 0.5779 | 0.6290 | 0.4938 | 0.5534 |
| **`bm25_splade_rrf_20`** | 0.5936 | **0.6500** | **0.5000** | **0.5620** |

Fusion with `k=20` was selected on dev and improved test MRR@5 by **0.0429** over the shared BM25 baseline. Among the standalone SPLADE variants, title and abstract led on dev MRR@5 and recall@100. Dev recall@100 was **0.8986** for `splade_text`, **0.8764** for `splade_enriched`, and **0.8686** for `bm25_meta_clean`. The BM25 metadata variant applies tweet cleaning and metadata together.

The saved run used CUDA and reused both document indexes for test prediction. See the [full report](runs/splade_zeroshot/results.md) and the [1,446 frozen test rankings](runs/splade_zeroshot/test_predictions.tsv).

Install a CUDA-enabled PyTorch build version 2.6 or newer and use a fresh output directory. Run `python fetch_data.py dev --data-dir data` if the collection, train, or dev files are missing.

```bash
python -m pip install -r requirements-neural.txt
python -m ir_project dev --project learned-sparse --data-dir data --device cuda --batch-size 16 --output-dir runs/splade_ft_dev
```

The CLI batch size controls mining and inference. Training uses four tweets per microbatch and accumulates four microbatches per update. On the full training split, each epoch has 3,214 microbatches and 804 scheduled optimizer updates.

Use `runs/splade_ft_dev/dev_metrics.json` to inspect all 12 variants. `dev_results.md` lists the frozen family winners, and the console logs the mean loss each epoch. Use the same output directory for `predict` and keep its `learned-sparse/cache` subdirectory so prediction can reuse the dev checkpoint and mined negatives.

Add `--with-learned-sparse` to include SPLADE when running the default projects together.

## Team

| Name | Roll number | Contribution |
|---|---|---|
| Nikilesh Thotamsetty | 24AI10012 | Add your actual contribution. |
| Add other group members if applicable | | |
