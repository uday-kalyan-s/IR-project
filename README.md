# Scientific Claim Source Retrieval

This project ranks the five scientific papers most likely to be referenced by a tweet in CheckThat! 2025 Task 4b. The collection contains 7,718 CORD-19 papers. There are 12,853 labeled training tweets, 1,400 dev tweets, and 1,446 test tweets. Rankers return five distinct paper IDs per tweet.

## Submission

**Deep Retrieval small** (`rerank`) is the submission choice across the archived experiments. It led on dev with **0.6981 MRR@5** and scored **0.5988 MRR@5** on test. [Submission predictions](runs/deep_retrieval_small/test_predictions.tsv) · [Deep Retrieval run](runs/deep_retrieval_small/results.md)

The standalone fine-tuned E5 retriever scored **0.6049** on test and **0.6645** on dev. It is reported as an ablation. The E5 pipeline selected its hybrid variant on dev (**0.6850** dev, **0.5928** test). [Full comparison and ablations](runs/results.md)

Models use the train split when supervised. Selection uses dev MRR@5, with dev MRR@1 breaking ties in the shared workflow. MRR@5 averages the reciprocal rank of the correct paper, with zero assigned when it falls outside the top five. Candidate recall measures how often the correct paper reaches the candidate pool.

## Methods and results

Each row shows the dev-selected variant for that method family. The four CPU projects, COIL, Deep Retrieval, and SPLADE share a title-and-abstract BM25 baseline (0.6350 dev, 0.5191 test MRR@5). The E5 pipeline uses a separate BM25 implementation with stopword filtering (0.6353 dev, 0.5136 test).

| Method | How it works | Selected variant | Dev MRR@5 | Test MRR@5 |
|---|---|---|---:|---:|
| Deep Retrieval small | Unions BPE BM25 top 30 and INF-Retriever top 100, then uses a cross-encoder to rerank the candidates. | `rerank` | 0.6981 | 0.5988 |
| Neural E5 pipeline | Uses cosine retrieval with E5-base-v2, contrastive fine-tuning on BM25 hard negatives, and RRF. A separately fine-tuned cross-encoder reranks the hybrid top 30 in one ablation. | `hybrid_ft` | 0.6850 | 0.5928 |
| SPLADE | Uses sparse vocabulary weights from SPLADE++ and compares enriched documents, retrieval fusion, and hard-negative fine-tuning. The selected variant blends zero-shot SPLADE with metadata-aware BM25. | `splade_meta_blend_0p6` | 0.6841 | 0.5829 |
| Supervised pairwise reranking | Learns a logistic ranking model from gold papers and BM25 hard negatives using field scores and lexical coverage. The selected variant blends model and BM25 scores. | `pairwise_blend_l2_0p1_bm25_0p5` | 0.6554 | 0.5438 |
| COIL | Scores exact token matches with contextual embeddings and compares token-only, CLS-only, and combined scores. The selected variant fuses full COIL with BM25. | `bm25_coil_rrf_60` | 0.6519 | 0.5412 |
| Field weighting and feedback | BM25F weights titles and abstracts separately. The feedback variants expand the tweet using terms from the first retrieval pass. | `bm25f_title_3` | 0.6430 | 0.5349 |
| Latent semantic retrieval | Compares word TF-IDF cosine, truncated-SVD representations, and reciprocal rank fusion (RRF) with BM25. | `bm25` | 0.6350 | 0.5191 |
| Quantity and sentence evidence | Reranks BM25 candidates using title and sentence overlap, with an optional bonus for contextual duration, percentage, and sample-size matches. | `bm25` | 0.6350 | 0.5191 |

Title weighting and supervised blending improved the CPU baseline. The LSI and quantity ablations finished below it. Candidate recall reached **0.9400** for the Deep Retrieval pool. In SPLADE, fine-tuning lowered standalone dev recall@100 from **0.8986** to **0.7964**, while its fine-tuned score blend reached **0.5926** test MRR@5. In the E5 pipeline, cross-encoder reranking lowered dev MRR@5 from **0.6850** to **0.6260**. [All variant scores, candidate recall, and run times](runs/results.md)

### All results ranked by dev MRR@5

The table includes all 73 archived run/variant entries, including the 29 evaluated only on dev. Rows are sorted by descending dev MRR@5, then dev MRR@1. Bold marks each project or run’s dev selection. A dash marks an unscored test variant.

| Rank | Project or run | Variant | Dev MRR@5 | Dev MRR@1 | Test MRR@5 | Test MRR@1 |
|---:|---|---|---:|---:|---:|---:|
| 1 | Deep Retrieval small | **`rerank`** | 0.6981 | 0.6486 | 0.5988 | 0.5346 |
| 2 | E5 neural pipeline | **`hybrid_ft`** | 0.6850 | 0.6229 | 0.5928 | 0.5242 |
| 3 | SPLADE fusion and fine-tuning | **`splade_meta_blend_0p6`** | 0.6841 | 0.6364 | 0.5829 | 0.5249 |
| 4 | SPLADE fusion and fine-tuning | `splade_meta_blend_0p5` | 0.6820 | 0.6343 | — | — |
| 5 | E5 neural pipeline | `hybrid_zs` | 0.6813 | 0.6250 | 0.5601 | 0.4889 |
| 6 | Deep Retrieval small | `dense` | 0.6677 | 0.6100 | 0.5681 | 0.4931 |
| 7 | SPLADE fusion and fine-tuning | `splade_meta_rrf_20` | 0.6648 | 0.6093 | 0.5639 | 0.4979 |
| 8 | E5 neural pipeline | `dense_ft` | 0.6645 | 0.6079 | 0.6049 | 0.5311 |
| 9 | SPLADE fusion and fine-tuning | `splade_ft_meta_blend_0p6` | 0.6633 | 0.6136 | 0.5926 | 0.5346 |
| 10 | Supervised pairwise reranking | **`pairwise_blend_l2_0p1_bm25_0p5`** | 0.6554 | 0.6136 | 0.5438 | 0.4945 |
| 11 | Supervised pairwise reranking | `pairwise_blend_l2_0p01_bm25_0p5` | 0.6546 | 0.6107 | — | — |
| 12 | COIL | **`bm25_coil_rrf_60`** | 0.6519 | 0.6043 | 0.5412 | 0.4834 |
| 13 | SPLADE fusion and fine-tuning | `bm25_splade_rrf_20` | 0.6500 | 0.5936 | 0.5624 | 0.5007 |
| 14 | SPLADE zero-shot | **`bm25_splade_rrf_20`** | 0.6500 | 0.5936 | 0.5620 | 0.5000 |
| 15 | SPLADE fusion and fine-tuning | `bm25_splade_rrf_60` | 0.6482 | 0.5921 | — | — |
| 16 | SPLADE zero-shot | `bm25_splade_rrf_60` | 0.6482 | 0.5921 | — | — |
| 17 | SPLADE fusion and fine-tuning | `splade_text` | 0.6477 | 0.5957 | 0.5537 | 0.4931 |
| 18 | SPLADE zero-shot | `splade_text` | 0.6477 | 0.5957 | 0.5537 | 0.4931 |
| 19 | Supervised pairwise reranking | `pairwise_blend_l2_0p1_bm25_0p25` | 0.6451 | 0.6043 | — | — |
| 20 | Field weighting and feedback | **`bm25f_title_3`** | 0.6430 | 0.6000 | 0.5349 | 0.4834 |
| 21 | Field weighting and feedback | `bm25f_title_2` | 0.6405 | 0.5957 | — | — |
| 22 | Field weighting and feedback | `bm25f_prf_title_3_alpha_0.15` | 0.6392 | 0.5971 | 0.5360 | 0.4820 |
| 23 | COIL | `coil_full` | 0.6387 | 0.5950 | 0.5408 | 0.4889 |
| 24 | E5 neural pipeline | `dense_zs` | 0.6375 | 0.5800 | 0.5186 | 0.4454 |
| 25 | SPLADE fusion and fine-tuning | `bm25_meta_clean` | 0.6371 | 0.5921 | 0.5216 | 0.4654 |
| 26 | SPLADE zero-shot | `bm25_meta_clean` | 0.6371 | 0.5921 | 0.5216 | 0.4654 |
| 27 | Field weighting and feedback | `bm25f_prf_title_2_alpha_0.15` | 0.6356 | 0.5914 | — | — |
| 28 | Field weighting and feedback | `bm25f_title_1` | 0.6354 | 0.5879 | — | — |
| 29 | E5 neural pipeline | `bm25` | 0.6353 | 0.5850 | 0.5136 | 0.4585 |
| 30 | COIL | `bm25` | 0.6350 | 0.5871 | 0.5191 | 0.4654 |
| 31 | Deep Retrieval small | `bm25` | 0.6350 | 0.5871 | 0.5191 | 0.4654 |
| 32 | Field weighting and feedback | `bm25` | 0.6350 | 0.5871 | 0.5191 | 0.4654 |
| 33 | Latent semantic retrieval | **`bm25`** | 0.6350 | 0.5871 | 0.5191 | 0.4654 |
| 34 | Quantity and sentence evidence | **`bm25`** | 0.6350 | 0.5871 | 0.5191 | 0.4654 |
| 35 | SPLADE fusion and fine-tuning | `bm25` | 0.6350 | 0.5871 | 0.5191 | 0.4654 |
| 36 | SPLADE zero-shot | `bm25` | 0.6350 | 0.5871 | 0.5191 | 0.4654 |
| 37 | Supervised pairwise reranking | `bm25` | 0.6350 | 0.5871 | 0.5191 | 0.4654 |
| 38 | Field weighting and feedback | `bm25f_prf_title_3_alpha_0.3` | 0.6314 | 0.5893 | — | — |
| 39 | Field weighting and feedback | `bm25f_prf_title_1_alpha_0.15` | 0.6299 | 0.5821 | — | — |
| 40 | SPLADE fusion and fine-tuning | `splade_enriched` | 0.6290 | 0.5779 | 0.5536 | 0.4938 |
| 41 | SPLADE zero-shot | `splade_enriched` | 0.6290 | 0.5779 | 0.5534 | 0.4938 |
| 42 | SPLADE fusion and fine-tuning | `splade_ft_meta_rrf_20` | 0.6288 | 0.5643 | 0.5586 | 0.4896 |
| 43 | Field weighting and feedback | `bm25f_prf_title_2_alpha_0.3` | 0.6266 | 0.5821 | — | — |
| 44 | Field weighting and feedback | `bm25f_prf_title_3_alpha_0.45` | 0.6263 | 0.5879 | — | — |
| 45 | E5 neural pipeline | `hybrid_ft_rerank` | 0.6260 | 0.5586 | 0.5657 | 0.5007 |
| 46 | Supervised pairwise reranking | `pairwise_blend_l2_0p01_bm25_0p25` | 0.6257 | 0.5807 | — | — |
| 47 | Quantity and sentence evidence | `sentence_quantity_0.2` | 0.6244 | 0.5800 | 0.5156 | 0.4627 |
| 48 | Quantity and sentence evidence | `sentence_quantity_0.35` | 0.6244 | 0.5800 | — | — |
| 49 | Deep Retrieval small | `bm25_bpe` | 0.6242 | 0.5729 | 0.5111 | 0.4523 |
| 50 | Quantity and sentence evidence | `sentence` | 0.6240 | 0.5793 | 0.5145 | 0.4613 |
| 51 | Quantity and sentence evidence | `sentence_quantity_0.03` | 0.6240 | 0.5793 | — | — |
| 52 | Quantity and sentence evidence | `sentence_quantity_0.06` | 0.6240 | 0.5793 | — | — |
| 53 | Quantity and sentence evidence | `sentence_quantity_0.1` | 0.6240 | 0.5793 | — | — |
| 54 | Field weighting and feedback | `bm25f_prf_title_1_alpha_0.3` | 0.6228 | 0.5764 | — | — |
| 55 | Field weighting and feedback | `bm25f_prf_title_2_alpha_0.45` | 0.6219 | 0.5814 | — | — |
| 56 | Field weighting and feedback | `bm25f_prf_title_1_alpha_0.45` | 0.6171 | 0.5736 | — | — |
| 57 | COIL | `coil_tok_only` | 0.6131 | 0.5714 | 0.5147 | 0.4661 |
| 58 | Latent semantic retrieval | `tfidf` | 0.6077 | 0.5521 | 0.4825 | 0.4156 |
| 59 | Supervised pairwise reranking | `pairwise_l2_0p1` | 0.6043 | 0.5607 | 0.5135 | 0.4716 |
| 60 | Supervised pairwise reranking | `pairwise_deep_l2_0p1` | 0.5852 | 0.5443 | 0.5052 | 0.4689 |
| 61 | Supervised pairwise reranking | `pairwise_l2_0p01` | 0.5608 | 0.5164 | — | — |
| 62 | Latent semantic retrieval | `bm25_lsi_128_rrf_20` | 0.5443 | 0.4750 | 0.4285 | 0.3520 |
| 63 | Latent semantic retrieval | `bm25_lsi_128_rrf_60` | 0.5356 | 0.4721 | — | — |
| 64 | Supervised pairwise reranking | `pairwise_deep_l2_0p01` | 0.5220 | 0.4893 | — | — |
| 65 | Latent semantic retrieval | `bm25_lsi_64_rrf_20` | 0.4786 | 0.4000 | — | — |
| 66 | SPLADE fusion and fine-tuning | `splade_ft` | 0.4645 | 0.4064 | 0.4191 | 0.3645 |
| 67 | Latent semantic retrieval | `bm25_lsi_64_rrf_60` | 0.4612 | 0.3914 | — | — |
| 68 | Latent semantic retrieval | `lsi_128` | 0.4095 | 0.3457 | 0.2936 | 0.2289 |
| 69 | Latent semantic retrieval | `bm25_lsi_32_rrf_20` | 0.4028 | 0.3014 | — | — |
| 70 | Latent semantic retrieval | `bm25_lsi_32_rrf_60` | 0.3613 | 0.2814 | — | — |
| 71 | COIL | `coil_cls_only` | 0.3150 | 0.2621 | 0.2234 | 0.1729 |
| 72 | Latent semantic retrieval | `lsi_64` | 0.2742 | 0.2129 | — | — |
| 73 | Latent semantic retrieval | `lsi_32` | 0.1419 | 0.0986 | — | — |

<details>
<summary>Candidate recall, quantity subsets, and run times</summary>

Recall is measured at the depth indicated by each candidate set.

| Project or run | Candidate set | Dev recall |
|---|---|---:|
| E5 neural pipeline | `dense_ft @ 100` | 0.9421 |
| E5 neural pipeline | `hybrid_ft @ 100` | 0.9407 |
| Deep Retrieval small | `rerank_pool` | 0.9400 |
| Deep Retrieval small | `dense_top100` | 0.9321 |
| E5 neural pipeline | `hybrid_zs @ 100` | 0.9214 |
| E5 neural pipeline | `dense_zs @ 100` | 0.9107 |
| SPLADE fusion and fine-tuning | `splade_text_top100` | 0.8986 |
| SPLADE zero-shot | `splade_text_top100` | 0.8986 |
| E5 neural pipeline | `hybrid_ft_rerank @ 30` | 0.8871 |
| SPLADE fusion and fine-tuning | `splade_enriched_top100` | 0.8764 |
| SPLADE zero-shot | `splade_enriched_top100` | 0.8764 |
| COIL | `coil_full_top100` | 0.8714 |
| E5 neural pipeline | `bm25 @ 100` | 0.8686 |
| SPLADE fusion and fine-tuning | `bm25_meta_clean_top100` | 0.8686 |
| SPLADE zero-shot | `bm25_meta_clean_top100` | 0.8686 |
| Supervised pairwise reranking | `bm25_at_100` | 0.8650 |
| Quantity and sentence evidence | `bm25_top30` | 0.8107 |
| Supervised pairwise reranking | `bm25_at_30` | 0.8107 |
| Deep Retrieval small | `bm25_bpe_top30` | 0.8043 |
| SPLADE fusion and fine-tuning | `splade_ft_top100` | 0.7964 |

#### Quantity subsets

Quantity project only: 275 dev tweets have a detected quantity and 1,125 do not.

| Method | With: MRR@1 | With: MRR@5 | Without: MRR@1 | Without: MRR@5 |
|---|---:|---:|---:|---:|
| `bm25` | 0.5891 | 0.6322 | 0.5867 | 0.6357 |
| `sentence` | 0.5636 | 0.6065 | 0.5831 | 0.6283 |
| `sentence_quantity_0.03` | 0.5636 | 0.6065 | 0.5831 | 0.6283 |
| `sentence_quantity_0.06` | 0.5636 | 0.6065 | 0.5831 | 0.6283 |
| `sentence_quantity_0.1` | 0.5636 | 0.6065 | 0.5831 | 0.6283 |
| `sentence_quantity_0.2` | 0.5673 | 0.6084 | 0.5831 | 0.6283 |
| `sentence_quantity_0.35` | 0.5673 | 0.6084 | 0.5831 | 0.6283 |

| Project or run | Dev wall time (seconds) |
|---|---:|
| SPLADE fusion and fine-tuning | 3871.0 |
| Deep Retrieval small | 3783.0 |
| SPLADE zero-shot | 207.9 |
| COIL | 80.0 |
| Supervised pairwise reranking | 63.0 |
| Quantity and sentence evidence | 42.2 |
| Field weighting and feedback | 37.9 |
| Latent semantic retrieval | 17.5 |

</details>

<details>
<summary>Default CPU benchmark export</summary>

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

</details>

## Reproduce or score the results

Start from the repository root with Python 3.10 or newer. The course files can be placed in `data/`. The shared workflow can also download them by stage. [Dataset and scorer](https://gitlab.com/checkthat_lab/clef2025-checkthat-lab/-/tree/main/task4/subtask_4b)

### Score the submitted predictions

```bash
python -m pip install -r requirements.txt
python fetch_data.py score --data-dir data
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --run-dir runs/deep_retrieval_small
```

`runs/test_predictions.tsv` belongs to the four-project CPU run. The submission link above points to the dev-selected system across all archived runs.

### Run the shared workflow

```bash
python -m pip install -r requirements.txt
python -m ir_project smoke
python -m ir_project full --output-dir reproduce
```

Use a fresh output directory for new runs. Add `--skip-download --data-dir data` to `full` when the official files are already present. The workflow also supports separate `dev` and `predict` stages. [Kaggle CPU and neural quantity notebook](run_on_kaggle.ipynb)

### Optional neural experiments

- **Quantity evidence with neural retrieval** uses E5-small for candidate retrieval and MiniLM for reranking. Install `requirements-neural.txt` and run `python -m ir_project full --project quantity-evidence --profile neural --device cuda --output-dir reproduce_quantity_neural`.
- **COIL** uses the authors' model class and an MS MARCO checkpoint. Set up the model with the commands below. [COIL implementation](https://github.com/luyug/COIL) · [Saved COIL report](runs/coil_runs/results.md)
- **Deep Retrieval** needs `requirements-deep.txt`. Run `python -m ir_project full --project deep-retrieval --device cuda --batch-size 8 --output-dir reproduce_deep_small`. The saved `small` run is the lightweight reimplementation. The optional `paper` profile uses a 7B retriever with LoRA and a larger reranker. [Profile differences](external/DeepRetrieval/NOTES.md)
- **SPLADE** needs `requirements-neural.txt` and PyTorch 2.6 or newer. Use the public Hugging Face checkpoint to replay the frozen run. A fresh dev run can train it again with `python -m ir_project dev --project learned-sparse --data-dir data --device cuda --batch-size 16 --output-dir reproduce_splade`. [Checkpoint and replay instructions](models/splade-finetuned/README.md)
- **E5 neural pipeline** runs from `neural-ir/` with its own requirements, model training, and scoring commands. [Neural pipeline instructions](neural-ir/README.md)

```bash
python -m pip install -r requirements-neural.txt
git clone https://github.com/luyug/COIL.git external/COIL/repo
git -C external/COIL/repo checkout 6d15679f9ddb8f29c814d19e674333511c45feb3
python fetch_coil.py
python -m ir_project full --project coil --device cuda --output-dir reproduce_coil
```

## Repository layout

| Path | Contents |
|---|---|
| [ir_project/](ir_project/) | Shared CPU and optional neural workflow |
| [neural-ir/](neural-ir/) | Independent E5 experiments, training scripts, and saved outputs |
| [runs/](runs/) | Frozen configurations, per-variant predictions, and results |
| [models/splade-finetuned/](models/splade-finetuned/) | SPLADE model metadata, checksums, and restore helper |
| [IR pipelines explained](IR_pipelines_explained.pdf) | Background on the four CPU pipelines |

## Team

Nikilesh Thotamsetty (24AI10012)
