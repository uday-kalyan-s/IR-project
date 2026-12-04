# Combined results

Dataset: CheckThat! 2025 Task 4b, with 7,718 papers, 12,853 training tweets, 1,400 dev tweets and 1,446 test tweets. Quantity profile: `cpu`.

The five shared-workflow runs record matching collection and dev hashes, and their predictions cover the same 1,446 test posts in the same order. The E5 neural pipeline contributes six variants from a separate workflow. [E5 pipeline methods](../neural-ir/README.md) The four default CPU projects come from this folder. The optional reports cover [COIL](coil_runs/results.md), [Deep Retrieval small](deep_retrieval_small/results.md), [SPLADE zero-shot](splade_zeroshot/results.md), and [SPLADE fusion and fine-tuning](splade_ft/results.md).

Deep Retrieval small (`rerank`, marked †) has the highest dev MRR@5 (**0.6981**) and is the submission choice. It scored **0.5988** on test. The E5 pipeline selected `hybrid_ft` (**0.6850** dev, **0.5928** test). Its standalone `dense_ft` ablation had the highest observed test MRR@5 (**0.6049**). [E5 pipeline predictions](../neural-ir/predictions/test_predictions.tsv)

The latest SPLADE run selected `splade_meta_blend_0p6` on dev (**0.6841** dev, **0.5829** test). Its fine-tuned score-blend ablation scored **0.5926** on test. [Deep Retrieval predictions](deep_retrieval_small/test_predictions.tsv) · [Dev-selected SPLADE predictions](splade_ft/test_predictions.tsv) · [Default CPU predictions](test_predictions.tsv)

## Overall ranking

Frozen methods ordered by dev MRR@5, with dev MRR@1 breaking ties. For overlapping SPLADE variants, the overall table uses the latest run. Both runs are listed separately below. The shared BM25 baseline appears once. The E5 pipeline uses a separate BM25 tokenizer and baseline.

| Rank | Method | Project | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---:|---|---|---:|---:|---:|---:|
| 1 | **`rerank`** † | Deep Retrieval reimplementation (`small`) | 0.6486 | 0.6981 | 0.5346 | 0.5988 |
| 2 | `hybrid_ft` | E5 neural pipeline | 0.6229 | 0.6850 | 0.5242 | 0.5928 |
| 3 | `splade_meta_blend_0p6` | Learned sparse retrieval (SPLADE) | 0.6364 | 0.6841 | 0.5249 | 0.5829 |
| 4 | `hybrid_zs` | E5 neural pipeline | 0.6250 | 0.6813 | 0.4889 | 0.5601 |
| 5 | `dense` | Deep Retrieval reimplementation (`small`) | 0.6100 | 0.6677 | 0.4931 | 0.5681 |
| 6 | `splade_meta_rrf_20` | Learned sparse retrieval (SPLADE) | 0.6093 | 0.6648 | 0.4979 | 0.5639 |
| 7 | `dense_ft` | E5 neural pipeline | 0.6079 | 0.6645 | 0.5311 | 0.6049 |
| 8 | `splade_ft_meta_blend_0p6` | Learned sparse retrieval (SPLADE) | 0.6136 | 0.6633 | 0.5346 | 0.5926 |
| 9 | `pairwise_blend_l2_0p1_bm25_0p5` | Supervised pairwise reranking | 0.6136 | 0.6554 | 0.4945 | 0.5438 |
| 10 | `bm25_coil_rrf_60` | Contextualized exact match (COIL) | 0.6043 | 0.6519 | 0.4834 | 0.5412 |
| 11 | `bm25_splade_rrf_20` | Learned sparse retrieval (SPLADE) | 0.5936 | 0.6500 | 0.5007 | 0.5624 |
| 12 | `splade_text` | Learned sparse retrieval (SPLADE) | 0.5957 | 0.6477 | 0.4931 | 0.5537 |
| 13 | `bm25f_title_3` | Field-aware BM25 and feedback | 0.6000 | 0.6430 | 0.4834 | 0.5349 |
| 14 | `bm25f_prf_title_3_alpha_0.15` | Field-aware BM25 and feedback | 0.5971 | 0.6392 | 0.4820 | 0.5360 |
| 15 | `coil_full` | Contextualized exact match (COIL) | 0.5950 | 0.6387 | 0.4889 | 0.5408 |
| 16 | `dense_zs` | E5 neural pipeline | 0.5800 | 0.6375 | 0.4454 | 0.5186 |
| 17 | `bm25_meta_clean` | Learned sparse retrieval (SPLADE) | 0.5921 | 0.6371 | 0.4654 | 0.5216 |
| 18 | `bm25` | E5 neural pipeline | 0.5850 | 0.6353 | 0.4585 | 0.5136 |
| 19 | `bm25` | Shared baseline | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| 20 | `splade_enriched` | Learned sparse retrieval (SPLADE) | 0.5779 | 0.6290 | 0.4938 | 0.5536 |
| 21 | `splade_ft_meta_rrf_20` | Learned sparse retrieval (SPLADE) | 0.5643 | 0.6288 | 0.4896 | 0.5586 |
| 22 | `hybrid_ft_rerank` | E5 neural pipeline | 0.5586 | 0.6260 | 0.5007 | 0.5657 |
| 23 | `sentence_quantity_0.2` | Quantity and sentence evidence | 0.5800 | 0.6244 | 0.4627 | 0.5156 |
| 24 | `bm25_bpe` | Deep Retrieval reimplementation (`small`) | 0.5729 | 0.6242 | 0.4523 | 0.5111 |
| 25 | `sentence` | Quantity and sentence evidence | 0.5793 | 0.6240 | 0.4613 | 0.5145 |
| 26 | `coil_tok_only` | Contextualized exact match (COIL) | 0.5714 | 0.6131 | 0.4661 | 0.5147 |
| 27 | `tfidf` | Latent semantic retrieval | 0.5521 | 0.6077 | 0.4156 | 0.4825 |
| 28 | `pairwise_l2_0p1` | Supervised pairwise reranking | 0.5607 | 0.6043 | 0.4716 | 0.5135 |
| 29 | `pairwise_deep_l2_0p1` | Supervised pairwise reranking | 0.5443 | 0.5852 | 0.4689 | 0.5052 |
| 30 | `bm25_lsi_128_rrf_20` | Latent semantic retrieval | 0.4750 | 0.5443 | 0.3520 | 0.4285 |
| 31 | `splade_ft` | Learned sparse retrieval (SPLADE) | 0.4064 | 0.4645 | 0.3645 | 0.4191 |
| 32 | `lsi_128` | Latent semantic retrieval | 0.3457 | 0.4095 | 0.2289 | 0.2936 |
| 33 | `coil_cls_only` | Contextualized exact match (COIL) | 0.2621 | 0.3150 | 0.1729 | 0.2234 |
## All variants by project

Bold marks the variant selected on dev within each project. A dash means the variant was not run on test.

### Field-aware BM25 and feedback

| Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| `bm25f_title_1` | 0.5879 | 0.6354 | - | - |
| `bm25f_title_2` | 0.5957 | 0.6405 | - | - |
| **`bm25f_title_3`** | 0.6000 | 0.6430 | 0.4834 | 0.5349 |
| `bm25f_prf_title_1_alpha_0.15` | 0.5821 | 0.6299 | - | - |
| `bm25f_prf_title_1_alpha_0.3` | 0.5764 | 0.6228 | - | - |
| `bm25f_prf_title_1_alpha_0.45` | 0.5736 | 0.6171 | - | - |
| `bm25f_prf_title_2_alpha_0.15` | 0.5914 | 0.6356 | - | - |
| `bm25f_prf_title_2_alpha_0.3` | 0.5821 | 0.6266 | - | - |
| `bm25f_prf_title_2_alpha_0.45` | 0.5814 | 0.6219 | - | - |
| `bm25f_prf_title_3_alpha_0.15` | 0.5971 | 0.6392 | 0.4820 | 0.5360 |
| `bm25f_prf_title_3_alpha_0.3` | 0.5893 | 0.6314 | - | - |
| `bm25f_prf_title_3_alpha_0.45` | 0.5879 | 0.6263 | - | - |

### Latent semantic retrieval

| Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| **`bm25`** | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| `tfidf` | 0.5521 | 0.6077 | 0.4156 | 0.4825 |
| `lsi_32` | 0.0986 | 0.1419 | - | - |
| `lsi_64` | 0.2129 | 0.2742 | - | - |
| `lsi_128` | 0.3457 | 0.4095 | 0.2289 | 0.2936 |
| `bm25_lsi_32_rrf_20` | 0.3014 | 0.4028 | - | - |
| `bm25_lsi_32_rrf_60` | 0.2814 | 0.3613 | - | - |
| `bm25_lsi_64_rrf_20` | 0.4000 | 0.4786 | - | - |
| `bm25_lsi_64_rrf_60` | 0.3914 | 0.4612 | - | - |
| `bm25_lsi_128_rrf_20` | 0.4750 | 0.5443 | 0.3520 | 0.4285 |
| `bm25_lsi_128_rrf_60` | 0.4721 | 0.5356 | - | - |

### Supervised pairwise reranking

| Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| `pairwise_l2_0p01` | 0.5164 | 0.5608 | - | - |
| `pairwise_deep_l2_0p01` | 0.4893 | 0.5220 | - | - |
| `pairwise_blend_l2_0p01_bm25_0p25` | 0.5807 | 0.6257 | - | - |
| `pairwise_blend_l2_0p01_bm25_0p5` | 0.6107 | 0.6546 | - | - |
| `pairwise_l2_0p1` | 0.5607 | 0.6043 | 0.4716 | 0.5135 |
| `pairwise_deep_l2_0p1` | 0.5443 | 0.5852 | 0.4689 | 0.5052 |
| `pairwise_blend_l2_0p1_bm25_0p25` | 0.6043 | 0.6451 | - | - |
| **`pairwise_blend_l2_0p1_bm25_0p5`** | 0.6136 | 0.6554 | 0.4945 | 0.5438 |

### Quantity and sentence evidence

| Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| **`bm25`** | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| `sentence` | 0.5793 | 0.6240 | 0.4613 | 0.5145 |
| `sentence_quantity_0.03` | 0.5793 | 0.6240 | - | - |
| `sentence_quantity_0.06` | 0.5793 | 0.6240 | - | - |
| `sentence_quantity_0.1` | 0.5793 | 0.6240 | - | - |
| `sentence_quantity_0.2` | 0.5800 | 0.6244 | 0.4627 | 0.5156 |
| `sentence_quantity_0.35` | 0.5800 | 0.6244 | - | - |

### Contextualized exact match (COIL)

Pretrained MS MARCO `hn` checkpoint, not fine-tuned on tweets.

| Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| `coil_tok_only` | 0.5714 | 0.6131 | 0.4661 | 0.5147 |
| `coil_cls_only` | 0.2621 | 0.3150 | 0.1729 | 0.2234 |
| `coil_full` | 0.5950 | 0.6387 | 0.4889 | 0.5408 |
| **`bm25_coil_rrf_60`** | 0.6043 | 0.6519 | 0.4834 | 0.5412 |

### Deep Retrieval reimplementation (`small`)

Reimplementation of Sager et al. (CheckThat! 2025, 3rd on test) from their paper, as no code was released. The `small` profile uses INF-Retriever-v1-1.5B without fine-tuning and bge-reranker-v2-m3, so it is not the published configuration. The paper reports dev MRR@5 0.7646 and test 0.6643 for its full system.

| Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| `bm25_bpe` | 0.5729 | 0.6242 | 0.4523 | 0.5111 |
| `dense` | 0.6100 | 0.6677 | 0.4931 | 0.5681 |
| **`rerank`** | 0.6486 | 0.6981 | 0.5346 | 0.5988 |

### Learned sparse retrieval (SPLADE zero-shot)

| Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| `bm25_meta_clean` | 0.5921 | 0.6371 | 0.4654 | 0.5216 |
| `splade_text` | 0.5957 | 0.6477 | 0.4931 | 0.5537 |
| `splade_enriched` | 0.5779 | 0.6290 | 0.4938 | 0.5534 |
| `bm25_splade_rrf_60` | 0.5921 | 0.6482 | - | - |
| **`bm25_splade_rrf_20`** | 0.5936 | 0.6500 | 0.5000 | 0.5620 |

### Learned sparse retrieval (SPLADE fusion and fine-tuning)

| Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|
| `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| `bm25_meta_clean` | 0.5921 | 0.6371 | 0.4654 | 0.5216 |
| `splade_text` | 0.5957 | 0.6477 | 0.4931 | 0.5537 |
| `splade_enriched` | 0.5779 | 0.6290 | 0.4938 | 0.5536 |
| `bm25_splade_rrf_60` | 0.5921 | 0.6482 | - | - |
| `bm25_splade_rrf_20` | 0.5936 | 0.6500 | 0.5007 | 0.5624 |
| `splade_meta_rrf_20` | 0.6093 | 0.6648 | 0.4979 | 0.5639 |
| **`splade_meta_blend_0p6`** | 0.6364 | 0.6841 | 0.5249 | 0.5829 |
| `splade_meta_blend_0p5` | 0.6343 | 0.6820 | - | - |
| `splade_ft` | 0.4064 | 0.4645 | 0.3645 | 0.4191 |
| `splade_ft_meta_rrf_20` | 0.5643 | 0.6288 | 0.4896 | 0.5586 |
| `splade_ft_meta_blend_0p6` | 0.6136 | 0.6633 | 0.5346 | 0.5926 |

Training mean loss fell from **4.0214** in epoch 1 to **0.8775** in epoch 2. Standalone fine-tuning reduced dev recall@100 from **0.8986** for title-and-abstract SPLADE to **0.7964**. The fine-tuned blend nevertheless had the highest test MRR@5 in this run.

### E5 neural pipeline

The hybrid variant combines the BM25 and fine-tuned E5 top-100 lists using RRF. Recall is measured at 100 except for the cross-encoder reranker (depth 30).

| System | Dev MRR@1 | Dev MRR@5 | Dev candidate recall | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|---:|
| `bm25` | 0.5850 | 0.6353 | 0.8686 | 0.4585 | 0.5136 |
| `dense_zs` | 0.5800 | 0.6375 | 0.9107 | 0.4454 | 0.5186 |
| `hybrid_zs` | 0.6250 | 0.6813 | 0.9214 | 0.4889 | 0.5601 |
| `dense_ft` | 0.6079 | 0.6645 | 0.9421 | 0.5311 | 0.6049 |
| **`hybrid_ft`** | 0.6229 | 0.6850 | 0.9407 | 0.5242 | 0.5928 |
| `hybrid_ft_rerank` | 0.5586 | 0.6260 | 0.8871 (top 30) | 0.5007 | 0.5657 |

## Dev candidate recall

Share of dev tweets whose correct paper is in the candidate set.

| Project | Candidate set | Recall |
|---|---|---:|
| Supervised pairwise reranking | `bm25_at_30` | 0.8107 |
| Supervised pairwise reranking | `bm25_at_100` | 0.8650 |
| Quantity and sentence evidence | `bm25_top30` | 0.8107 |
| Contextualized exact match (COIL) | `coil_full_top100` | 0.8714 |
| Deep Retrieval reimplementation (`small`) | `bm25_bpe_top30` | 0.8043 |
| Deep Retrieval reimplementation (`small`) | `dense_top100` | 0.9321 |
| Deep Retrieval reimplementation (`small`) | `rerank_pool` | 0.9400 |
| SPLADE zero-shot | `bm25_meta_clean_top100` | 0.8686 |
| SPLADE zero-shot | `splade_text_top100` | 0.8986 |
| SPLADE zero-shot | `splade_enriched_top100` | 0.8764 |
| SPLADE fusion and fine-tuning | `bm25_meta_clean_top100` | 0.8686 |
| SPLADE fusion and fine-tuning | `splade_text_top100` | 0.8986 |
| SPLADE fusion and fine-tuning | `splade_enriched_top100` | 0.8764 |
| SPLADE fusion and fine-tuning | `splade_ft_top100` | 0.7964 |

## Dev tweets with and without quantities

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

## Dev run time

Recorded wall time for each project's dev stage. The metrics files do not record the hardware.

| Project | Seconds |
|---|---:|
| Field-aware BM25 and feedback | 37.9 |
| Latent semantic retrieval | 17.5 |
| Supervised pairwise reranking | 63.0 |
| Quantity and sentence evidence | 42.2 |
| Contextualized exact match (COIL) | 80.0 |
| Deep Retrieval reimplementation (`small`) | 3783.0 |
| SPLADE zero-shot | 207.9 |
| SPLADE fusion and fine-tuning | 3871.0 |
