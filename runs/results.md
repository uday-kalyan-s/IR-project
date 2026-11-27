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
