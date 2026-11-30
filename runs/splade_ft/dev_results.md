Dataset: CheckThat! 2025 Task 4b. Quantity profile: `cpu`.

Selected on dev: **Learned sparse retrieval (SPLADE)** (`splade_meta_blend_0p6`).

| Project | Method | Dev MRR@1 | Dev MRR@5 |
|---|---|---:|---:|
| Learned sparse retrieval (SPLADE) | `bm25` | 0.5871 | 0.6350 |
| Learned sparse retrieval (SPLADE) | `bm25_meta_clean` | 0.5921 | 0.6371 |
| Learned sparse retrieval (SPLADE) | `splade_text` | 0.5957 | 0.6477 |
| Learned sparse retrieval (SPLADE) | `splade_enriched` | 0.5779 | 0.6290 |
| Learned sparse retrieval (SPLADE) | `bm25_splade_rrf_20` | 0.5936 | 0.6500 |
| Learned sparse retrieval (SPLADE) | `splade_meta_rrf_20` | 0.6093 | 0.6648 |
| Learned sparse retrieval (SPLADE) | **`splade_meta_blend_0p6`** | 0.6364 | 0.6841 |
| Learned sparse retrieval (SPLADE) | `splade_ft` | 0.4064 | 0.4645 |
| Learned sparse retrieval (SPLADE) | `splade_ft_meta_rrf_20` | 0.5643 | 0.6288 |
| Learned sparse retrieval (SPLADE) | `splade_ft_meta_blend_0p6` | 0.6136 | 0.6633 |

Dev candidate recall: Learned sparse retrieval (SPLADE) (`bm25_meta_clean_top100`) 0.8686, Learned sparse retrieval (SPLADE) (`splade_text_top100`) 0.8986, Learned sparse retrieval (SPLADE) (`splade_enriched_top100`) 0.8764, Learned sparse retrieval (SPLADE) (`splade_ft_top100`) 0.7964.
