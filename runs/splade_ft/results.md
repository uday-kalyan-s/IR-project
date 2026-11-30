Dataset: CheckThat! 2025 Task 4b. Quantity profile: `cpu`.

Selected on dev: **Learned sparse retrieval (SPLADE)** (`splade_meta_blend_0p6`).

| Project | Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---|---:|---:|---:|---:|
| Learned sparse retrieval (SPLADE) | `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| Learned sparse retrieval (SPLADE) | `bm25_meta_clean` | 0.5921 | 0.6371 | 0.4654 | 0.5216 |
| Learned sparse retrieval (SPLADE) | `splade_text` | 0.5957 | 0.6477 | 0.4931 | 0.5537 |
| Learned sparse retrieval (SPLADE) | `splade_enriched` | 0.5779 | 0.6290 | 0.4938 | 0.5536 |
| Learned sparse retrieval (SPLADE) | `bm25_splade_rrf_20` | 0.5936 | 0.6500 | 0.5007 | 0.5624 |
| Learned sparse retrieval (SPLADE) | `splade_meta_rrf_20` | 0.6093 | 0.6648 | 0.4979 | 0.5639 |
| Learned sparse retrieval (SPLADE) | **`splade_meta_blend_0p6`** | 0.6364 | 0.6841 | 0.5249 | 0.5829 |
| Learned sparse retrieval (SPLADE) | `splade_ft` | 0.4064 | 0.4645 | 0.3645 | 0.4191 |
| Learned sparse retrieval (SPLADE) | `splade_ft_meta_rrf_20` | 0.5643 | 0.6288 | 0.4896 | 0.5586 |
| Learned sparse retrieval (SPLADE) | `splade_ft_meta_blend_0p6` | 0.6136 | 0.6633 | 0.5346 | 0.5926 |

Dev candidate recall: Learned sparse retrieval (SPLADE) (`bm25_meta_clean_top100`) 0.8686, Learned sparse retrieval (SPLADE) (`splade_text_top100`) 0.8986, Learned sparse retrieval (SPLADE) (`splade_enriched_top100`) 0.8764, Learned sparse retrieval (SPLADE) (`splade_ft_top100`) 0.7964.
