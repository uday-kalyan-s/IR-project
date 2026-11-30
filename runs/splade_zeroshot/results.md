Dataset: CheckThat! 2025 Task 4b. Quantity profile: `cpu`.

Selected on dev: **Learned sparse retrieval (SPLADE)** (`bm25_splade_rrf_20`).

| Project | Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---|---:|---:|---:|---:|
| Learned sparse retrieval (SPLADE) | `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| Learned sparse retrieval (SPLADE) | `bm25_meta_clean` | 0.5921 | 0.6371 | 0.4654 | 0.5216 |
| Learned sparse retrieval (SPLADE) | `splade_text` | 0.5957 | 0.6477 | 0.4931 | 0.5537 |
| Learned sparse retrieval (SPLADE) | `splade_enriched` | 0.5779 | 0.6290 | 0.4938 | 0.5534 |
| Learned sparse retrieval (SPLADE) | **`bm25_splade_rrf_20`** | 0.5936 | 0.6500 | 0.5000 | 0.5620 |

Dev candidate recall: Learned sparse retrieval (SPLADE) (`bm25_meta_clean_top100`) 0.8686, Learned sparse retrieval (SPLADE) (`splade_text_top100`) 0.8986, Learned sparse retrieval (SPLADE) (`splade_enriched_top100`) 0.8764.
