Dataset: CheckThat! 2025 Task 4b. Quantity profile: `cpu`. Deep Retrieval profile: `small`.

Selected on dev: **Deep Retrieval reimplementation** (`rerank`).

| Project | Method | Dev MRR@1 | Dev MRR@5 |
|---|---|---:|---:|
| Deep Retrieval reimplementation | `bm25` | 0.5871 | 0.6350 |
| Deep Retrieval reimplementation | `bm25_bpe` | 0.5729 | 0.6242 |
| Deep Retrieval reimplementation | `dense` | 0.6100 | 0.6677 |
| Deep Retrieval reimplementation | **`rerank`** | 0.6486 | 0.6981 |

Dev candidate recall: Deep Retrieval reimplementation (`bm25_bpe_top30`) 0.8043, Deep Retrieval reimplementation (`dense_top100`) 0.9321, Deep Retrieval reimplementation (`rerank_pool`) 0.9400.
