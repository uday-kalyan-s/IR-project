Dataset: CheckThat! 2025 Task 4b. Quantity profile: `cpu`.

Selected on dev: **Contextualized exact match (COIL)** (`bm25_coil_rrf_60`).

| Project | Method | Dev MRR@1 | Dev MRR@5 |
|---|---|---:|---:|
| Contextualized exact match (COIL) | `bm25` | 0.5871 | 0.6350 |
| Contextualized exact match (COIL) | `coil_tok_only` | 0.5714 | 0.6131 |
| Contextualized exact match (COIL) | `coil_cls_only` | 0.2621 | 0.3150 |
| Contextualized exact match (COIL) | `coil_full` | 0.5950 | 0.6387 |
| Contextualized exact match (COIL) | **`bm25_coil_rrf_60`** | 0.6043 | 0.6519 |

Dev candidate recall: Contextualized exact match (COIL) (`coil_full_top100`) 0.8714.
