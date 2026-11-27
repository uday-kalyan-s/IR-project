Dataset: CheckThat! 2025 Task 4b. Quantity profile: `cpu`.

Selected on dev: **Contextualized exact match (COIL)** (`bm25_coil_rrf_60`).

| Project | Method | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---|---:|---:|---:|---:|
| Contextualized exact match (COIL) | `bm25` | 0.5871 | 0.6350 | 0.4654 | 0.5191 |
| Contextualized exact match (COIL) | `coil_tok_only` | 0.5714 | 0.6131 | 0.4661 | 0.5147 |
| Contextualized exact match (COIL) | `coil_cls_only` | 0.2621 | 0.3150 | 0.1729 | 0.2234 |
| Contextualized exact match (COIL) | `coil_full` | 0.5950 | 0.6387 | 0.4889 | 0.5408 |
| Contextualized exact match (COIL) | **`bm25_coil_rrf_60`** | 0.6043 | 0.6519 | 0.4834 | 0.5412 |

Dev candidate recall: Contextualized exact match (COIL) (`coil_full_top100`) 0.8714.
