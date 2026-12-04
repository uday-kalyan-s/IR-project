Dataset: CheckThat! 2025 Task 4b. Separate E5 workflow in [neural-ir/](../../neural-ir/README.md).

Selected on dev: **E5 neural pipeline** (`hybrid_ft`). [Test predictions](predictions/test_predictions.tsv)

| System | Dev MRR@1 | Dev MRR@5 | Dev Recall@100 | Test MRR@1 | Test MRR@5 |
|---|---:|---:|---:|---:|---:|
| `bm25` | 0.5850 | 0.6353 | 0.8686 | 0.4585 | 0.5136 |
| `dense_zs` | 0.5800 | 0.6375 | 0.9107 | 0.4454 | 0.5186 |
| `hybrid_zs` | 0.6250 | 0.6813 | 0.9214 | 0.4889 | 0.5601 |
| `dense_ft` | 0.6079 | 0.6645 | 0.9421 | 0.5311 | 0.6049 |
| `hybrid_ft` | 0.6229 | 0.6850 | 0.9407 | 0.5242 | 0.5928 |
| `hybrid_ft_rerank` | 0.5586 | 0.6260 | 0.8871 | 0.5007 | 0.5657 |

Per-system dev metrics and configurations are in `results/dev_<system>.json`, test scores in `results/test_<system>.txt`, and top-5 predictions in `predictions/`.
