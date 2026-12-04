| Method | Dev MRR@1 | Dev MRR@5 |
|---|---:|---:|
| bm25 | 0.5871 | 0.6350 |
| dense_zero_shot | 0.5443 | 0.6029 |
| hybrid_zero_shot | 0.6050 | 0.6639 |
| dense_trained | 0.5907 | 0.6532 |
| hybrid_trained | 0.6350 | 0.6925 |
| hybrid_trained_rerank_d10_w0.5 | 0.6414 | 0.7018 |
| hybrid_trained_rerank_d10_w1 | 0.6414 | 0.6972 |
| hybrid_trained_rerank_d20_w0.5 | 0.6450 | 0.7031 |
| hybrid_trained_rerank_d20_w1 | 0.6371 | 0.6949 |
| hybrid_trained_rerank_d40_w0.5 | 0.6414 | 0.7006 |
| hybrid_trained_rerank_d40_w1 | 0.6350 | 0.6917 |

Selected: hybrid_trained_rerank_d20_w0.5

Final scoring of the frozen selected predictions (1,446 test tweets):

| Selected system | Test MRR@1 | Test MRR@5 |
|---|---:|---:|
| hybrid_trained_rerank_d20_w0.5 | 0.5477 | 0.6120 |

Test gold was used only for this final scoring step. The other variants above
were evaluated on dev only. [Scorer output](test_score.txt) · [Metrics and hashes](test_metrics.json)
