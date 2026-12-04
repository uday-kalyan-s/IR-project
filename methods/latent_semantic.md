# Latent Semantic Retrieval

> Scott Deerwester, Susan Dumais, George Furnas, Thomas Landauer, Richard Harshman. *Indexing by Latent Semantic Analysis.* JASIS 41(6), 1990. [Wiley](https://doi.org/10.1002/(SICI)1097-4571(199009)41:6%3C391::AID-ASI1%3E3.0.CO;2-9)

Latent semantic indexing (LSI) maps papers and tweets into a small number of topic dimensions, so texts can match without sharing exact words. Papers are first turned into TF-IDF vectors with log-scaled term counts, smoothed IDF, and unit length. A randomized truncated SVD with one power iteration (seed 2025) finds the leading singular vectors of the paper-term matrix. Papers are projected onto 32, 64, or 128 dimensions. Tweets are folded in by multiplying their TF-IDF vectors with the same term components. Retrieval uses cosine similarity. The implementation in [ir_project/latent_semantic.py](../ir_project/latent_semantic.py) is pure NumPy.

The hybrid variants fuse the BM25 and LSI top 100 lists with RRF, k = 20 or 60. LSI did not work for this task. LSI-128 alone reached only 0.4095 dev MRR@5, and every fusion scored below BM25, because the linked paper usually shares rare exact terms that a low-rank projection blurs. Plain TF-IDF cosine (0.6077) was also below BM25. Dev therefore kept shared BM25: **0.6350 dev MRR@5**, **0.5191 test MRR@5**. The strongest LSI system, `bm25_lsi_128_rrf_20`, scored 0.5443 on dev and 0.4285 on test.

```
                 Papers                                Tweet
                   │                                     │
                   ▼                                     ▼
       TF-IDF (log tf, smooth idf, L2)            TF-IDF (same vocab)
                   │                                     │
                   ▼                                     │
     randomized truncated SVD (k ≤ 128)                  │
          │                    │                         │
   term components ────────────┼──────── fold in ────────┤
          │                    ▼                         ▼
          │          paper vectors (32/64/128)   tweet vector
          │                    └──── cosine ─────┘
          │                            │
          │                         LSI top 100
          │                            │
          └── BM25 top 100 ──► RRF (k = 20 / 60) ──► top 5
