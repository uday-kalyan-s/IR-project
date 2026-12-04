# COIL

> Luyu Gao, Zhuyun Dai, Jamie Callan. *COIL: Revisit Exact Lexical Match in Information Retrieval with Contextualized Inverted List.* NAACL 2021. [arXiv 2104.07186](https://arxiv.org/abs/2104.07186) · [Code](https://github.com/luyug/COIL)

COIL keeps the exact-match idea of BM25 but replaces term counts with contextual vectors. A BERT encoder produces one small vector per token and one vector for the CLS token. A query token can only match the same vocabulary token in a paper. Their score is the dot product of the two contextual vectors, so "cell" in "cell phone" and "cell" in "T cell" score differently. For each query token, the best match in the paper counts. The paper score sums these token scores and adds the CLS dot product, which captures overall meaning.

Paper token vectors are stored in an inverted list keyed by vocabulary ID, so each query token only touches papers that contain it. The implementation in [ir_project/coil.py](../ir_project/coil.py) uses the authors' model class and their MS MARCO passage checkpoint trained with hard negatives. It is not fine-tuned on tweets. Inputs are capped at 128 query tokens and 512 paper tokens. The selected variant fuses the full COIL ranking with BM25 using RRF (k = 60).

```
        Tweet                                Paper (title + abstract)
          │                                          │
          ▼                                          ▼
     BERT encoder                          BERT encoder (offline)
      │        │                            │                │
  CLS vector  token vectors           token vectors       CLS vector
      │        │                            │                │
      │        │                            ▼                │
      │        │               Inverted list: token ID ->    │
      │        │               [(paper, vector), ...]        │
      │        │                            │                │
      │        └──── same token ID only ────┘                │
      │                       │                              │
      │                       ▼                              │
      │       per query token: max dot product per paper     │
      │                       │                              │
      └───────────── CLS · CLS ──────────────────────────────┘
                              │
                              ▼
          COIL score = Σ token matches + CLS score
                              │
                              ▼
                         COIL top 100
                              │
         BM25 top 100 ──► RRF (k = 60) ──► top 5
```
