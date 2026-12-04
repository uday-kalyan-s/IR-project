# SPLADE

> Thibault Formal, Carlos Lassance, Benjamin Piwowarski, Stéphane Clinchant. *From Distillation to Hard Negative Sampling: Making Sparse Neural IR Models More Effective.* SIGIR 2022. [arXiv 2205.04733](https://arxiv.org/abs/2205.04733) · [Model](https://huggingface.co/naver/splade-cocondenser-ensembledistil)

SPLADE turns text into a sparse vector over the BERT vocabulary. The masked-language-model head gives a logit for every vocabulary term at every token position. Each term's weight is the maximum over positions of log(1 + ReLU(logit)), so the model can add related terms that never appear in the text and drop unimportant ones. The score is the dot product of the tweet and paper vectors, computed with an inverted index like BM25. [ir_project/learned_sparse.py](../ir_project/learned_sparse.py) uses the `splade-cocondenser-ensembledistil` checkpoint with 128 tweet tokens and 512 paper tokens. Tweets are cleaned first: retweet prefixes, URLs, and mentions are removed, and hashtags keep their word.

The selected variant is zero-shot. SPLADE and a metadata BM25 (title, journal, date, authors, abstract) each return their top 100. On the union, both scores are min-max normalized and blended as 0.6 × SPLADE + 0.4 × BM25: **0.6841 dev MRR@5**, **0.5829 test MRR@5**. A fine-tuned SPLADE was also trained for two epochs with two hard negatives per tweet (RRF of SPLADE and BM25 top 50), in-batch contrastive loss (temperature 0.05), repeated-gold masking, and a FLOPS sparsity penalty. It hurt: dev MRR@5 fell from 0.6477 to 0.4645 alone and recall@100 from 0.90 to 0.80. [Zero-shot run](../runs/splade_zeroshot/results.md) · [Fine-tuned run](../runs/splade_ft/results.md)

```
        Cleaned tweet                       Paper (title + abstract)
              │                                      │
              ▼                                      ▼
     BERT MLM head (SPLADE)               BERT MLM head (offline)
              │                                      │
   max-pool log(1 + ReLU(logit))        max-pool log(1 + ReLU(logit))
              │                                      │
     sparse query vector                 sparse paper vector ─► inverted index
              │                                      │
              └──────────── dot product ─────────────┘
                                │
                         SPLADE top 100
                                │
   Metadata BM25 top 100 ───────┤
   (title + journal + date      ▼
    + authors + abstract)  union of candidates
                                │
                                ▼
           min-max normalize, 0.6 × SPLADE + 0.4 × BM25
                                │
                                ▼
                             top 5
