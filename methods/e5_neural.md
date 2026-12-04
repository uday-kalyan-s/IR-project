# E5 Neural Pipeline

> Liang Wang, Nan Yang, Xiaolong Huang, Binxing Jiao, Linjun Yang, Daxin Jiang, Rangan Majumder, Furu Wei. *Text Embeddings by Weakly-Supervised Contrastive Pre-training.* 2022. [arXiv 2212.03533](https://arxiv.org/abs/2212.03533) · [Model](https://huggingface.co/intfloat/e5-base-v2)

This is a standalone pipeline in [neural-ir/](../neural-ir/README.md) that pairs BM25 with an E5 bi-encoder. A paper is its title and abstract. Tweets get the `query: ` prefix and papers the `passage: ` prefix. Normalized embeddings are compared by cosine similarity. BM25 (`rank_bm25`, k1 = 1.2, b = 0.75, small stopword list) and E5 each return their top 100 papers, and RRF (k = 60) merges the two lists.

E5-base-v2 is fine-tuned for one epoch on the 12,853 training tweets. For each tweet, one hard negative is sampled from BM25 ranks 1 to 30 with the gold paper removed. MultipleNegativesRankingLoss trains on (tweet, gold, negative) triples plus in-batch negatives, with batch 32, learning rate 2e-5, 10% warmup, and 256-token inputs. A MiniLM cross-encoder (`ms-marco-MiniLM-L-6-v2`) was also fine-tuned on the same triples to rerank the top 30, but it lowered dev MRR@5 to 0.6260. Dev selected `hybrid_ft`: **0.6850 dev MRR@5**, **0.5928 test MRR@5**. The `dense_ft` ablation scored higher on test (0.6049) but lower on dev (0.6645), so it was not chosen. [Frozen run](../runs/e5_neural/results.md)

```
                          Tweet
                            │
            ┌───────────────┴───────────────┐
            ▼                               ▼
     BM25 (rank_bm25,              Fine-tuned E5-base-v2
     stopwords removed)            "query: " + tweet, cosine
            │                               │
            ▼                               ▼
         top 100                         top 100
            └───────────────┬───────────────┘
                            ▼
                  RRF (k = 60) ──► top 5        ◄── hybrid_ft (selected)
                            │
                            ▼ (ablation)
          top 30 ──► fine-tuned MiniLM cross-encoder ──► top 5

   Training (train split only):
   tweet ─► BM25 top 30 ─► sample 1 negative ─► (tweet, gold, neg)
         ─► MultipleNegativesRankingLoss + in-batch negatives ─► E5
