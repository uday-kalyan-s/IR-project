# Deep Retrieval

> Pascal J. Sager, Ashwini Kamaraj, Benjamin F. Grewe, Thilo Stadelmann. *Deep Retrieval at CheckThat! 2025: Identifying Scientific Papers from Implicit Social Media Mentions via Hybrid Retrieval and Re-Ranking.* CLEF 2025 working notes. [arXiv 2505.23250](https://arxiv.org/abs/2505.23250) · [CEUR](https://ceur-ws.org/Vol-4038/paper_89.pdf)

Deep Retrieval is a retrieve-then-rerank pipeline. Two first-stage retrievers find candidates that each misses on its own. BM25 over lowercased, punctuation-free text split into BPE subwords returns the top 30 papers. The subwords help with rare scientific terms and spelling variants. INF-Retriever, a Qwen2-based decoder LLM used as a bidirectional embedding model, returns the top 100 papers by cosine similarity. The union of both lists goes to a cross-encoder. The cross-encoder reads the tweet and each paper together and scores every pair from scratch. The five best-scored papers are the answer.

The authors did not release code. [ir_project/deep_retrieval.py](../ir_project/deep_retrieval.py) reimplements the paper. The submitted `small` profile uses INF-Retriever-v1-1.5B (Qwen2) without fine-tuning, bge-reranker-v2-m3 (XLM-RoBERTa), and 1,024-token inputs, so it fits on a GPU with about 6 GB. The `paper` profile follows the original with a LoRA fine-tuned 7B retriever (also Qwen2) and bge-reranker-v2-gemma (Gemma). The `paper` profile was not run because of compute constraints. The authors fine-tuned the 7B retriever on two A100 GPUs with 8,192-token inputs, which was beyond the hardware available for this project. On dev, candidate recall was 0.80 for BM25, 0.93 for dense retrieval, and 0.94 for their union. Reranking raised MRR@5 from 0.6677 for dense retrieval alone to 0.6981. [Profile differences](#profile-differences)

```
                          Tweet
                            │
            ┌───────────────┴───────────────┐
            ▼                               ▼
   Lowercase, strip punctuation      INF-Retriever embedding
   BPE subword tokens                (Qwen2 bi-encoder, cosine)
            │                               │
            ▼                               ▼
     BM25 over papers                 Dense search over
            │                         paper embeddings
            ▼                               │
        top 30                              ▼
            │                           top 100
            └───────────────┬───────────────┘
                            ▼
              Union of candidates (≤ 130)
                            │
                            ▼
      Cross-encoder reranker: score([tweet ; paper])
                            │
                            ▼
                    Top 5 paper IDs
```

## Profile differences

Reported MRR@5 for the published system: 0.7646 dev (1st), 0.6643 test (3rd of 31).

| Part | Paper | `paper` profile | `small` profile |
|---|---|---|---|
| Lexical | BM25, lowercased, punctuation and hashtags removed, BPE subwords, top 30 | Same; BPE vocabulary is GPT-2's because the paper does not name one | New runs strip the hashtag symbol and keep the word. The checked-in run used whole-hashtag removal. |
| Dense model | INF-Retriever-v1 (7B), LoRA fine-tuned on train, top 100 | Same, Appendix B hyperparameters, two epochs, single GPU | INF-Retriever-v1-1.5B, no fine-tuning |
| Checkpoint choice | Best dev Precision@100, which was epoch 2 | Fixed at epoch 2, so dev is never used for training choices | — |
| Training hardware | 2 A100s with DDP, batch 4 per device | One GPU, batch 4 | — |
| Max input length | 8,192 tokens | 8,192 | 1,024 |
| Reranker | bge-reranker-v2-gemma on the union of the two candidate sets | Same, model-card prompt, 1,024 tokens | bge-reranker-v2-m3 |
