# Deep Retrieval at CheckThat! 2025

Sager, Kamaraj, Grewe and Stadelmann, CLEF 2025 working notes. [arXiv 2505.23250](https://arxiv.org/abs/2505.23250) · [CEUR](https://ceur-ws.org/Vol-4038/paper_89.pdf)

The authors did not release code; the paper has no repository link. `2505.23250.pdf` is the CEUR version of the paper. The reimplementation used by the pipeline is `ir_project/deep_retrieval.py`.

Reported MRR@5: 0.7646 dev (1st), 0.6643 test (3rd of 31).

Where the reimplementation follows the paper, and where it does not:

| Part | Paper | `paper` profile | `small` profile |
|---|---|---|---|
| Lexical | BM25, lowercased, punctuation and hashtags removed, BPE subwords, top 30 | Same; BPE vocabulary is GPT-2's because the paper does not name one | New runs strip the hashtag symbol and keep the word. The checked-in run used whole-hashtag removal. |
| Dense model | INF-Retriever-v1 (7B), LoRA fine-tuned on train, top 100 | Same, Appendix B hyperparameters, two epochs, single GPU | INF-Retriever-v1-1.5B, no fine-tuning |
| Checkpoint choice | Best dev Precision@100, which was epoch 2 | Fixed at epoch 2, so dev is never used for training choices | — |
| Training hardware | 2 A100s with DDP, batch 4 per device | One GPU, batch 4 | — |
| Max input length | 8,192 tokens | 8,192 | 1,024 |
| Reranker | bge-reranker-v2-gemma on the union of the two candidate sets | Same, model-card prompt, 1,024 tokens | bge-reranker-v2-m3 |
