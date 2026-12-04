---
license: cc-by-nc-sa-4.0
base_model: naver/splade-cocondenser-ensembledistil
library_name: transformers
pipeline_tag: feature-extraction
language: en
tags:
- splade
- sparse-retrieval
- information-retrieval
---

# CheckThat! fine-tuned SPLADE

This checkpoint adapts NAVER SPLADE++ to scientific paper retrieval from tweets for CheckThat! 2025 Task 4b. The project fine-tuned the base model for two epochs on the 12,853 labeled training tweets, using hard and in-batch negatives and FLOPS sparsity regularization. [Pinned base model](https://huggingface.co/naver/splade-cocondenser-ensembledistil/tree/49cf4c7b0db5b870a401ddf5e2669993ef3699c7) · [SPLADE++ paper](https://arxiv.org/abs/2205.04733)

## Evaluation

| Variant | Dev MRR@5 | Test MRR@5 |
|---|---:|---:|
| Fine-tuned SPLADE | 0.4645 | 0.4191 |
| Fine-tuned SPLADE blended with BM25 | 0.6633 | 0.5926 |
| Zero-shot SPLADE blend selected on dev | 0.6841 | 0.5829 |

The fine-tuned blend combines per-query normalized scores from fine-tuned SPLADE (weight 0.6) and metadata-aware BM25 (weight 0.4). The checkpoint provides the SPLADE component. The project code provides tweet cleaning, sparse pooling, retrieval, and score fusion. [Project reproduction instructions](https://github.com/uday-kalyan-s/IR-project/tree/coil/models/splade-finetuned) · [Full results](https://github.com/uday-kalyan-s/IR-project/blob/coil/runs/splade_ft/results.md)

The modified weights are provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), the license listed for the NAVER base model.
