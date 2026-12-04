# Reproduce the fine-tuned SPLADE run

The restore script downloads the trained model and tokenizer from the pinned public Hugging Face revision and checks their SHA-256 hashes. This directory stores the original hard-negative indices and checksum manifest. [Public checkpoint](https://huggingface.co/balasiva2006/checkthat-splade-finetuned/tree/09e192ff77b989c66a770254a3bbe9ff5bc90a3f) ? [Submission results](../../../README.md#results)

From the repository root, install a CUDA-enabled PyTorch build version 2.6 or newer for the GPU command below. Use the original course files in `data/` or fetch them with the following commands.

```bash
python -m pip install -r requirements-neural.txt
python fetch_data.py dev --data-dir data
python fetch_data.py test --data-dir data
python runs/splade_ft/reproduction/restore.py
python -m ir_project predict --data-dir data --device cuda --batch-size 16 --output-dir reproduce_splade_checkpoint
```

Restoration creates a fresh output directory with the saved checkpoint and dev configuration. Prediction rebuilds document indexes and fetches the base model for the zero-shot variants if needed. The dev-selected output is `reproduce_splade_checkpoint/test_predictions.tsv`. The fine-tuned blend is written to `reproduce_splade_checkpoint/learned-sparse/test_splade_ft_meta_blend_0p6.tsv`.

```bash
python fetch_data.py score --data-dir data
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --run-dir reproduce_splade_checkpoint
```
