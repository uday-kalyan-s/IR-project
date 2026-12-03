# Fine-tuned SPLADE checkpoint

This is the checkpoint from the [SPLADE fusion and fine-tuning experiment](../../runs/splade_ft/results.md). The project fine-tuned NAVER's SPLADE++ model for two epochs on 12,853 CheckThat! 2025 Task 4b training tweets, using hard negatives and FLOPS regularization. The fine-tuned score-blend variant scored 0.5926 test MRR@5. The zero-shot blend selected on dev scored 0.5829 on test. [Base checkpoint and attribution](https://huggingface.co/naver/splade-cocondenser-ensembledistil/tree/49cf4c7b0db5b870a401ddf5e2669993ef3699c7) · [SPLADE++ paper](https://arxiv.org/abs/2205.04733)

- [checkpoint/](checkpoint/) contains the trained SafeTensors weights, model configuration, and tokenizer. The weights are stored using Git LFS.
- [reproduction/](reproduction/) contains the cached hard-negative paper indices used to identify this checkpoint when restoring the frozen run.
- [SHA256SUMS](SHA256SUMS) lists the checksums of the packaged files.

The fine-tuned weights are provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), the license listed for the NAVER base checkpoint. The weights differ from the base checkpoint because of task-specific fine-tuning.

## Reproduce the frozen predictions

From the repository root, use a Git checkout with Git LFS installed. Install a CUDA-enabled PyTorch build version 2.6 or newer for the GPU command below. Use the same data files as the original run, or fetch them with the commands below.

```bash
git lfs install
git lfs pull
python -m pip install -r requirements-neural.txt
python fetch_data.py dev --data-dir data
python fetch_data.py test --data-dir data
python models/splade-finetuned/restore.py
python -m ir_project predict --data-dir data --device cuda --batch-size 16 --output-dir reproduce_splade_checkpoint
```

This restores the checkpoint and dev configuration to a fresh output directory. Prediction rebuilds document indexes as needed and downloads the base model for the zero-shot variants if it is missing locally. The selected submission is written to `reproduce_splade_checkpoint/test_predictions.tsv` and the fine-tuned blend is written to `reproduce_splade_checkpoint/learned-sparse/test_splade_ft_meta_blend_0p6.tsv`.

To score the predictions against the official gold labels, run the following after prediction finishes.

```bash
python fetch_data.py score --data-dir data
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --run-dir reproduce_splade_checkpoint
```
