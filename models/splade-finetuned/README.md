# Fine-tuned SPLADE checkpoint

The checkpoint is public on Hugging Face. [Model page](https://huggingface.co/balasiva2006/checkthat-splade-finetuned) · [Verified revision](https://huggingface.co/balasiva2006/checkthat-splade-finetuned/tree/09e192ff77b989c66a770254a3bbe9ff5bc90a3f)

This is the checkpoint from the [SPLADE fusion and fine-tuning experiment](../../runs/splade_ft/results.md). The project fine-tuned NAVER's SPLADE++ model for two epochs on 12,853 CheckThat! 2025 Task 4b training tweets, using hard negatives and FLOPS regularization. The fine-tuned score-blend variant scored 0.5926 test MRR@5. The zero-shot blend selected on dev scored 0.5829 on test. [Base checkpoint and attribution](https://huggingface.co/naver/splade-cocondenser-ensembledistil/tree/49cf4c7b0db5b870a401ddf5e2669993ef3699c7) · [SPLADE++ paper](https://arxiv.org/abs/2205.04733)

- [checkpoint/](checkpoint/) contains the trained SafeTensors weights, model configuration, tokenizer, and the Hugging Face model card. The existing GitHub copy uses Git LFS.
- [reproduction/](reproduction/) contains the cached hard-negative paper indices used to identify this checkpoint when restoring the frozen run.
- [SHA256SUMS](SHA256SUMS) lists the checksums of the packaged files.

The fine-tuned weights are provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), the license listed for the NAVER base checkpoint. The weights differ from the base checkpoint because of task-specific fine-tuning.

## Publish the checkpoint to Hugging Face

Upload only the contents of `checkpoint/` to the root of a Hugging Face **model** repository. The upload includes `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, and the [model card](checkpoint/README.md). Keep the dataset, predictions, and `reproduction/` files with the project.

From the repository root, make sure `checkpoint/model.safetensors` is the full 438,080,896-byte file. Run `git lfs pull` if your copy is a pointer. Replace `YOUR_HF_USERNAME` with your Hugging Face username.

```bash
python -m pip install -U huggingface_hub
hf auth login
hf repos create YOUR_HF_USERNAME/checkthat-splade-finetuned --repo-type model --private --exist-ok
hf upload YOUR_HF_USERNAME/checkthat-splade-finetuned models/splade-finetuned/checkpoint . --repo-type model
```

The example creates a private model repository. Give your reviewer access or choose public visibility by omitting `--private` when creating it. After the upload, copy the full commit hash from the model repository's commit history to pin the checkpoint for reproduction. [Hugging Face upload instructions](https://huggingface.co/docs/huggingface_hub/guides/upload)

## Reproduce the frozen predictions

Install a CUDA-enabled PyTorch build version 2.6 or newer for the GPU command below. Use the same data files as the original run, or fetch them with the commands shown here.

```bash
python -m pip install -r requirements-neural.txt
python fetch_data.py dev --data-dir data
python fetch_data.py test --data-dir data
```

Restore the public checkpoint at the revision used for verification. Hugging Face sign-in is optional for this model.

```bash
python models/splade-finetuned/restore.py --hf-repo balasiva2006/checkthat-splade-finetuned --hf-revision 09e192ff77b989c66a770254a3bbe9ff5bc90a3f
```

For a fresh GitHub clone where you plan to use Hugging Face, set `GIT_LFS_SKIP_SMUDGE=1` before cloning to skip the GitHub weight download. If you already have the GitHub LFS copy, run `python models/splade-finetuned/restore.py` without the Hugging Face options. Either source is verified against the saved [SHA-256 checksums](SHA256SUMS).

```bash
python -m ir_project predict --data-dir data --device cuda --batch-size 16 --output-dir reproduce_splade_checkpoint
```

This restores the checkpoint and dev configuration to a fresh output directory. Prediction rebuilds document indexes as needed and downloads the base model for the zero-shot variants if it is missing locally. The selected submission is written to `reproduce_splade_checkpoint/test_predictions.tsv` and the fine-tuned blend is written to `reproduce_splade_checkpoint/learned-sparse/test_splade_ft_meta_blend_0p6.tsv`.

To score the predictions against the official gold labels, run the following after prediction finishes.

```bash
python fetch_data.py score --data-dir data
python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --run-dir reproduce_splade_checkpoint
```
