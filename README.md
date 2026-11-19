# synthetic-text-diffusion

## Project model pretraining

Install `requirements.txt`, then run from the repository root.

```sh
python -m gpt2LM.train --width 256 --seed 11 --output-dir gpt2LM/results/width256_seed11_rerun
python -m gpt2LM.train --width 256 --seed 11 --synthetic data/dfm_train.npy
```

The proposed widths are 256, 320, and 384, with seeds 11, 22, and 33. For each
pair, use the same width and seed in both commands. The optional synthetic
file is an integer NumPy array of shape `(N, 128)` containing completed
DFM infills of training data in the shared tokenizer's IDs. The mixed run
uses 30% synthetic blocks per epoch, rounded to a whole block, and the
same number of blocks and optimizer updates per epoch as the real-only run.
Both select checkpoints by real development loss with a patience of three
epochs and use the same constant learning rate.

Runs write to `gpt2LM/results/` by default. Each run saves its per-epoch
losses in `metrics.jsonl`, the selected Hugging Face checkpoint and
tokenizer in `best_model/`, and the selected checkpoint's real-text train,
development, and test losses in `summary.json`. Use a fresh `--output-dir`
for reruns. Use development loss for model selection.

The completed real-only baseline is in `gpt2LM/results/width256_seed11/`.
Use the full `best_model/` directory for fine-tuning. The run directory also
contains the metrics, final summary, and shared split verification. Its `.pt`
training checkpoints use Git LFS. Run `git lfs pull` to fetch those checkpoints
if your clone contains only LFS pointers.

For project QQP fine-tuning, load the selected checkpoint and its tokenizer,
register `[SEP]` with `tokenizer.add_special_tokens({"sep_token": "[SEP]"})`,
and call `model.resize_token_embeddings(len(tokenizer))` before creating the
optimizer. This preserves existing token IDs. Save the updated tokenizer
with the fine-tuned model.

## Official BabyLM replication

Use the [BabyLM baselines](https://github.com/babylm-org/babylm-baselines/tree/127d0a55def41e878afcfbd7dd85eb6732c2abdf/strict-gpt2)
and [BabyLM evaluation](https://github.com/babylm-org/babylm-eval/tree/6f825c291e2c4c78ad33b1935fd64d45f52642dc/strict)
checkouts. Use the corresponding upstream Python environment for each
command. Pretraining requires a CUDA GPU with bfloat16 support. Record the
upstream checkout commits. Both commands pin their Hugging Face dataset
revisions by default and accept `--data-revision` for an explicit override.

```sh
python replicate_babylm.py pretrain ../babylm-baselines --output-dir results/replication-pretrain
python replicate_babylm.py qqp ../babylm-eval --model results/replication-pretrain/model --output-dir results/replication-qqp
```

The first command trains the official configuration from scratch and
exports its 100M-word checkpoint with the upstream tokenizer. If training
finishes and export is interrupted, rerun only the export with
`python replicate_babylm.py export results/replication-pretrain`. The wrapper
defaults to pretraining seed 42 because the upstream default draws a seed
randomly. The second command uses the official QQP train and validation
files and checkpoint selection by F1. The upstream scorer writes
`results.txt` under the QQP run directory. The launcher prints the reproduced
and published F1 scores on the same 0–100 scale.
