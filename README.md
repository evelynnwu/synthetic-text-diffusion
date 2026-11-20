# synthetic-text-diffusion

## DFM generator

See [dfm/README.md](dfm/README.md) for the proposal-aligned model, Meta Flow
Matching integration, training/resume commands, and synthetic-pool export.

```sh
python -m dfm.train --device cuda --output-dir dfm/results/seed11
python -m dfm.generate --checkpoint dfm/results/seed11/best.pt --output-dir data/dfm_pool --device cuda
```

Use `data/dfm_pool/dfm_train.npy` with the mixed-data pretraining commands below.
For a CPU check without a corpus download, add `--smoke-test --device cpu` to
the training command and choose a separate output directory.

## Project model pretraining

Install `requirements.txt`, then run from the repository root.

```sh
python -m gpt2LM.train --width 320 --seed 11
python -m gpt2LM.train --width 256 --seed 11 --synthetic data/dfm_train.npy --synthetic-percent 50
```

At each width (256, 320, 384) and seed (11, 22, 33), compare a real-only run
with 30%, 50%, and 70% infilled blocks. This gives 27 mixed runs and 9
real-only runs. Keep the DFM mask rate at 30% and use the same pool of 16-step
infills across doses. The three mixes target roughly 9%, 15%, and 21% of all
token positions. Record the fraction of token IDs that actually changed.

Pass `--synthetic-percent 30`, `50`, or `70` for the sweep. An explicit
percentage appears in the run name, for example `width256_seed11_synth50`.
The synthetic file is an integer NumPy array of shape `(N, 128)` in the
shared tokenizer's IDs. Match
initialization, the maximum training budget, optimizer updates per epoch,
learning rate, and real-dev checkpoint selection within each width and seed.
Fine-tune on the same project QQP splits and report each mix's paired
difference from real-only.

Runs write to `gpt2LM/results/` by default. Each run saves its per-epoch
losses in `metrics.jsonl`, the selected Hugging Face checkpoint and
tokenizer in `best_model/`, and the selected checkpoint's real-text train,
development, and test losses in `summary.json`. Use a fresh `--output-dir`
for reruns. Use development loss for model selection.

The completed width-256 real-only runs are under `gpt2LM/results/` as
`width256_seed11`, `width256_seed22`, and `width256_seed33`. Use the full
`best_model/` directory for fine-tuning. The project loader requests the
pinned BabyLM corpus revision and verifies the ordered text as soon as it
loads, including when running offline. It also checks the bundled tokenizer
when opening it.
Model weights and training checkpoints use Git LFS. Run `git lfs pull` if a
clone contains only pointers.

For project QQP fine-tuning, load the selected checkpoint and its tokenizer,
register `[SEP]` with `tokenizer.add_special_tokens({"sep_token": "[SEP]"})`,
and call `model.resize_token_embeddings(len(tokenizer))` before creating the
optimizer. This preserves existing token IDs. Save the updated tokenizer
with the fine-tuned model.

## Official BabyLM replication

The replication uses the full upstream BabyLM Strict-Small training corpus.
The project holds out its own development and test chunks from that corpus.
For QQP, the replication uses official validation for selection and scoring.
The project plan selects on a grouped split of the official training data
and reserves official validation for final testing.

Use the [BabyLM baselines](https://github.com/babylm-org/babylm-baselines/tree/127d0a55def41e878afcfbd7dd85eb6732c2abdf/strict-gpt2)
and [BabyLM evaluation](https://github.com/babylm-org/babylm-eval/tree/6f825c291e2c4c78ad33b1935fd64d45f52642dc/strict)
checkouts. Use the corresponding upstream Python environment for each
command. Pretraining requires a CUDA GPU with bfloat16 support. Record the
upstream checkout commits. Both commands pin their Hugging Face dataset
revisions by default and accept `--data-revision` for an explicit override.

```sh
python replicate_babylm.py pretrain ../babylm-baselines --output-dir results/replication-pretrain
python replicate_babylm.py qqp ../babylm-eval --model results/replication-pretrain/best_model --output-dir results/replication-qqp
```

The first command trains the official configuration from scratch and
packages its 100M-word checkpoint as `best.pt` and `best_model/`. If training
finishes but packaging is interrupted, run
`python replicate_babylm.py export results/replication-pretrain` against the
original training directory. It reads the existing checkpoint, tokenizer,
logs, and recorded dataset revision. The wrapper
defaults to pretraining seed 42 because the upstream default draws a seed
randomly. The second command uses the official QQP train and validation
files and checkpoint selection by F1. The launcher prints the reproduced
and published F1 scores on the same 0–100 scale.

The saved replication pretraining run is in `replication/pretrain/`. It uses
the same `config.json`, `metrics.jsonl`, `summary.json`, `best.pt`, and
Hugging Face `best_model/` layout as project runs. Load `best.pt` for the
100M-word weights and model config, or use `best_model/` for Hugging Face
loading and QQP. The replication `best.pt` contains weights and metadata.
Resuming upstream training requires the original optimizer checkpoints, which
the upstream trainer saves under `experiments/BabyLM-2026-Strict-Small/checkpoints/`
in a full training run. The saved replication copy has the 100M-word weights.

`config.json` records the resolved replication settings. Warmup and gradient
clipping are under `training`. Upstream naming, paths, logging, and SFT
defaults are under `upstream`. The exporter reads BabyLM's working
`logging/exp_cfg.yaml` to generate this record. Epoch losses are in
`metrics.jsonl`. In both layouts, `best_model/config.json` describes the
model architecture.

The saved QQP run is in `replication/qqp/`, with `config.json`, `summary.json`,
`predictions.json`, `results.txt`, and the upstream classifier state dict
`best.pt` at the run root. Load that checkpoint with the upstream evaluator.
