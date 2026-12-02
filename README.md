# synthetic-text-diffusion

## Download model weights

The original GPT-2, DFM, and BabyLM replication checkpoints are available in
the [original weights release](https://github.com/evelynnwu/synthetic-text-diffusion/releases/tag/model-weights).
The finalized GPT-2 pretraining and QQP classifier checkpoints are available
in the [v2 weights release](https://github.com/evelynnwu/synthetic-text-diffusion/releases/tag/model-weights-v2).
Install the GitHub CLI and sign in with `gh auth login` using a GitHub account
with access to the repository. Run these commands from the repository root.

```sh
python fetch_weights.py dfm/results/best_model/model.safetensors
python fetch_weights.py --all
```

Pass a checkpoint path for a single download or use `--all` to restore the
88 checkpoints in the original manifest. For v2 downloads, pass
`--manifest gpt2LM/results_v2/weights_manifest.json`.
The script verifies each file against the selected manifest before placing
it beside its tracked model config. [V2 download examples](gpt2LM/results_v2/#download-checkpoints)

## Project model pretraining

Install `requirements.txt`, then run from the repository root. Download or
generate the matching pool described below before starting a mixed run. See the
[AWS EC2 guide](EC2.md) for running over SSH.

```sh
python -m gpt2LM.train --width 256 --seed 11 --random-replacement \
  --output-dir data/gpt2_runs/width256/random15/seed11/pretrain
python -m gpt2LM.train --width 256 --seed 11 --synthetic dfm/data/pool_cosine32_seed11/dfm_train.npy --synthetic-percent 50
```

At each width (256, 320, 384) and seed (11, 22, 33), train five conditions
from the same initialization and with the same maximum token and update
budgets. Omit augmentation flags for real-only. `--random-replacement`
replaces training input tokens at a 15% rate using the non-special vocabulary
while keeping the original next-token targets. The other three conditions
draw 30%, 50%, or 70% of their blocks from the DFM pool generated with the
matching LM training seed. Reuse each seed's pool across widths and mixtures.
All conditions select the checkpoint with the lowest real development loss.

Pass `--synthetic-percent 30`, `50`, or `70` for the sweep. The default is 30%.
The synthetic file is a nonempty integer NumPy array of shape `(N, 128)` in
the shared tokenizer's IDs, with every mask filled and no padding. Keep the
DFM pool metadata beside the array so the launcher can verify the recipe,
checkpoint, and seed.

Runs write to `gpt2LM/results/width<width>/<condition>/seed<seed>/pretrain/`
by default. The conditions are `real`, `random15`, `synth30`, `synth50`, and
`synth70`. Each run saves its per-epoch
losses in `metrics.jsonl`, the selected model's config and weights in
`best_model/`, and the selected checkpoint's real-text train,
development, and test losses in `summary.json`. Use a fresh `--output-dir`
for reruns. Use development loss for model selection.

Use a completed export with model weights for fine-tuning. The project loader requests the
pinned BabyLM corpus revision and verifies the ordered text as soon as it
loads, including when running offline. It also checks the bundled tokenizer
when opening it.
Share each run's `best_model/`, `config.json`, `metrics.jsonl`, and
`summary.json`, plus the shared `tokenizer/` directory once. Runs configured
with a custom tokenizer include its files in `best_model/`.
The runner uses a system temporary directory for the working checkpoint and
removes it after loading the selected model.

The default GPT-2 peaks are `2.8e-3` at width 256, `2.5e-3` at width 320,
and `1.5e-3` at width 384. These recipes use 500 warmup updates, cosine decay
to 10% of the peak, global gradient norm clipping at 1.0, and bfloat16
autocast. Use the same recipe across all conditions and seeds at each width.
The [learning-rate study](gpt2LM/research/learning_rates/) records the
real-only results and links to the seed-11 exports.
The width-384 matrix reused the real-only seed-11 export from that study.
The other 14 runs came from SageMaker job `width384-matrix-20261130-035955`
using [training commit `3b1d649`](https://github.com/evelynnwu/synthetic-text-diffusion/commit/3b1d649e821230f82fecc95ecd4c2571d73cf0e3).

## Standard DFM generation

Pool generation uses the retained seed-42 cosine DFM checkpoint from epoch 19
at peak learning rate `4.5e-4`. It uses a **32% BPE token masking** budget and
infills whole words at **temperature 1.0**. The `pool-memory-fix` sampler
draws each word jointly while preserving the original BPE span and each
piece's leading-space class.

```sh
python fetch_weights.py dfm/results/best_model/model.safetensors
python -m dfm sweep --output-dir dfm/data/cosine32_dev --require-cuda
```

The development sweep compares the changed-token rate and masked perplexity
ratio, using paired 30% probe masks on original and infilled blocks.
Use the [released DFM pools](https://github.com/evelynnwu/synthetic-text-diffusion/releases/tag/pools-width320)
for the retained width-384 mixed runs. Unpack the archives under `dfm/data/`
and verify the arrays against the release's SHA-256 manifests. Reuse each
seed's pool across widths and mixture shares. The loop below regenerates the
train-only pools for seeds 11, 22, and 33.

```sh
for seed in 11 22 33; do
  python -m dfm generate --seed "$seed" --output-dir "dfm/data/pool_cosine32_seed${seed}" --require-cuda
done
```

Each pool contains `dfm_train.npy`, `config.json` with its checkpoint hash,
sampling settings, and seed, and `summary.json` with its training change rate.
Mixed runs validate the pool recipe and their matching seed.

The [DFM guide](dfm/README.md) documents generation, training, and historical
calibration replay. The [learning-rate study](dfm/research/learning_rates/)
records the selection of the cosine checkpoint.

## Project QQP fine-tuning

```sh
python fetch_weights.py gpt2LM/results/width256/real/seed11/pretrain/best_model/model.safetensors
python -m gpt2LM.qqp --model gpt2LM/results/width256/real/seed11/pretrain --seed 11 \
  --output-dir data/gpt2_runs/width256/real/seed11/qqp
```

Retained QQP results sit in `qqp/` alongside `pretrain/` under each seed
directory in [`gpt2LM/results/`](gpt2LM/results/).

Pass the run directory or its `best_model/` export. The launcher uses the
embedded custom tokenizer when present and the pinned shared tokenizer for
standard project exports. It adds `[SEP]`, resizes the embeddings, and
keeps `[SEP]` and final `[EOS]` within the checkpoint's context limit. The
classifier trains all weights and pools at `[EOS]`.

Training batches group examples of similar tokenized lengths to reduce padding,
with a fresh seeded shuffle each epoch. Every pair is used once per epoch,
including the final partial batch. Development and test examples retain their
original order. Run configs record `training.group_by_length` as `true`.
This is automatic. Use the same batching policy across all project conditions.
Use a fresh `--output-dir` when rerunning older or incomplete outputs.
Pretraining already uses full 128-token blocks, and official replication keeps
its upstream fine-tuning recipe.

The launcher splits official QQP training pairs into roughly 90/10 train
and development partitions, keeping linked questions together. It trains for
up to three epochs by default. It selects
by development balanced accuracy with patience two and scores the selected
model on official validation. Outputs include `best_model/` with the
classifier and tokenizer, `config.json`, `metrics.jsonl`, `summary.json`,
and `predictions.json`. The summary reports development and test balanced
accuracy, F1, and class recalls on 0–1 scales, plus confusion matrix counts.

Pass the checkpoint's pretraining seed (`11`, `22`, or `33`) explicitly as
`--seed` for QQP fine-tuning. The launcher uses a fixed seed for the grouped
data split so all runs evaluate the same development and test examples.
The finalized v2 results include 15 matched-seed classifier exports per width
at widths 256, 320, 384, and 512. The v2 results index links the per-run
metrics and documents how to restore the classifiers. [V2 QQP results](gpt2LM/results_v2/#qqp-fine-tuning)

The learning-rate sweep uses two grouped 90/10 splits of the QQP training pairs.
Each fit trains on 9,000 pairs and validates on a different set of 1,000 pairs.
It trains each configuration for three epochs per split and ranks configurations
by mean class-balanced dev loss at their best shared epoch.

```sh
python -m gpt2LM.qqp_cv --model gpt2LM/results/width320/real/seed11/pretrain --seed 11 \
  --output-dir data/qqp-width320-cv/real-seed11
```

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
exports the 100M-word model to `best_model/` with its run config, epoch
losses, and summary. Both launchers keep upstream work files under
`.upstream/<run-name>/` beside the delivery directory. To package a
completed pretraining run after an interruption, use
`python replicate_babylm.py export results/.upstream/replication-pretrain --output-dir results/replication-pretrain`.
The exporter reads the checkpoint, tokenizer, logs, and recorded dataset
revision from the upstream directory. The wrapper
defaults to pretraining seed 42 because the upstream default draws a seed
randomly. The second command uses the official QQP train and validation
files and checkpoint selection by F1. The launcher prints the reproduced
and published F1 scores on the same 0–100 scale.

Restore the retained pretraining weights and QQP classifier from the release.

```sh
python fetch_weights.py replication/pretrain/best_model/model.safetensors replication/qqp/best.pt
```

The saved replication pretraining run is in `replication/pretrain/`, with
`config.json`, `metrics.jsonl`, and `summary.json`. Its `best_model/` export
contains the 100M-word model and the official tokenizer for QQP.
Resuming upstream training requires the original optimizer checkpoints, which
the upstream trainer saves under `experiments/BabyLM-2026-Strict-Small/checkpoints/`
in a full training run.

`config.json` records the resolved replication settings. Warmup and gradient
clipping are under `training`. Upstream naming, paths, logging, and SFT
defaults are under `upstream`. The exporter reads BabyLM's working
`logging/exp_cfg.yaml` to generate this record. Epoch losses are in
`metrics.jsonl`. In both layouts, `best_model/config.json` describes the
model architecture.

The saved QQP run is in `replication/qqp/`, with `config.json`, `summary.json`,
`predictions.json`, `results.txt`, and the upstream classifier state dict
`best.pt` at the run root. Load that checkpoint with the upstream evaluator.

## Code attribution

- The DFM follows the mask-to-data method from Gat et al.
  (2024), implementing masking and infilling locally with PyTorch.
  [Discrete Flow Matching](https://arxiv.org/abs/2407.15595) · [DFM source details](dfm/README.md#code-sources)
- Hugging Face Transformers 4.57.3 supplies the GPT-2 implementation through an
  installed dependency. `gpt2LM/model.py` passes our dimensions and tokenizer
  IDs to `GPT2Config` and initializes `GPT2LMHeadModel` from scratch. The
  library supplies the transformer blocks, language-modeling head, and
  next-token loss. `gpt2LM/qqp.py` imports `GPT2ForSequenceClassification` and
  loads the project's GPT-2 checkpoint into it for fine-tuning. The library
  supplies the classification head, last-non-padding-token pooling, and
  classification loss. [Original GPT-2 architecture](https://github.com/openai/gpt-2) · [Hugging Face config class](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gpt2/configuration_gpt2.py#L31) · [Language model](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gpt2/modeling_gpt2.py#L981) · [Sequence classifier](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gpt2/modeling_gpt2.py#L1315)
- The project code in `gpt2LM/` handles data packing, synthetic mixing, the
  pretraining loop, checkpoint selection, and QQP splitting, formatting,
  fine-tuning, and scoring. The three original width configs were identical
  copies in commit `d12c787`. The commit leaves the source of the original
  template undocumented. [Initial project GPT-2 code and configs](https://github.com/evelynnwu/synthetic-text-diffusion/commit/d12c78716b1f4628c6615530ae18f45b170ee8a4)
- `custom_tokenizer.py` sets the vocabulary size, special tokens, and training
  split. Hugging Face Tokenizers implements the byte-level BPE tokenizer
  and its trainer. [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)
- `replicate_babylm.py` runs the official BabyLM `strict-gpt2` pretraining and
  `strict` QQP evaluation code from separate checkouts. The
  saved reproduction artifacts come from those runs. [Pretraining source at `127d0a5`](https://raw.githubusercontent.com/babylm-org/babylm-baselines/127d0a55def41e878afcfbd7dd85eb6732c2abdf/strict-gpt2/training.py) · [Evaluation source at `6f825c2`](https://github.com/babylm-org/babylm-eval/tree/6f825c291e2c4c78ad33b1935fd64d45f52642dc/strict)
- The original DFM prototype adapted its training loop from CMU 10-623
  Homework 2. Commit `c534171` records the adaptation in the former root
  `trainer.py`. The current DFM trainer replaced that loop, and
  `gpt2LM/data.py` carries forward the BabyLM splitting and packing logic
  added to the prototype. [Course assignment](https://www.mlcourse.org/10423/hw2) · [Prototype commit](https://github.com/evelynnwu/synthetic-text-diffusion/commit/c5341718229ad6e00a27c431f2e643f71470fe80)

## Width-256 synthetic results

The nine synthetic pretraining runs and their QQP exports are stored in
`gpt2LM/results/width256/synth{30,50,70}/seed{11,22,33}/{pretrain,qqp}/`.
The original batch provenance (source commits, environments, training logs,
and pool metadata) remains under
`results/width256_synthetic_20261130_195026_kJdTfT/` and
`results/qqp256_synthetic_20261201_013218_m1moaX/`. Each batch includes
`run_locations.json` mapping its original run paths to the current layout.
Historical paths inside logs and provenance files are retained unchanged.
