# synthetic-text-diffusion

## Project model pretraining

Install `requirements.txt`, then run from the repository root. Generate the
matching pool described below before starting a mixed run.

```sh
python -m gpt2LM.train --width 256 --seed 11 --random-replacement
python -m gpt2LM.train --width 256 --seed 11 --synthetic data/dfm/pool_seed11/dfm_train.npy --synthetic-percent 50
```

At each width (256, 320, 384) and seed (11, 22, 33), train five conditions
from the same initialization and with the same maximum token and update
budgets. Omit augmentation flags for real-only. `--random-replacement`
replaces training input tokens at a 15% rate using the non-special vocabulary
while keeping the original next-token targets. The other three conditions
draw 30%, 50%, or 70% of their blocks from the DFM pool generated with the
matching LM training seed. Reuse each seed's pool across widths and mixtures.
All conditions select the checkpoint with the lowest real development loss.

Pass `--synthetic-percent 30`, `50`, or `70` for the sweep. An explicit
percentage appears in the run name, for example `width256_seed11_synth50`.
The synthetic file is a nonempty integer NumPy array of shape `(N, 128)` in
the shared tokenizer's IDs, with every mask filled and no padding. Keep the
pool metadata beside the array so the launcher can verify its seed.

Runs write to `gpt2LM/results/` by default. Each run saves its per-epoch
losses in `metrics.jsonl`, the selected model's config and weights in
`best_model/`, and the selected checkpoint's real-text train,
development, and test losses in `summary.json`. Use a fresh `--output-dir`
for reruns. Use development loss for model selection.

Use completed exports from `gpt2LM/results/` for fine-tuning. The project loader requests the
pinned BabyLM corpus revision and verifies the ordered text as soon as it
loads, including when running offline. It also checks the bundled tokenizer
when opening it.
Share each run's `best_model/`, `config.json`, `metrics.jsonl`, and
`summary.json`, plus the shared `tokenizer/` directory once. Runs configured
with a custom tokenizer include its files in `best_model/`.
The exported weights use Git LFS. Run `git lfs pull` if a
clone contains only pointers. The runner uses a system temporary directory
for the working checkpoint and removes it after loading the selected model.

## Calibrated DFM baseline

The `python dfm.py` launcher and Colab notebook use `dfm/baseline.py` for the
shared DFM workflow, including the development-set sweep and pool generation.

The completed seed-42 DFM run is in `results/dfm/`. SageMaker job
`dfm-babylm-20261125-l4` selected epoch 20 with a masked development loss
of 2.6477 and a masked test loss of 2.7911.

```sh
git lfs pull --include="results/dfm/best_model/model.safetensors"
python dfm.py sweep --model results/dfm --output-dir data/dfm/sweep_fixed30
```

To train a new DFM, run `python dfm.py train --output-dir data/dfm/model`.
Training uses the pinned BabyLM split and tokenizer. It selects on
30%-masked development reconstruction loss with patience three and exports
`best_model/`, `config.json`, `metrics.jsonl`, and `summary.json`.
During training, the run directory keeps the last completed epoch in
`checkpoint.pt`. To continue an interrupted run, repeat the training command
with `--resume`, the original training settings, and the same device type.
On a GPU host, add `--require-cuda` so the launcher exits if CUDA is unavailable.

The selected recipe is **30% masking, temperature 1.0, and 16 steps**. In the
nine-setting development sweep at fixed 30% masking, it changed 17.81% of
tokens and had a pooled DFM perplexity ratio of 1.135. Those scores meet the
proposal targets of 12–25% changed tokens and a ratio of 0.90–1.15. [Sweep data](dfm/research/sweep.csv) · [Selection plot](dfm/research/selection.png)

The optional sweep command writes temperature and step measurements to
`metrics.jsonl` and the original-text reconstruction loss to `summary.json`.
Generate the three training pools from the shared checkpoint using the same
seed supplied to `gpt2LM.train --seed`.

```sh
for seed in 11 22 33; do
  python dfm.py generate --model results/dfm --seed "$seed" --output-dir "data/dfm/pool_seed${seed}"
done
```

Each pool contains `dfm_train.npy`, `config.json` with its seed and sampling
settings, and `summary.json` with its training change rate. Share the complete
seed-specific directories with the team.

## Meta Flow Matching generator

See [dfm/README.md](dfm/README.md) for the Meta Flow Matching implementation,
including its training, resume, smoke-test, and pool export commands.

```sh
python -m dfm.train --device cuda --output-dir dfm/results/seed11
python -m dfm.generate --checkpoint dfm/results/seed11/best.pt --seed 11 --output-dir data/dfm/meta_pool_seed11 --device cuda
```

When evaluating the Meta generator, pass `data/dfm/meta_pool_seed11/dfm_train.npy`
as the `--synthetic` input to mixed-data pretraining with `--seed 11`.

## Project QQP fine-tuning

```sh
python -m gpt2LM.qqp --model gpt2LM/results/width256_seed11 --output-dir results/qqp/width256_seed11
```

Pass the run directory or its `best_model/` export. The launcher uses the
embedded custom tokenizer when present and the pinned shared tokenizer for
standard project exports. It adds `[SEP]`, resizes the embeddings, and
keeps `[SEP]` and final `[EOS]` within the checkpoint's context limit. The
classifier trains all weights and pools at `[EOS]`.

The launcher splits official QQP training pairs into roughly 90/10 train
and development partitions, keeping linked questions together. It selects
by development balanced accuracy with patience two and scores the selected
model on official validation. Outputs include `best_model/` with the
classifier and tokenizer, `config.json`, `metrics.jsonl`, `summary.json`,
and `predictions.json`. The summary reports development and test balanced
accuracy, F1, and class recalls on 0–1 scales, plus confusion matrix counts.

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
