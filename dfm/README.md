# Calibrated BabyLM DFM

`baseline.py` trains the project's bidirectional text generator and exports
context-conditioned infills for GPT-2 mixed-data pretraining. The package
`python -m dfm` launcher provides `train`, `sweep`, and `generate` commands.
See the [shared workflow](../README.md#calibrated-dfm-baseline) for the
completed run and calibration results.

## Layout

- `__main__.py`: entry point for `python -m dfm` from the repository root.
- `baseline.py`: model, training, sampling, and pool export.
- `results/`: completed shared DFM checkpoint and run records.
- `research/`: saved calibration inputs, measurements, plots, and replay.
- `data/`: local generated pools, sweeps, and new training runs (Git-ignored).

## Quick start

Run from the repository root after installing `requirements.txt`:

```sh
# Train a new model; use a fresh output directory.
python -m dfm train --output-dir dfm/data/model --require-cuda

# Resume an interrupted run with its original settings and device type.
python -m dfm train --output-dir dfm/data/model --resume --require-cuda

# Calibrate or generate from the completed shared checkpoint.
git lfs pull --include="dfm/results/best_model/model.safetensors"
python -m dfm sweep --model dfm/results --output-dir dfm/data/sweep_fixed30
python -m dfm generate --model dfm/results --seed 11 --output-dir dfm/data/pool_seed11

python -m gpt2LM.train --width 256 --seed 11 \
  --synthetic dfm/data/pool_seed11/dfm_train.npy --synthetic-percent 30
```

CPU and CUDA are supported; `--require-cuda` fails early if CUDA is unavailable.
Use `--help` on each subcommand for its settings.

## Model and outputs

The model uses six bidirectional PyTorch transformer layers, width 384,
eight heads, learned token/position embeddings, a linear time embedding,
and tied output weights. It shares the pinned 8,192-entry tokenizer and
128-token BabyLM blocks with the autoregressive models through `gpt2LM.data`.
The loader splits contiguous 1,000-line chunks into train/dev/test partitions.

Training samples a time per sequence, masks tokens with probability `1-t`,
and minimizes cross-entropy on masked tokens. Checkpoint selection uses
30%-masked development reconstruction loss with patience three. A completed
run exports `best_model/`, `config.json`, `metrics.jsonl`, and `summary.json`.
An in-progress run keeps resume state in `checkpoint.pt`.

The selected infill recipe is **30% masking, temperature 1.0, and 16 steps**.
Sampling preserves unmasked context and reveals masked positions in a random
order on a fixed schedule. Generate one train-only pool per LM seed (11, 22,
33), then reuse it across widths and synthetic block shares (30%, 50%, 70%).
Each pool contains `dfm_train.npy`, `config.json` recording its seed and
sampling settings, and `summary.json` recording its change rate. Keep these
files together so mixed training can check the pool seed.

## Calibration replay

`research/` preserves the development sweep inputs, measurements, manifest,
and plot. `sources.jsonl` and `samples.jsonl.gz` retain decoded source text
and generated examples for qualitative review. Rebuild the CSV and plot in
a separate directory with:

```sh
python -m dfm.research.sweep --output-dir dfm/data/calibration
```

Add `--replay` to regenerate and verify measurements from the saved checkpoint,
source blocks, and masks using the environment recorded in the manifest.

## Code sources

The mask-to-data method follows [Gat et al. (2024), Discrete Flow Matching](https://arxiv.org/abs/2407.15595).
`baseline.py` implements masking, training, and infilling locally using PyTorch.
`__init__.py` holds the shared sampling settings; `research/sweep.py` implements
the saved calibration analysis and replay.

## Tests

```sh
python -m unittest discover -s tests -v
```

`tests/test_training_pipelines.py` covers DFM context preservation, training,
sweeping, pool export and seed checks, reproducible resume after an interrupted
checkpoint write, and the CUDA requirement. Fixtures do not download BabyLM.
