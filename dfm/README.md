# BabyLM discrete flow matching

`baseline.py` trains the project's bidirectional text generator and exports
context-conditioned infills for GPT-2 mixed-data pretraining. The package
`python -m dfm` launcher provides `train`, `sweep`, and `generate` commands.
See the [shared workflow](../README.md#calibrated-dfm-baseline) for the
completed run and calibration results.

| Path | Contents |
| --- | --- |
| `baseline.py`, `sampling.py` | Model, training, calibrated token sampler, and baseline CLI |
| `results/` | Completed seed-42 DFM checkpoint and run records |
| `research/` | Archived development calibration, replay, and word infill comparison |
| `data/` | Local pools, new runs, and research outputs (Git-ignored) |

## Quick start

Run from the repository root after installing `requirements.txt`:

```sh
# Train a new model; use a fresh output directory.
python -m dfm train --output-dir dfm/data/model --require-cuda

# Resume an interrupted run with its original settings and device type.
python -m dfm train --output-dir dfm/data/model --resume --require-cuda

# Sweep the development split or generate a training pool from the shared checkpoint.
git lfs pull --include="dfm/results/best_model/model.safetensors"
python -m dfm sweep --model dfm/results --output-dir dfm/data/sweep_fixed30
python -m dfm generate --model dfm/results --seed 11 --output-dir dfm/data/pool_seed11

python -m gpt2LM.train --width 256 --seed 11 \
  --synthetic dfm/data/pool_seed11/dfm_train.npy --synthetic-percent 30
```

CPU and CUDA are supported; `--require-cuda` fails early if CUDA is unavailable.
Use `--help` on each subcommand for its settings.

## Trained checkpoint and pool generation

The model uses six bidirectional PyTorch transformer layers, width 384,
eight heads, learned token/position embeddings, a linear time embedding,
and tied output weights. It shares the pinned 8,192-entry tokenizer and
128-token BabyLM blocks with the autoregressive models through `gpt2LM.data`.
The loader splits contiguous 1,000-line chunks into train/dev/test partitions.

Training draws one uniform time `t` per block, masks each token independently
with probability `1-t` conditional on that time, and minimizes cross-entropy on
masked positions. The completed run selected epoch 20 by fixed 30%-masked
development loss. Its development and test losses were 2.6477 and 2.7911,
respectively. A completed run exports `best_model/`, `config.json`,
`metrics.jsonl`, and `summary.json`. An in-progress run keeps resume state in
`checkpoint.pt`.

The selected infill recipe is **30% masking, temperature 1.0, and 16 steps**.
Generation starts with a real training block, masks 38 of its 128 token
positions uniformly without replacement, then fills them in random order on a
linear schedule. At each step the DFM scores the positions being revealed
using the current partially filled block. It samples from the vocabulary
excluding `[MASK]` and `[PAD]`. `[EOS]` remains eligible in this recipe.
An infill can draw the original token, so the change rate can be lower than
the mask rate. Unmasked positions stay fixed.

Generate one train-only pool per LM seed (11, 22, 33), then reuse it across
widths and synthetic block shares (30%, 50%, 70%).
Each pool contains `dfm_train.npy`, `config.json` recording its seed and
sampling settings, and `summary.json` recording its change rate. Keep these
files together so mixed training can check the pool seed. The nine saved
width-320 mixed LM configs record this token-level recipe and their matching
pool seeds. Their run records and the three width-320 random-replacement
controls are in [GPT-2 results](../gpt2LM/results/).

## Calibration replay

`research/` preserves the development sweep inputs, measurements, manifest,
and plot. `sources.jsonl` and `samples.jsonl.gz` retain decoded source text
and generated examples for qualitative review. The archived sweep uses 256
development blocks and three infill seeds per setting. The selected setting's
pooled estimates were 17.81% changed tokens and a DFM perplexity ratio of
1.135. The ratio compares masked reconstruction perplexity on generated
blocks with their original counterparts. The workflow's `python -m dfm sweep`
command runs a fresh sweep on the development split. To rebuild the archived
CSV and plot from saved measurements, run:

```sh
python -m dfm.research.sweep --output-dir dfm/data/calibration
```

Add `--replay` to regenerate and verify measurements from the saved checkpoint,
source blocks, and masks using the environment recorded in the manifest.

## Word infill comparison

Run the comparison on the archived development blocks with the frozen shared
checkpoint.

```sh
python -m dfm.research.word_infill --output-dir dfm/data/word_infill
```

Each condition supplies a masking function and a sampling function.

| Condition | Masks | Replacement candidates |
| --- | --- | --- |
| `baseline` | Uniform tokens | Calibrated vocabulary |
| `eligible_tokens` | Uniform eligible tokens | Eligible tokens |
| `whole_word_mask` | Whole eligible word groups | Eligible tokens |
| `boundary_sampling` | Uniform eligible tokens | Eligible tokens in the original leading-space class |
| `word_infill` | Whole eligible word groups | Eligible tokens in the original leading-space class |

Eligible tokens are complete UTF-8 alphanumeric pieces with or without an
attached leading space. Standalone whitespace, punctuation, partial UTF-8
pieces, and special tokens such as `[EOS]` stay fixed in the word infill
conditions. Whole-word masks group tokens by decoded alphanumeric spans
with internal apostrophes and skip any group containing a protected piece.
The realized mask can exceed the target by part of a group or fall short
when too few tokens are eligible. All conditions reveal masked positions on
a token schedule.

The command writes realized mask and change rates and the DFM perplexity
ratio for every condition using the same development blocks, sampling seed,
and first saved set of probe masks. Its outputs are local development
measurements. The baseline training and pool generation commands continue to
use token masking, and the saved width-320 runs used the calibrated token sampler.

## Code sources

The mask-to-data method follows [Gat et al. (2024), Discrete Flow Matching](https://arxiv.org/abs/2407.15595).
`baseline.py` and `sampling.py` implement training and infilling locally using PyTorch.
`__init__.py` holds the shared sampling settings; `research/sweep.py` implements
the saved calibration analysis and replay.

## Tests

```sh
python -m unittest discover -s tests -v
```

`tests/test_training_pipelines.py` covers DFM context preservation, training,
sweeping, pool export and seed checks, reproducible resume after an interrupted
checkpoint write, and the CUDA requirement. `tests/test_dfm_word_infill.py`
covers the word infill sampler's grouping and protected tokens. Both use local
fixtures.
