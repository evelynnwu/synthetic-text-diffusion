# BabyLM discrete flow matching

This package trains a bidirectional text generator from scratch and exports
context-conditioned infills for the existing GPT-2 mixed-data pipeline.
It implements the mask-to-data generator training protocol in `proposal.tex`.
The completed SageMaker run in `results/dfm/` uses `baseline.py`. Its
`best_model/` export is used by `python dfm.py sweep` and `python dfm.py generate`
in the [shared DFM workflow](../README.md#calibrated-dfm-baseline). The project
selected 30% masking, temperature 1.0, and 16 steps. Generate one training pool
per LM training seed. [Calibration data](research/sweep.csv) · [Selection plot](research/selection.png)

## Quick start

Run from the repository root, in your project Python environment:

```sh
pip install -r requirements.txt

# Small CPU integration check: toy blocks, no BabyLM download, two epochs.
python -m dfm.train --smoke-test --device cpu --output-dir dfm/results/smoke
python -m dfm.generate --checkpoint dfm/results/smoke/best.pt \
  --output-dir data/dfm_smoke --max-blocks 4 --device cpu

# Actual BabyLM training, using the shared pinned corpus and tokenizer.
python -m dfm.train --device cuda --output-dir dfm/results/seed11

# Resume an interrupted job at the last completed epoch.
python -m dfm.train --device cuda --resume dfm/results/seed11/last.pt

# Export the library-backed generator's train-only pool for LM seed 11.
python -m dfm.generate --checkpoint dfm/results/seed11/best.pt --seed 11 \
  --output-dir data/dfm/meta_pool_seed11 --device cuda

# First matched mixed-data AR experiment.
python -m gpt2LM.train --width 256 --seed 11 \
  --synthetic data/dfm/meta_pool_seed11/dfm_train.npy --synthetic-percent 30
```

Each new training/export output directory must not already exist. Smoke runs
are explicitly tagged in summaries and export metadata; their outputs are only
for pipeline checks, not research experiments. The smoke model is smaller but
still uses 128-token blocks and the shared tokenizer.

CPU and CUDA are supported. Training currently uses float32. The full GPU run
has not been benchmarked; lower `batch_size` and increase
`gradient_accumulation_steps` if needed. CPU smoke tests and the unit suite are
validated; full-corpus training and generator quality require a GPU experiment.

## Model and protocol

- Six bidirectional transformer layers, width 384, eight heads, feed-forward
  width 1536, dropout 0.1, tied token/output embeddings, learned positions, and
  sinusoidal time features projected through an MLP. Approximately 14M parameters;
  the exact count is printed and saved. No causal attention or shifted labels.
- Shared 8,192-entry tokenizer, including its existing `[MASK]` ID, and
  length-128 blocks. Reuse `gpt2LM.data` for the pinned BabyLM revision,
  tokenizer checks, packing cache, and 90/5/5 train/dev/test split settings.
- Sample one `t ~ Uniform(0, 1)` per sequence; Meta's linear mixture path masks
  each position with probability `1-t`. Minimize original-token cross-entropy
  only at masked positions. Accumulated gradients are normalized by the total
  number of masked targets in that optimizer update.
- Validate after each epoch using fixed, seeded 30% masks and `t=0.7`. Select
  minimum masked dev loss; stop after three epochs without improvement.
  Losses are weighted by target count. Evaluate test reconstruction loss only
  after loading the selected model, at the end of a training invocation.
- Generate infills by masking 30% of training-block positions and running
  Meta's discrete Euler solver for 16 transitions on a grid from `t=0.7` to 1.
  Context and already revealed tokens have point-mass posteriors so every
  transition, including the final one, preserves them. Pool export excludes
  `[MASK]` and `[PAD]` to satisfy the mixed-data loader; other shared vocabulary
  entries remain allowed.

The exact architecture, optimization settings, and sampling grid above are
recorded in the config. This package defaults to 30% masks and 16 transitions;
the proposal's calibration sweep is available in the separate baseline CLI.
Starting at `t=0.7` matches the initial 30% masking rate.
The existing data loader splits contiguous 1,000-line chunks,
whereas the proposal says “passages”; preserving the existing split keeps DFM
aligned with completed AR experiments.

## Configuration and checkpoints

Defaults are in `configs/babylm.json`: AdamW, learning rate 0.0003, weight decay
0.01, batch size 32, accumulation 4, gradient clipping 1.0, maximum 20 epochs,
training seed 11, validation seed 2026. There is no LR scheduler.

Use `--config path/to/config.json` for a new experiment; `--seed` and
`--max-epochs` override those individual settings. Tune on development data.
Do not use test losses to choose architecture, duration, or sampling settings.

A training run writes:

| File | Contents |
| --- | --- |
| `config.json` | Resolved architecture, data hashes/revision, library versions, source hashes, git revision/dirty status |
| `tokenizer/` | Copy of the shared tokenizer |
| `metrics.jsonl` | Per-epoch masked train/dev losses and optimizer-update counts |
| `best.pt` | Selected model plus config and full resume state |
| `last.pt` | Latest completed epoch and full resume state |
| `summary.json` | Selected epoch, masked dev/test loss, parameter count, updates |

Checkpoints include optimizer state, patience, history, and Python/NumPy/Torch,
CUDA, and data-loader RNG states. Resume in the original output directory with
the same environment/device for reproducibility. Only the maximum epoch budget
may change on resume (`--max-epochs`); early stopping is not reset. An interrupted
incomplete epoch is repeated. If a crash saved a newer `best.pt` before writing
`last.pt`, the loader directs you to resume from `best.pt` instead. Completed
metrics are reconstructed from the checkpoint to avoid duplicate log rows.

## Synthetic pool

The export directory is published only after all its files are written:

- `dfm_train.npy`: integer `(N, 128)` token IDs accepted by the mixed-data loader.
- `edit_masks.npy`: aligned boolean masks of positions selected for infilling.
- `source_indices.npy`: indices in the original ordered training-block array.
- `metadata.json`: checkpoint/data provenance, sampling settings, file hashes,
  selected/changed token counts, and actual edit fractions.
- `examples.json`: decoded before/after pairs for the first eight blocks.

Source blocks can be reconstructed from the shared loader and recorded config.
Only train blocks are exported. `--max-blocks` selects a prefix for a quick
integration check; omit it for the full pool. `--batch-size` defaults to 16.
`--seed` and `--temperature` can override checkpoint sampling settings. Pass
the LM training seed when exporting a pool for mixed pretraining. Batch size
is recorded because it affects the per-batch random streams.

Reuse each seed's pool at 30%, 50%, and 70% synthetic **block** shares. These are
separate from the fixed 30% generator mask rate. A masked token can regenerate
its original ID, so inspect `changed_fraction_all` and
`changed_fraction_masked`, not just the nominal mask rate. Check decoded output
quality before spending compute on the full experiment sweep.

## Code sources

The mask-to-data method comes from Gat et al. (2024). The completed baseline
in `baseline.py` uses a local implementation with PyTorch masking and a
sampler that reveals masked positions in a random order on a fixed schedule.
[Discrete Flow Matching](https://arxiv.org/abs/2407.15595)

The library-backed pipeline uses Meta Platforms' `flow-matching==1.0.10`,
documented by Lipman et al. (2024). In `flow.py` we call
`MixtureDiscreteProbPath` and `PolynomialConvexScheduler(n=1.0)`. In
`sampling.py` we call `MixtureDiscreteEulerSolver` and subclass `ModelWrapper`
to preserve context during infilling. The masked-token loss, training loop,
data adapter, and conditional posterior are implemented here.
[Package release](https://pypi.org/project/flow-matching/1.0.10/) · [Library source](https://github.com/facebookresearch/flow_matching/tree/main/flow_matching) · [Upstream license](https://github.com/facebookresearch/flow_matching/blob/main/LICENSE) · [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264)

Both project generators train from scratch with six PyTorch
`TransformerEncoderLayer` blocks, width 384, the shared 8,192-entry BabyLM
tokenizer, and 128-token sequences. They use learned absolute positions and
add time embeddings to the input. Meta's reference text model uses rotary
positions and timestep-conditioned adaptive layer normalization. Its default
FineWeb-EDU config uses 12 blocks, width 768, and 1,024-token sequences.
[PyTorch encoder layer](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html) · [Meta text model](https://github.com/facebookresearch/flow_matching/blob/main/examples/text/model/transformer.py) · [Meta text config](https://github.com/facebookresearch/flow_matching/blob/main/examples/text/configs/config.yaml)

| Module | Responsibility |
| --- | --- |
| `data.py` | Shared data loading and toy smoke fixtures |
| `model.py` | Bidirectional time-conditioned transformer |
| `flow.py` | Meta path and masked-token loss |
| `trainer.py` | Training, validation, checkpointing, resume |
| `sampling.py` | Conditional posterior and Meta solver integration |
| `train.py` | Training CLI |
| `generate.py` | Synthetic-pool export CLI |

## Tests

```sh
python -m unittest discover -s tests -v
```

DFM coverage includes corruption rates/endpoints, masked-only gradients,
bidirectional context, tiny-batch learning, fixed dev evaluation, reproducible
resume, early stopping, interrupted checkpoint writes, all-step context
preservation, and compatibility with the mixed-data loader. The tests use small
fixtures and do not download the BabyLM corpus.
