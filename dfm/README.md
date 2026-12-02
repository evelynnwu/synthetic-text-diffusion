# BabyLM discrete flow matching

`python -m dfm` trains the bidirectional generator, evaluates infill settings,
and exports the training pools used for GPT-2 mixtures. The model shares the
pinned BabyLM splits, 8,192-entry tokenizer, and 128-token blocks with GPT-2.

The research index collects the saved DFM training and infill measurements.
[DFM research](research/README.md)

## Generate training pools

The standard is the seed-42 epoch-19 cosine checkpoint trained at peak LR
`4.5e-4`, with **32% requested masking** and **temperature 1.0**.
Generation verifies the retained checkpoint's SHA-256 before loading it.

```sh
python fetch_weights.py dfm/results/best_model/model.safetensors
python -m dfm generate --seed 11 --output-dir dfm/data/pool_cosine32_seed11 --require-cuda
python -m gpt2LM.train --width 256 --seed 11 \
  --synthetic dfm/data/pool_cosine32_seed11/dfm_train.npy --synthetic-percent 30
```

The masking budget counts BPE tokens across the whole block. The sampler masks
eligible words in random order until it reaches the budget or exhausts them.
It then samples each word's BPE pieces jointly, maintaining each piece's
leading-space class, and commits the complete word before starting the next
one in that block. It batches across blocks. Punctuation, standalone
whitespace, special tokens, and other protected pieces stay fixed. Whole words
can bring the realized mask rate slightly over the budget. Reconstructing
original pieces brings the changed-token rate below the realized mask rate.

Generate one pool per LM seed (11, 22, 33) and reuse it across widths and
synthetic block shares (30%, 50%, 70%). Keep `dfm_train.npy`, `config.json`,
and `summary.json` together. Mixed training verifies each DFM pool's seed,
sampler, mask rate, temperature, and checkpoint hash. CUDA runs sample in
float16 and CPU runs sample in float32.

Generation keeps the compact prefix cache from `pool-memory-fix`. The
default is 10,000 learned prefixes per round. Use `--cache-cap` to adjust
it. Once the cache fills, sampling continues with the existing entries and
the same whole-word distribution. The cap bounds cache growth. Rejection
sampling may still need many attempts for unlikely words.

Generation streams the pool to `<output-dir>.partial` and checkpoints both
random streams every 50 batches. Rerun the same command to resume from the
last checkpoint. `--checkpoint-every` changes the interval and
`--max-batches` pauses after saving a checkpoint. With `--wall-seconds`, an
external timer can stop the worker and the default checkpoint interval is
one batch. Use a fresh output directory for a partial pool from an older
export format or a different sampler.

## Evaluate on development blocks

```sh
python -m dfm sweep --output-dir dfm/data/cosine32_dev --require-cuda
python -m dfm sweep --mask-rates 0.30 0.32 0.34 --output-dir dfm/data/cosine32_nearby --require-cuda
```

The default evaluates 32% masking on 64 saved development blocks with two
sampling seeds. Original and generated texts use the same 30% reconstruction
probes. The command writes a CSV, a tradeoff plot with paired block-bootstrap
intervals, and the per-block observations.

For the valid-token ablation, `python -m dfm.research.token_mask_sweep` uses
the same cosine checkpoint to generate and score infills. It masks and samples
nonspecial token IDs at temperature 1.0 over 32 reveal steps. The sweep
selects the final token-change rate closest to the word-infill pools among
candidates with a masked perplexity ratio below 1.2. See the
[calibration results](research/valid_token_mask_sweep.json) for the selected
mask rate, paired perplexity measurements, and all tested rates. Pass the
selected rate to `python -m dfm generate --token-mask-rate` to export this pool.

The temperature-1 plot compares changed tokens and masked perplexity, including
the measured 32% sequential setting and the `1.20×` limit. [Infill tradeoff](research/temperature_1_infill_mask_rates.png)
· [Consolidated measurements](research/infill_calibration.csv)

## Train a DFM

```sh
python -m dfm train --output-dir dfm/data/model --require-cuda
python -m dfm train --output-dir dfm/data/model --resume --require-cuda
python -m dfm lr-sweep --rates 4.5e-4 6e-4 --output-dir dfm/data/lr_sweep --require-cuda
```

The model uses six bidirectional transformer layers, width 384, eight heads,
learned token and position embeddings, a linear time embedding, and tied
output weights. Training draws a uniform time `t` per block, masks each token
with probability `1-t`, and minimizes masked cross-entropy. New runs select on
variable-mask development loss. Held-out reconstruction uses fixed 30%
masking. A completed run exports `best_model/`, `config.json`, `metrics.jsonl`,
and `summary.json`. Resume with the original settings and device type.
[Learning-rate study](research/learning_rates/)

## Historical calibration

The earlier constant-rate checkpoint and its fixed-30% token infill results
are archived under `research/`. The calibration archive
includes decoded examples and paired observations. Rebuild its CSV and plot
with `python -m dfm.research.sweep --output-dir dfm/data/archived_calibration`.
Add `--replay` to verify the measurements using the checkpoint and environment
recorded in the manifest. The sequential and round-based development sweep
results are saved under `research/word_joint_mask_sweep/`.

## Code sources

The model follows the mask-to-data method from Gat et al. `baseline.py`
implements training and pool export. `sampling.py` implements masking and
`joint_sampling.py` implements the conditioned draws.
[Discrete Flow Matching](https://arxiv.org/abs/2407.15595)

Run `python -m unittest discover -s tests -v` to check training, resume, pool
provenance, and sequential word sampling on local fixtures.
