# BabyLM discrete flow matching

`python -m dfm` trains the bidirectional generator, evaluates infill settings,
and exports the training pools used for GPT-2 mixtures. The model shares the
pinned BabyLM splits, 8,192-entry tokenizer, and 128-token blocks with GPT-2.

## Generate training pools

The standard is the seed-42 epoch-19 cosine checkpoint trained at peak LR
`4.5e-4`, with **32% requested masking** and **temperature 1.0**.
Generation verifies the retained checkpoint's SHA-256 before loading it.

```sh
git lfs pull --include="dfm/results/best_model/model.safetensors"
python -m dfm generate --seed 11 --output-dir dfm/data/pool_cosine32_seed11 --require-cuda
python -m gpt2LM.train --width 256 --seed 11 \
  --synthetic dfm/data/pool_cosine32_seed11/dfm_train.npy --synthetic-percent 30
```

The masking budget counts BPE tokens across the whole block. The sampler masks
eligible words in random order until it reaches the budget or exhausts them.
It then samples a word's BPE pieces left to right, conditioning each draw
on the visible context and the piece's original leading-space class. Each
block finishes its current word before starting the next. Punctuation, standalone
whitespace, special tokens, and other protected pieces stay fixed. Whole words
can bring the realized mask rate slightly over the budget. Reconstructing
original pieces brings the changed-token rate below the realized mask rate.

Generate one pool per LM seed (11, 22, 33) and reuse it across widths and
synthetic block shares (30%, 50%, 70%). Keep `dfm_train.npy`, `config.json`,
and `summary.json` together. Mixed training verifies each DFM pool's seed,
sampler, mask rate, temperature, and checkpoint hash. CUDA runs sample in
float16 and CPU runs sample in float32.

Generation writes to `<output-dir>.partial` and checkpoints the pool offset and
both random streams every 50 batches. Rerun the same command to resume from
the last checkpoint. `--checkpoint-every` changes the interval and
`--max-batches` pauses after saving a checkpoint.

### Work and CPU RAM

Before softmax, the sampler excludes logits outside the required boundary class.
This gives the DFM conditional restricted to legal pieces, including when legal
mass would underflow under an unrestricted softmax. Each pass makes one draw
per active block, and the sampler holds no rejection queue or prefix cache.
The pool config records `sequential_boundary_conditioned` for this recipe.

The bounded sampler scores each masked position once. Each pass advances one
position in every active block, including blocks that have already moved on to
their next word. For `N` blocks of length `S` and scoring batch size `B`, it
uses at most `N*S` scored rows and `ceil(N/B)*S` scoring calls. Pool batches
have `N <= B`, so there are at most 128 passes per pool batch. CUDA scores
with eager forwards and holds no graph memory pools. On a recoverable CUDA
allocation failure during upload or scoring, generation halves the scoring
batch and reuses the same random draws. The checkpoint records the reduced
capacity so a resumed run can start at that size.
If capacity drops to `C` rows, a pass uses at most `ceil(N/C)` model calls.
The model and one scoring row must fit on the selected device.

The sampler has no prefix cache. On CUDA it reads back one batch of half-precision
logits and draws on the CPU using one reusable cumulative probability row. At
batch size 32, the raw logits use 512 KiB and the packed upload uses 32.5 KiB.
The rest of the sampler workspace grows only with the batch and vocabulary,
regardless of how small a piece's legal probability is. Model loading hashes
the checkpoint in chunks, maps its weights, and moves them directly to the
inference dtype and device. The runtime, tokenization, and OS file cache also
contribute to process and machine memory. Corpus preparation
reads disk-backed text in chunks and spools packed token batches to disk. The pool
writer writes output batches directly to the `.npy` file and flushes them before
saving the next checkpoint.

Set `--wall-seconds` to supervise generation with a deadline. With a deadline,
generation defaults to checkpointing every batch. Use the same output directory
to resume.

```sh
python -m dfm generate --wall-seconds 3600 \
  --seed 11 --output-dir dfm/data/pool_cosine32_seed11 --require-cuda
```

A whole-process memory ceiling belongs to the job runtime on the deployment
host. The portable deadline requests termination, and completion depends on
hardware and I/O.

To reproduce the generation latency and scoring-work percentiles on the
archived development blocks, run `python -m dfm.research.benchmark_bounded`.

## Evaluate on development blocks

```sh
python -m dfm sweep --output-dir dfm/data/cosine32_dev --require-cuda
python -m dfm sweep --mask-rates 0.30 0.32 0.34 --output-dir dfm/data/cosine32_nearby --require-cuda
```

The default evaluates 32% masking on 64 saved development blocks with two
sampling seeds. Original and generated texts use the same 30% reconstruction
probes. The command writes a CSV, a tradeoff plot with paired block-bootstrap
intervals, and the per-block observations.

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
implements training. `pool_export.py` writes resumable pools, `sampling.py` implements masking, and
`joint_sampling.py` implements the conditioned draws.
[Discrete Flow Matching](https://arxiv.org/abs/2407.15595)

Run `python -m unittest discover -s tests -v` to check training, resume, pool
provenance, and sequential word sampling on local fixtures.
