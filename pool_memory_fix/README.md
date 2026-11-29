# Bounded-memory, resumable DFM pool generation

A drop-in replacement for `python -m dfm generate` that keeps a pool's memory bounded and can resume
after a crash. It follows the DFM pool memory fix plan. It is a proposal for review and does not change
`dfm/`. The pools it writes are accepted by `gpt2LM.train` like the standard ones.

```sh
python -m pool_memory_fix --seed 22 --output-dir dfm/data/pool_cosine32_seed22 --require-cuda
```

If the process dies, rerun the same command. It continues from the last checkpoint.

## What changed

| Change | Where | Effect |
| --- | --- | --- |
| Compact cache entries | `sampler.py`, `CompactPrefixDistribution` | Each cached word prefix stores the model's float32 probabilities and only its restricted weights, about 14 KB instead of three float64 arrays (about 81 KB). Draws are bit-for-bit the same, because the model's probabilities are float32 to begin with. |
| Cache cap per round | `sampler.py`, `capped_completions` | At most `--cache-cap` learned prefixes are cached per round (default 10,000, about 140 MB). After that the cache is frozen, so sampling stays exact and only gets slower. Rounds below the cap draw exactly what the current sampler draws. |
| Checkpoints | `export.py`, `export_pool` | Every `--checkpoint-every` batches (default 50), the partial pool and both random generators are saved in `<output-dir>.partial/`. A resumed pool is identical to an uninterrupted one. |
| Memory returned to the OS | `export.py`, `release_memory` | Calls glibc's `malloc_trim(0)` after each batch, so RSS falls after a large round instead of staying at the peak. |
| Progress lines | `export.py` | Every `--log-every` batches (default 20): batch, percent done, blocks per minute, hours left, largest cache, capped rounds, RSS. |

Options: `--batch-size` (default 32, the same as `dfm generate`), `--cache-cap`, `--checkpoint-every`,
`--log-every`, `--max-batches` (stop early, for trials) and `--require-cuda`.

## Results so far

On a Mac CPU, with the real DFM and BabyLM data, seed 11, first 25 of 3,790 batches:

| | Current sampler (`dfm generate`) | `pool_memory_fix` |
| --- | --- | --- |
| Output, first 4 batches | — | Identical to the current sampler |
| Time, 25 batches | 658 s | 660 s |
| Largest cache in a round | about 6,200 prefixes, 503 MB | about 6,200 prefixes, about 85 MB |
| Cap reached | — | Never (cap 10,000) |

Not tested yet: a full pool, or any run on a GPU instance. Before relying on it, run 300+ batches on a
g5.xlarge with `--max-batches 300` and check the progress lines for RSS, capped rounds and speed.

## Tests

From the repository root:

```sh
python -m unittest pool_memory_fix.test_pool_memory_fix -v
```

1. `CompactPrefixDistribution` gives the same draws and masses as `PrefixDistribution` over 200 mixed
   samples and restrictions.
2. With no cap, a small pool is identical to the current sampler's output, and the cache was exercised.
3. A pool stopped after one batch and resumed is identical to an uninterrupted pool. Its `config.json`
   passes the provenance check in `gpt2LM.mixed_data`, and a changed setting refuses to resume.
4. With a cap of 0 or 1, the word distribution still matches the exact value from
   `tests/test_dfm_word_infill.py` (0.06 / 0.16).

`probe_memory.py` measures the current sampler's cache per batch. It produced the numbers above and
needs `psutil`.

## Notes

- On a GPU, the model runs in fp16 as in `dfm generate`. GPU kernels can differ slightly between runs,
  so "identical" holds for the same machine and software; the distribution is the same either way.
- A pool's `config.json` keeps the same sampling keys as a standard pool, and adds `generator`,
  `cache_cap` and `resumes`. Its `summary.json` adds `capped_rounds` and `peak_cached_prefixes`.
- A pool started with `dfm generate` cannot be resumed with this tool. Start it again here.
- At 73 blocks/min on a Mac CPU, a full pool would take about 27 hours. Expect a GPU instance to be
  faster, but this has not been measured.
