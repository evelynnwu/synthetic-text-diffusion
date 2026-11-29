"""Measure generation latency and verify the scoring bound on archived blocks."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from dfm import SELECTED_SAMPLING
from dfm.baseline import load_standard_model
from dfm.sampling import generate_batches, vocabulary, word_groups, word_schedule
from gpt2LM.data import load_tokenizer


def measure(model, source, tokenizer, device, seed, batch_size, group_words):
    batches = source.split(batch_size)
    mask_rng = torch.Generator().manual_seed(seed)
    stats = {"scoring_calls": 0, "scored_rows": 0}
    generated = generate_batches(model, batches, tokenizer, device, seed, batch_size=batch_size, stats=stats)
    observations = []
    for batch in batches:
        mask, _ = word_schedule(batch, SELECTED_SAMPLING["mask_rate"], mask_rng, group_words)
        calls_before, rows_before = stats["scoring_calls"], stats["scored_rows"]
        start = time.perf_counter()
        next(generated)
        elapsed = time.perf_counter() - start
        calls = stats["scoring_calls"] - calls_before
        rows = stats["scored_rows"] - rows_before
        if rows != int(mask.sum()) or calls != int(mask.sum(dim=1).max()):
            raise RuntimeError("Bounded sampling exceeded one score per masked piece.")
        observations.append((elapsed, calls, rows))
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 22, 33, 42, 52, 62, 72, 82, 92, 102, 112, 122))
    parser.add_argument("--blocks", type=int, default=256)
    args = parser.parse_args()
    if min(args.batch_size, args.blocks) < 1:
        parser.error("Batch size and block count must be positive.")
    if not torch.cuda.is_available():
        parser.error("This benchmark requires CUDA.")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    model, _ = load_standard_model(device, dtype=torch.float16)
    tokenizer = load_tokenizer()
    token_bytes, classes = vocabulary(tokenizer)
    group_words = partial(word_groups, token_bytes=token_bytes, classes=classes.tolist())
    with np.load(Path(__file__).with_name("observations.npz"), allow_pickle=False) as archive:
        source = torch.from_numpy(archive["source_tokens"][:args.blocks]).long()

    results = []
    with torch.inference_mode():
        measure(model, source[:args.batch_size], tokenizer, device, 183, args.batch_size, group_words)
        for seed in args.seeds:
            results.extend(measure(model, source, tokenizer, device, seed, args.batch_size, group_words))
            print(f"Completed {len(results)} batches.", flush=True)

    percentiles = np.percentile(results, (50, 95, 99, 100), axis=0).T.tolist()
    print(json.dumps({
        "batches": len(results), "quantiles": ["p50", "p95", "p99", "max"],
        "seconds": percentiles[0], "calls": percentiles[1], "rows": percentiles[2],
    }))


if __name__ == "__main__":
    main()
