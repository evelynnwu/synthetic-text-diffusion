"""Measure the CURRENT sampler's prefix cache per batch (the numbers in the plan's Cause section).

    python pool_memory_fix/probe_memory.py . 25 11     # repo root, batches, seed

Counts live PrefixDistribution objects and their array bytes, plus process RSS. Needs psutil.
"""

import gc
import sys
import time

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, sys.argv[1])
import dfm.joint_sampling as js
from dfm.baseline import load_standard_model
from dfm.sampling import generate_batches
from gpt2LM.data import prepare_data

BATCHES = int(sys.argv[2]) if len(sys.argv) > 2 else 40
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 11
RSS_LIMIT = 8 * 2**30
process = psutil.Process()

stats = {"live": 0, "live_bytes": 0, "peak": 0, "peak_bytes": 0, "created": 0, "evals": 0, "prefixes": 0}


class CountedDistribution(js.PrefixDistribution):
    def __init__(self, token_ids, probabilities):
        super().__init__(token_ids, probabilities)
        self._bytes = self.probabilities.nbytes * 3 + token_ids.nbytes  # probabilities, weights, cumulative
        stats["live"] += 1
        stats["live_bytes"] += self._bytes
        stats["created"] += 1
        if stats["live_bytes"] > stats["peak_bytes"]:
            stats["peak"], stats["peak_bytes"] = stats["live"], stats["live_bytes"]

    def __del__(self):
        stats["live"] -= 1
        stats["live_bytes"] -= self._bytes


original_completions = js.conditioned_completions


def counted_completions(roots, lengths, evaluate, rng, batch_size):
    def counted(prefixes):
        stats["evals"] += 1
        stats["prefixes"] += len(prefixes)
        return evaluate(prefixes)
    return original_completions(roots, lengths, counted, rng, batch_size)


js.PrefixDistribution = CountedDistribution
js.conditioned_completions = counted_completions
import dfm.sampling as sampling  # noqa: E402  (draw_joint_spans was imported by name)
sampling.draw_joint_spans = js.draw_joint_spans

device = torch.device("cpu")
model, config = load_standard_model(device)
loader_config = {**config, "training": {**config["training"], "batch_size": 32}}
tokenizer, loaders = prepare_data(loader_config, split_names=("train",))
loader = DataLoader(loaders["train"].dataset, batch_size=32)
print(f"train blocks {len(loader.dataset)}, batches {len(loader)}; probing {BATCHES} batches, seed {SEED}", flush=True)
print("batch  sec   rss_MB  peak_live_dists  peak_live_MB  dists_created  prefix_evals", flush=True)

batches = (batch for index, batch in zip(range(BATCHES), loader))
start = time.perf_counter()
for index, (real, filled) in enumerate(generate_batches(model, batches, tokenizer, device, SEED, batch_size=32)):
    gc.collect()
    rss = process.memory_info().rss
    print(f"{index:5d} {time.perf_counter() - start:6.1f} {rss / 2**20:8.0f} {stats['peak']:16d} "
          f"{stats['peak_bytes'] / 2**20:13.1f} {stats['created']:14d} {stats['prefixes']:13d}", flush=True)
    stats.update(peak=0, peak_bytes=0, created=0, prefixes=0, evals=0)
    start = time.perf_counter()
    if rss > RSS_LIMIT:
        print("RSS limit reached; stopping.", flush=True)
        break
print(f"live dists after run: {stats['live']} ({stats['live_bytes'] / 2**20:.1f} MB)")
