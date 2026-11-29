"""Generate a DFM pool with bounded memory, checkpoints, and progress lines.

    python -m pool_memory_fix --seed 22 --output-dir dfm/data/pool_cosine32_seed22 --require-cuda

Rerun the same command after a crash to continue from the last checkpoint.
"""

import argparse
from pathlib import Path

import torch

from dfm.baseline import load_standard_model
from gpt2LM.data import prepare_data
from pool_memory_fix.export import export_pool


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, help="Use the same seed as the LM training run.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache-cap", type=int, default=10_000,
                        help="Most learned prefixes cached per round (default: 10,000).")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="Batches between checkpoints.")
    parser.add_argument("--log-every", type=int, default=20, help="Batches between progress lines.")
    parser.add_argument("--max-batches", type=int, help="Stop after this many batches (for trials).")
    parser.add_argument("--require-cuda", action="store_true", help="Exit if PyTorch cannot see CUDA.")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("Generation seed must be in the range 0 to 2**32 - 1.")
    if min(args.batch_size, args.checkpoint_every, args.log_every) < 1 or args.cache_cap < 0:
        parser.error("Batch size and intervals must be positive, and the cache cap nonnegative.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        parser.error("CUDA is required, but PyTorch cannot see a CUDA device.")

    model, config = load_standard_model(device)
    if device.type == "cuda":
        model.half()
    loader_config = {**config, "training": {**config["training"], "batch_size": args.batch_size}}
    tokenizer, loaders = prepare_data(loader_config, split_names=("train",))
    export_pool(
        model, loaders["train"].dataset, tokenizer, device, args.seed, args.output_dir,
        batch_size=args.batch_size, cache_cap=args.cache_cap, checkpoint_every=args.checkpoint_every,
        log_every=args.log_every, max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
