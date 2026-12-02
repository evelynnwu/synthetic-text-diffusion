import json

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Sampler

from dfm import TOKEN_SAMPLER, standard_pool_sampling, token_pool_sampling

from .data import (
    DEFAULT_TOKENIZER_PATH,
    TokenBlockDataset,
    _repo_path,
    load_tokenizer,
    prepare_data,
)

DEFAULT_SYNTHETIC_PERCENT = 30
SWEEP_SYNTHETIC_PERCENTS = (30, 50, 70)


class MixedSampler(Sampler):
    """Keep the real-only epoch size while replacing a share of its blocks."""

    def __init__(
        self, num_real, num_synthetic, seed, synthetic_percent=DEFAULT_SYNTHETIC_PERCENT
    ):
        if num_real < 1 or num_synthetic < 1:
            raise ValueError("A mixed run needs both real and synthetic blocks.")
        if synthetic_percent not in SWEEP_SYNTHETIC_PERCENTS:
            raise ValueError("Synthetic block percentage must be 30, 50, or 70.")
        self.num_real = num_real
        self.num_synthetic = num_synthetic
        self.synthetic_per_epoch = round(num_real * (synthetic_percent / 100))
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.num_real

    def __iter__(self):
        real_count = self.num_real - self.synthetic_per_epoch
        indices = torch.randperm(self.num_real, generator=self.generator)[
            :real_count
        ].tolist()
        remaining = self.synthetic_per_epoch
        while remaining:
            draw = torch.randperm(self.num_synthetic, generator=self.generator)[
                :remaining
            ]
            indices.extend((draw + self.num_real).tolist())
            remaining -= len(draw)
        order = torch.randperm(len(indices), generator=self.generator).tolist()
        return iter(indices[index] for index in order)


def load_synthetic_blocks(path, seq_len, vocab_size, *, forbidden_ids=()):
    path = _repo_path(path)
    if path.suffix.lower() != ".npy":
        raise ValueError("Synthetic data must be a .npy file.")
    blocks = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(blocks, np.ndarray):
        blocks.close()
        raise ValueError("Synthetic data must contain a single NumPy array.")
    if (
        blocks.ndim != 2
        or blocks.shape[1] != seq_len
        or len(blocks) == 0
        or not np.issubdtype(blocks.dtype, np.integer)
    ):
        raise ValueError(
            f"Synthetic data must be a nonempty integer array of shape (N, {seq_len})."
        )
    if blocks.min() < 0 or blocks.max() >= vocab_size:
        raise ValueError(
            "Synthetic data contains token IDs outside the shared vocabulary."
        )
    if any(np.any(blocks == token_id) for token_id in forbidden_ids if token_id is not None):
        raise ValueError("Synthetic blocks must contain filled, unpadded token sequences.")
    return blocks


def dfm_pool_sampling(path):
    """Read provenance for the reserved DFM pool filename."""
    if path.name != "dfm_train.npy":
        return None
    config_path = path.with_name("config.json")
    if not config_path.is_file():
        raise ValueError(f"DFM pool requires its adjacent config.json: {path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("split") != "train" or "base_model" not in config:
        raise ValueError(f"DFM pool needs train-split provenance: {path}")
    keys = standard_pool_sampling(config.get("seed"))
    sampling = {key: config.get(key) for key in keys}
    if sampling["sampler"] == TOKEN_SAMPLER:
        sampling["steps"] = config.get("steps")
    return sampling


def prepare_mixed_data(config):
    data_config = config["data"]
    tokenizer = load_tokenizer(
        data_config.get("tokenizer_path", DEFAULT_TOKENIZER_PATH)
    )
    synthetic_path = _repo_path(data_config["synthetic_path"])
    sampling = dfm_pool_sampling(synthetic_path)
    training = config["training"]
    if sampling is not None:
        if sampling["seed"] != training["seed"]:
            raise ValueError(f"DFM pool seed {sampling['seed']} does not match LM training seed {training['seed']}.")
        expected = (token_pool_sampling(training["seed"], sampling["mask_rate"])
                    if sampling["sampler"] == TOKEN_SAMPLER else standard_pool_sampling(training["seed"]))
        if sampling != expected:
            raise ValueError("Regenerate this DFM pool in a fresh directory with python -m dfm generate.")
    blocks = load_synthetic_blocks(
        synthetic_path,
        data_config["seq_len"],
        len(tokenizer),
        forbidden_ids=(tokenizer.mask_token_id, tokenizer.pad_token_id),
    )
    if sampling is not None:
        data_config["synthetic_sampling"] = sampling
    seed = training["seed"]
    _, loaders = prepare_data(config, tokenizer=tokenizer)

    real_loader = loaders["train"]
    real = real_loader.dataset
    synthetic = TokenBlockDataset(blocks)
    loaders["real_train"] = real_loader
    loaders["train"] = DataLoader(
        ConcatDataset([real, synthetic]),
        batch_size=real_loader.batch_size,
        sampler=MixedSampler(
            len(real),
            len(synthetic),
            seed,
            data_config.get("synthetic_percent", DEFAULT_SYNTHETIC_PERCENT),
        ),
        drop_last=real_loader.drop_last,
        num_workers=real_loader.num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
    return tokenizer, loaders
