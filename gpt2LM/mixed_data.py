import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Sampler

from .data import (
    DEFAULT_TOKENIZER_PATH,
    TokenBlockDataset,
    _repo_path,
    load_tokenizer,
    prepare_data,
)


class MixedSampler(Sampler):
    """Sample a 70/30 mix with the same examples per epoch as the real-only run."""

    def __init__(self, num_real, num_synthetic, seed):
        if num_real < 1 or num_synthetic < 1:
            raise ValueError("A mixed run needs both real and synthetic blocks.")
        self.num_real = num_real
        self.num_synthetic = num_synthetic
        self.synthetic_per_epoch = round(0.3 * num_real)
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


def load_synthetic_blocks(path, seq_len, vocab_size):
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
    return blocks


def prepare_mixed_data(config):
    data_config = config["data"]
    tokenizer = load_tokenizer(
        data_config.get("tokenizer_path", DEFAULT_TOKENIZER_PATH)
    )
    blocks = load_synthetic_blocks(
        data_config["synthetic_path"], data_config["seq_len"], len(tokenizer)
    )
    _, loaders = prepare_data(config, tokenizer=tokenizer)

    real_loader = loaders["train"]
    real = real_loader.dataset
    synthetic = TokenBlockDataset(blocks)
    seed = config["training"]["seed"]
    loaders["real_train"] = real_loader
    loaders["train"] = DataLoader(
        ConcatDataset([real, synthetic]),
        batch_size=real_loader.batch_size,
        sampler=MixedSampler(len(real), len(synthetic), seed),
        drop_last=real_loader.drop_last,
        num_workers=real_loader.num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
    return tokenizer, loaders
