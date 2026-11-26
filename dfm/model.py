"""Small bidirectional, time-conditioned transformer trained from scratch."""
import math

import torch
from torch import nn


class DFMModel(nn.Module):
    def __init__(self, vocab_size, seq_len=128, width=384, layers=6, heads=8,
                 dropout=0.1, ff_multiplier=4):
        super().__init__()
        if width % heads or width < 4 or width % 2:
            raise ValueError('width must be even and divisible by heads')
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.tokens = nn.Embedding(vocab_size, width)
        self.positions = nn.Embedding(seq_len, width)
        self.register_buffer('time_frequencies', torch.exp(
            -math.log(10000) * torch.arange(width // 2) / (width // 2 - 1)))
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        # Construct independently: TransformerEncoder clones one layer's initial weights.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, width * ff_multiplier,
                                       dropout, activation='gelu', batch_first=True,
                                       norm_first=True)
            for _ in range(layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)
        self.output_bias = nn.Parameter(torch.zeros(vocab_size))
        nn.init.normal_(self.tokens.weight, std=0.02)
        nn.init.normal_(self.positions.weight, std=0.02)

    def forward(self, token_ids, t):
        if token_ids.ndim != 2 or token_ids.shape[1] > self.seq_len:
            raise ValueError('Expected token IDs of shape (batch, length <= seq_len)')
        if t.shape != (token_ids.shape[0],):
            raise ValueError('Expected one time per sequence')
        phase = t.float()[:, None] * 1000 * self.time_frequencies[None, :]
        time = self.time_mlp(torch.cat([phase.sin(), phase.cos()], dim=-1))
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        h = self.dropout(self.tokens(token_ids) + self.positions(positions) + time[:, None])
        for block in self.blocks:
            h = block(h)  # No causal mask: every token can attend to both directions.
        return torch.nn.functional.linear(self.norm(h), self.tokens.weight, self.output_bias)
