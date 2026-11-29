"""Learning-rate schedules and gradient clipping shared by the trainers."""

import math

import torch


def learning_rate_factor(warmup_updates, total_updates, schedule, min_ratio):
    """Return the multiplier for each optimizer update."""
    if schedule not in ("constant", "cosine"):
        raise ValueError("lr_schedule must be 'constant' or 'cosine'.")

    def factor(update):
        if update < warmup_updates:
            return (update + 1) / warmup_updates
        if schedule == "constant":
            return 1.0
        decay_updates = max(1, total_updates - warmup_updates)
        progress = min(1.0, (update - warmup_updates) / decay_updates)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor


class GradientClipper:
    """Clip gradients and count updates on-device until the end of the epoch."""

    def __init__(self, max_norm, device, warmup_remaining):
        self.max_norm = max_norm
        self.warmup_remaining = warmup_remaining
        self.updates = 0
        self.counts = torch.zeros(2, dtype=torch.int64, device=device)

    def step(self, parameters):
        norm = torch.nn.utils.clip_grad_norm_(parameters, self.max_norm)
        bucket = int(self.updates >= self.warmup_remaining)
        self.counts[bucket].add_(norm > self.max_norm)
        self.updates += 1
        return norm

    def metrics(self):
        warmup_clips, post_warmup_clips = self.counts.tolist()
        clipped = warmup_clips + post_warmup_clips
        post_warmup = max(0, self.updates - self.warmup_remaining)
        return {
            "clip_total_updates": self.updates,
            "clipped_updates": clipped,
            "clip_fraction": clipped / self.updates if self.updates else None,
            "post_warmup_updates": post_warmup,
            "post_warmup_clipped_updates": post_warmup_clips,
            "post_warmup_clip_fraction": post_warmup_clips / post_warmup if post_warmup else None,
        }
