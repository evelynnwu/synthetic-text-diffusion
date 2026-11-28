"""Token masking and the calibrated DFM reveal schedule."""

import torch


def exact_mask(tokens, rate, generator):
    count = max(1, round(tokens.shape[1] * rate))
    draws = torch.rand(tokens.shape, device=tokens.device, generator=generator)
    positions = draws.topk(count, dim=1).indices
    return torch.zeros_like(tokens, dtype=torch.bool).scatter_(1, positions, True)


@torch.inference_mode()
def infill(model, tokens, mask, temperature, steps, mask_id, pad_id, generator, *, constrain=None):
    """Reveal masked tokens in random order on a linear schedule with equal counts per row."""
    draws = torch.rand(tokens.shape, device=tokens.device, generator=generator)
    order = draws.masked_fill(~mask, torch.inf).argsort(dim=1)
    count = mask[0].sum().item()
    result = tokens.masked_fill(mask, mask_id)
    revealed = 0
    for step in range(1, steps + 1):
        next_count = step * count // steps
        if next_count == revealed:
            continue
        visible_fraction = 1 - (count - revealed) / tokens.shape[1]
        time = torch.full((len(tokens), 1), visible_fraction, device=tokens.device)
        update = torch.zeros_like(mask).scatter_(1, order[:, revealed:next_count], True)
        logits = model(result, time, update).float()
        logits[:, [mask_id, pad_id]] = -torch.inf
        if constrain is not None:
            constrain(logits, tokens[update])
        probabilities = (logits / temperature).softmax(dim=-1)
        result[update] = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
        revealed = next_count
    return result
