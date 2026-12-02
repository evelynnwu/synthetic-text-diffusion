"""Reconstruction probes, whole-word masking, and sequential infill."""

import re
from bisect import bisect_left, bisect_right
from functools import partial
from itertools import accumulate

import torch
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from dfm import DEFAULT_CACHE_CAP, SELECTED_SAMPLING, TOKEN_REVEAL_STEPS
from dfm.joint_sampling import draw_joint_spans


WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


def exact_mask(tokens, rate, generator):
    count = max(1, round(tokens.shape[1] * rate))
    draws = torch.rand(tokens.shape, device=tokens.device, generator=generator)
    positions = draws.topk(count, dim=1).indices
    return torch.zeros_like(tokens, dtype=torch.bool).scatter_(1, positions, True)


def lexical_class(piece):
    """Classify complete alphanumeric pieces by whether they carry a leading space."""
    text = piece.decode("utf-8", errors="replace")
    if text.startswith(" ") and text[1:].isalnum():
        return 0
    if text.isalnum():
        return 1
    return -1


def vocabulary(tokenizer):
    decoder = {symbol: value for value, symbol in bytes_to_unicode().items()}
    special_ids = set(tokenizer.all_special_ids)
    pieces = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    token_bytes = [
        b" " if index in special_ids else bytes(decoder[symbol] for symbol in piece)
        for index, piece in enumerate(pieces)
    ]
    return token_bytes, torch.tensor([lexical_class(piece) for piece in token_bytes])


def word_groups(ids, token_bytes, classes):
    """Map decoded word spans to eligible BPE pieces inside the packed block."""
    pieces = [token_bytes[index] for index in ids]
    ends = list(accumulate(map(len, pieces)))
    text = b"".join(pieces).decode("utf-8", errors="surrogateescape")
    offsets = range(len(text) + 1) if text.isascii() else list(accumulate(
        (len(char.encode("utf-8", "surrogateescape")) for char in text), initial=0,
    ))
    for word in WORD.finditer(text):
        start = bisect_right(ends, offsets[word.start()])
        stop = bisect_left(ends, offsets[word.end()]) + 1
        if all(classes[index] >= 0 for index in ids[start:stop]):
            yield list(range(start, stop))


def word_schedule(source, mask_rate, generator, group_words):
    priorities = torch.rand(source.shape, generator=generator).tolist()
    target = max(1, round(mask_rate * source.shape[1]))
    masks = []
    schedule = []
    for ids, priority in zip(source.tolist(), priorities, strict=True):
        spans = sorted(group_words(ids), key=lambda span: priority[span[0]], reverse=True)
        mask = [False] * len(ids)
        chosen = []
        marked = 0
        for span in spans:
            if marked >= target:
                break
            for position in span:
                mask[position] = True
            chosen.append((span[0], len(span)))
            marked += len(span)
        schedule.append(chosen)
        masks.append(mask)
    return torch.tensor(masks, dtype=torch.bool, device=source.device).reshape_as(source), schedule


def sampling_generators(device, seed):
    return torch.Generator().manual_seed(seed), torch.Generator(device=device).manual_seed(seed + 1)


@torch.inference_mode()
def generate_token_batches(model, batches, tokenizer, device, seed, *, mask_rate, generators=None,
                           output_device=None, include_masks=False):
    """Mask individual nonspecial positions and reveal by categorical sampling at temperature 1."""
    device = torch.device(device)
    output_device = device if output_device is None else torch.device(output_device)
    mask_rng, sampling_rng = generators if generators is not None else sampling_generators(device, seed)
    special = torch.zeros(len(tokenizer), dtype=torch.bool)
    special[[*tokenizer.all_special_ids]] = True
    invalid = special.to(device)

    for source in batches:
        source = source.cpu()
        priorities = torch.rand(source.shape, generator=mask_rng).masked_fill_(special[source], -torch.inf)
        budget = max(1, round(mask_rate * source.shape[1]))
        top = priorities.topk(budget, dim=1)
        positions = top.indices.to(device)
        eligible = top.values.isfinite().to(device)
        real = source.to(device)
        mask = torch.zeros_like(real, dtype=torch.bool).scatter_(1, positions, eligible)
        filled = real.masked_fill(mask, tokenizer.mask_token_id)
        remaining = eligible.sum(dim=1, keepdim=True)
        steps = min(TOKEN_REVEAL_STEPS, budget)
        for revealed in range(steps):
            start, end = revealed * budget // steps, (revealed + 1) * budget // steps
            update = torch.zeros_like(mask).scatter_(1, positions[:, start:end], eligible[:, start:end])
            time = 1 - remaining / real.shape[1]
            logits = model(filled, time, update).float().masked_fill_(invalid, -torch.inf)
            filled[update] = torch.multinomial(logits.softmax(dim=-1), 1, generator=sampling_rng).squeeze(1)
            remaining -= eligible[:, start:end].sum(dim=1, keepdim=True)
        result = (real.to(output_device), filled.to(output_device))
        yield (*result, mask.to(output_device)) if include_masks else result


def generate_batches(model, batches, tokenizer, device, seed, *, batch_size, mask_rate=SELECTED_SAMPLING["mask_rate"],
                     cache_cap=DEFAULT_CACHE_CAP, generators=None, stats=None, output_device=None):
    """Infill CPU source batches, keeping both random streams across the input."""
    device = torch.device(device)
    output_device = device if output_device is None else torch.device(output_device)
    token_bytes, classes = vocabulary(tokenizer)
    group_words = partial(word_groups, token_bytes=token_bytes, classes=classes.tolist())
    classes = classes.to(device)
    if stats is None:
        stats = {}
    mask_rng, sampling_rng = generators if generators is not None else sampling_generators(device, seed)
    for source in batches:
        mask, schedule = word_schedule(source, mask_rate, mask_rng, group_words)
        real, mask = source.to(device), mask.to(device)
        filled = draw_joint_spans(
            model, real, mask, schedule, temperature=SELECTED_SAMPLING["temperature"],
            mask_id=tokenizer.mask_token_id, pad_id=tokenizer.pad_token_id, classes=classes,
            generator=sampling_rng, batch_size=batch_size, cache_cap=cache_cap, stats=stats,
        )
        if ((filled.ne(real) & ~mask) | classes[filled].ne(classes[real])).any():
            raise RuntimeError("Infill changed a protected position or leading-space class.")
        yield real.to(output_device), filled.to(output_device)
