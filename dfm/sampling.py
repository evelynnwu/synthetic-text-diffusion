"""Reconstruction probes, whole-word masking, and sequential infill."""

import re
from bisect import bisect_left, bisect_right
from functools import partial
from itertools import accumulate

import torch
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from dfm import SELECTED_SAMPLING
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
    offsets = list(accumulate((len(char.encode("utf-8", "surrogateescape")) for char in text), initial=0))
    for word in WORD.finditer(text):
        start = bisect_right(ends, offsets[word.start()])
        stop = bisect_left(ends, offsets[word.end()]) + 1
        if all(classes[index] >= 0 for index in ids[start:stop]):
            yield list(range(start, stop))


def word_schedule(source, mask_rate, generator, group_words):
    priorities = torch.rand(source.shape, generator=generator)
    target = max(1, round(mask_rate * source.shape[1]))
    mask = torch.zeros_like(source, dtype=torch.bool)
    schedule = []
    for row, ids in enumerate(source.tolist()):
        spans = sorted(group_words(ids), key=lambda span: float(priorities[row, span[0]]), reverse=True)
        chosen = []
        marked = 0
        for span in spans:
            if marked >= target:
                break
            mask[row, span] = True
            chosen.append((span[0], len(span)))
            marked += len(span)
        schedule.append(chosen)
    return mask, schedule


def generate_batches(model, batches, tokenizer, device, seed, *, batch_size, mask_rate=SELECTED_SAMPLING["mask_rate"]):
    """Infill CPU source batches, keeping both random streams across the input."""
    token_bytes, classes = vocabulary(tokenizer)
    group_words = partial(word_groups, token_bytes=token_bytes, classes=classes.tolist())
    classes = classes.to(device)
    mask_rng = torch.Generator().manual_seed(seed)
    sampling_rng = torch.Generator(device=device).manual_seed(seed + 1)
    for source in batches:
        mask, schedule = word_schedule(source, mask_rate, mask_rng, group_words)
        real, mask = source.to(device), mask.to(device)
        filled = draw_joint_spans(
            model, real, mask, schedule, temperature=SELECTED_SAMPLING["temperature"],
            mask_id=tokenizer.mask_token_id, pad_id=tokenizer.pad_token_id, classes=classes,
            generator=sampling_rng, batch_size=batch_size,
        )
        if not torch.equal(filled[~mask], real[~mask]) or not torch.equal(classes[filled], classes[real]):
            raise RuntimeError("Word-joint infill changed a protected position or leading-space class.")
        yield real, filled
