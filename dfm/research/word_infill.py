"""Compare masking and sampling schemes on saved development blocks."""

import argparse
import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from functools import partial
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from dfm import SELECTED_SAMPLING
from dfm.baseline import DiscreteFlowModel, reconstruction
from dfm.research.sweep import HERE as CALIBRATION_DIR, WORD
from dfm.sampling import exact_mask, infill
from gpt2LM.artifacts import staged_output, unused_directory, write_json
from gpt2LM.data import REPO_ROOT, load_tokenizer


def lexical_class(piece):
    """Classify complete alphanumeric pieces by whether they carry a leading space."""
    text = piece.decode("utf-8", errors="replace")
    if text.startswith(" ") and text[1:].isalnum():
        return 0
    if text.isalnum():
        return 1
    return -1


def vocabulary(tokenizer):
    """Recover the raw bytes hidden behind the byte-level BPE alphabet."""
    decoder = {symbol: value for value, symbol in bytes_to_unicode().items()}
    special_ids = set(tokenizer.all_special_ids)
    pieces = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    token_bytes = [
        b" " if index in special_ids else bytes(decoder[symbol] for symbol in piece)
        for index, piece in enumerate(pieces)
    ]
    return token_bytes, torch.tensor([lexical_class(piece) for piece in token_bytes])


def word_groups(ids, token_bytes, classes):
    """Map decoded word spans back to all their tokens inside the packed block."""
    pieces = [token_bytes[index] for index in ids]
    ends = list(accumulate(map(len, pieces)))
    # Surrogate escapes retain byte offsets when a block cuts through a UTF-8 character.
    text = b"".join(pieces).decode("utf-8", errors="surrogateescape")
    offsets = list(accumulate((len(char.encode("utf-8", "surrogateescape")) for char in text), initial=0))
    for word in WORD.finditer(text):
        start = bisect_right(ends, offsets[word.start()])
        stop = bisect_left(ends, offsets[word.end()]) + 1
        if all(classes[index] >= 0 for index in ids[start:stop]):
            yield list(range(start, stop))


def eligible_token_groups(ids, classes):
    return ([position] for position, index in enumerate(ids) if classes[index] >= 0)


def mask_groups(tokens, rate, generator, *, groups):
    """Draw whole groups in random order up to the token budget."""
    target = max(1, round(tokens.shape[1] * rate))
    priorities = torch.rand(tokens.shape, generator=generator)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    for row, ids in enumerate(tokens.tolist()):
        selected = 0
        for group in sorted(groups(ids), key=lambda group: priorities[row, group[0]].item(), reverse=True):
            mask[row, group] = True
            selected += len(group)
            if selected >= target:
                break
    return mask


def lexical_candidates(logits, _original, *, classes):
    logits.masked_fill_(classes < 0, -torch.inf)


def boundary_candidates(logits, original, *, classes):
    allowed = (classes >= 0) & classes.eq(classes[original, None])
    logits.masked_fill_(~allowed, -torch.inf)


def infill_by_mask_size(sampler, tokens, mask, *, generator, constrain):
    result = tokens.clone()
    counts = mask.sum(dim=1)
    # Run the same reveal schedule on rows with the same realized mask size.
    for count in counts.unique().tolist():
        if count:
            rows = counts == count
            result[rows] = sampler(tokens[rows], mask[rows], generator=generator, constrain=constrain)
    return result


def comparison_schemes(model, tokenizer, device):
    token_bytes, classes = vocabulary(tokenizer)
    class_ids = classes.tolist()
    token_mask = partial(mask_groups, groups=partial(eligible_token_groups, classes=class_ids))
    word_mask = partial(mask_groups, groups=partial(word_groups, token_bytes=token_bytes, classes=class_ids))

    sampler = partial(
        infill, model, temperature=SELECTED_SAMPLING["temperature"], steps=SELECTED_SAMPLING["steps"],
        mask_id=tokenizer.mask_token_id, pad_id=tokenizer.pad_token_id,
    )
    classes = classes.to(device)
    lexical_sampler = partial(infill_by_mask_size, sampler, constrain=partial(lexical_candidates, classes=classes))
    boundary_sampler = partial(infill_by_mask_size, sampler, constrain=partial(boundary_candidates, classes=classes))
    return {
        "baseline": (exact_mask, sampler),
        "eligible_tokens": (token_mask, lexical_sampler),
        "whole_word_mask": (word_mask, lexical_sampler),
        "boundary_sampling": (token_mask, boundary_sampler),
        "word_infill": (word_mask, boundary_sampler),
    }


@torch.inference_mode()
def compare(model, source, probes, tokenizer, device, seed, batch_size, *, schemes, probe_rate):
    mask_rngs = {name: torch.Generator().manual_seed(seed) for name in schemes}
    sample_rngs = {name: torch.Generator(device=device).manual_seed(seed + 1) for name in schemes}
    original_loss = 0.0
    totals = {name: {"masked": 0, "changed": 0, "loss": 0.0} for name in schemes}
    for batch, probe in zip(source.split(batch_size), probes.split(batch_size), strict=True):
        tokens, probe = batch.to(device), probe.to(device)
        time = torch.full((len(tokens), 1), 1 - probe_rate, device=device)
        original_loss += reconstruction(model, tokens, probe, time, tokenizer.mask_token_id).item()
        for name, (masker, sampler) in schemes.items():
            mask = masker(batch, SELECTED_SAMPLING["mask_rate"], mask_rngs[name]).to(device)
            generated = sampler(tokens, mask, generator=sample_rngs[name])
            totals[name]["masked"] += mask.sum().item()
            totals[name]["changed"] += tokens.ne(generated).sum().item()
            totals[name]["loss"] += reconstruction(model, generated, probe, time, tokenizer.mask_token_id).item()
    scored_tokens = probes.sum().item()
    return {
        mode: {
            "masked_token_rate": total["masked"] / source.numel(),
            "changed_token_rate": total["changed"] / source.numel(),
            "dfm_ppl_ratio": math.exp((total["loss"] - original_loss) / scored_tokens),
        }
        for mode, total in totals.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in the range 0 to 2**32 - 1.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    output = unused_directory(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((CALIBRATION_DIR / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = manifest["checkpoints"]["dfm"]
    export = REPO_ROOT / checkpoint["path"]
    weights = (export / "model.safetensors").read_bytes()
    if hashlib.sha256(weights).hexdigest() != checkpoint["sha256"]:
        raise ValueError("Fetch the shared DFM checkpoint from Git LFS. Its weights must match the calibration manifest.")
    model = DiscreteFlowModel(**json.loads((export / "config.json").read_text(encoding="utf-8")))
    model.load_state_dict(load(weights))
    model.to(device).eval()
    tokenizer = load_tokenizer()
    with np.load(CALIBRATION_DIR / "observations.npz", allow_pickle=False) as archive:
        source = torch.as_tensor(archive["source_tokens"], dtype=torch.long)
        probes = torch.as_tensor(archive["probe_masks"][0], dtype=torch.bool)
    schemes = comparison_schemes(model, tokenizer, device)
    probe_rate = manifest["probe_mask_rate"]
    results = compare(
        model, source, probes, tokenizer, device, args.seed, args.batch_size, schemes=schemes, probe_rate=probe_rate,
    )
    with staged_output(output) as stage:
        write_json(stage / "config.json", {
            "checkpoint": checkpoint,
            "split": "val",
            "source": "dfm/research/observations.npz",
            "blocks": len(source),
            "probe_seed": manifest["probe_seeds"][0],
            "probe_mask_rate": probe_rate,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "device_type": device.type,
            "torch_version": torch.__version__,
            **SELECTED_SAMPLING,
            "conditions": list(schemes),
        })
        write_json(stage / "summary.json", results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
