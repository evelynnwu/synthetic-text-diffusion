"""Resumable pool export: checkpoints, progress lines, and memory returned to the OS between batches.

The pool is written into <output>.partial/ next to the final folder. Every checkpoint flushes the
partial pool and saves both random generators, so rerunning the same command after a crash continues
from the last checkpoint and draws exactly what an uninterrupted run would have drawn.
"""

import ctypes
import os
import shutil
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import dfm
from dfm.sampling import vocabulary, word_groups, word_schedule
from gpt2LM.artifacts import write_json
from pool_memory_fix.sampler import draw_joint_spans

try:
    _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
except (OSError, AttributeError):
    _malloc_trim = None


def release_memory():
    """Hand glibc's freed heap pages back to the OS so RSS falls after a large round."""
    if _malloc_trim is not None:
        _malloc_trim(0)


def resident_gb():
    try:
        with open("/proc/self/statm") as file:
            return int(file.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except OSError:
        return None


def generate_batches(model, loader, tokenizer, device, seed, *, batch_size, cache_cap, state=None,
                     mask_rate=dfm.SELECTED_SAMPLING["mask_rate"]):
    """dfm.sampling.generate_batches with the capped sampler and restorable random streams."""
    token_bytes, classes = vocabulary(tokenizer)
    group_words = partial(word_groups, token_bytes=token_bytes, classes=classes.tolist())
    classes = classes.to(device)
    mask_rng = torch.Generator().manual_seed(seed)
    sampling_rng = torch.Generator(device=device).manual_seed(seed + 1)
    if state is not None:
        mask_rng.set_state(state["mask_rng"])
        sampling_rng.set_state(state["sampling_rng"])
    for source in loader:
        stats = {}
        mask, schedule = word_schedule(source, mask_rate, mask_rng, group_words)
        real, mask = source.to(device), mask.to(device)
        filled = draw_joint_spans(
            model, real, mask, schedule, temperature=dfm.SELECTED_SAMPLING["temperature"],
            mask_id=tokenizer.mask_token_id, pad_id=tokenizer.pad_token_id, classes=classes,
            generator=sampling_rng, batch_size=batch_size, cache_cap=cache_cap, stats=stats,
        )
        if not torch.equal(filled[~mask], real[~mask]) or not torch.equal(classes[filled], classes[real]):
            raise RuntimeError("Word-joint infill changed a protected position or leading-space class.")
        yield real, filled, stats, {"mask_rng": mask_rng.get_state(), "sampling_rng": sampling_rng.get_state()}


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def export_pool(model, dataset, tokenizer, device, seed, output, *, batch_size, cache_cap,
                checkpoint_every=50, log_every=20, max_batches=None, base_model=dfm.STANDARD_DFM_MODEL):
    """Write the pool to output, resuming from output.partial if a checkpoint is there.

    Returns the output path when the pool is complete, or None when max_batches stopped it early.
    """
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    staging = output.with_name(output.name + ".partial")
    pool_path, checkpoint_path = staging / "dfm_train.npy", staging / "checkpoint.pt"
    shape = (len(dataset), len(dataset[0]))
    settings = {
        **dfm.standard_pool_sampling(seed), "batch_size": batch_size, "cache_cap": cache_cap,
        "blocks": shape[0], "seq_len": shape[1],
    }

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        if checkpoint["settings"] != settings:
            raise ValueError(f"{staging} was started with different settings: {checkpoint['settings']}")
        pool = np.load(pool_path, mmap_mode="r+")
        offset, state, totals = checkpoint["blocks_done"], checkpoint["state"], checkpoint["totals"]
        totals["resumes"] += 1
        print(f"Resuming {output.name} at block {offset:,} of {shape[0]:,}.", flush=True)
    else:
        # Without a checkpoint nothing written so far can be trusted to continue from.
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        pool = np.lib.format.open_memmap(pool_path, mode="w+", dtype=np.int32, shape=shape)
        offset, state = 0, None
        totals = {"changed": 0, "capped_rounds": 0, "peak_cached": 0, "resumes": 0}

    first_batch = offset // batch_size
    loader = DataLoader(Subset(dataset, range(offset, shape[0])), batch_size=batch_size)
    total_batches = -(-shape[0] // batch_size)
    started, started_offset = time.perf_counter(), offset
    model.eval()
    try:
        batches = generate_batches(model, loader, tokenizer, device, seed, batch_size=batch_size,
                                   cache_cap=cache_cap, state=state)
        for index, (real, generated, stats, state) in enumerate(batches, start=first_batch):
            end = offset + len(real)
            pool[offset:end] = generated.cpu().numpy()
            totals["changed"] += real.ne(generated).sum().item()
            totals["capped_rounds"] += stats.get("capped_rounds", 0)
            totals["peak_cached"] = max(totals["peak_cached"], stats.get("peak_cached", 0))
            offset = end
            release_memory()
            done = index + 1
            stopping = max_batches is not None and done - first_batch >= max_batches
            if done % checkpoint_every == 0 or offset == shape[0] or stopping:
                pool.flush()
                save_checkpoint(checkpoint_path, {
                    "settings": settings, "blocks_done": offset, "state": state, "totals": totals,
                })
            if done % log_every == 0 or offset == shape[0]:
                minutes = (time.perf_counter() - started) / 60
                rate = (offset - started_offset) / max(minutes, 1e-9)
                hours_left = (shape[0] - offset) / max(rate, 1e-9) / 60
                rss = resident_gb()
                print(
                    f"{time.strftime('%H:%M:%S')} batch {done:,}/{total_batches:,} "
                    f"({offset / shape[0]:.1%}) {rate:,.0f} blocks/min, ~{hours_left:.1f} h left | "
                    f"largest cache {totals['peak_cached']:,} prefixes, capped rounds {totals['capped_rounds']}"
                    + ("" if rss is None else f" | RSS {rss:.1f} GB"),
                    flush=True,
                )
            if stopping:
                break
        pool.flush()
    finally:
        del pool

    if offset < shape[0]:
        print(f"Stopped at block {offset:,}; rerun the same command to continue.", flush=True)
        return None
    write_json(staging / "config.json", {
        "base_model": base_model,
        "split": "train",
        "batch_size": batch_size,
        "sampling_precision": str(next(model.parameters()).dtype).removeprefix("torch."),
        **dfm.standard_pool_sampling(seed),
        "generator": "pool_memory_fix",
        "cache_cap": cache_cap,
        "resumes": totals["resumes"],
    })
    write_json(staging / "summary.json", {
        "blocks": shape[0],
        "train_changed_token_rate": totals["changed"] / (shape[0] * shape[1]),
        "capped_rounds": totals["capped_rounds"],
        "peak_cached_prefixes": totals["peak_cached"],
    })
    checkpoint_path.unlink()
    staging.rename(output)
    return output
