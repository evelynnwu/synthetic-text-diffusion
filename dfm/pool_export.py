"""Stream DFM pools to disk and resume at the last flushed batch."""

import math
import os
import time

import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import DataLoader, Subset

import dfm
from dfm.sampling import generate_batches, generate_token_batches, sampling_generators
from gpt2LM.artifacts import unused_directory, write_json


def save_checkpoint(path, settings, offset, generators, changed, stats):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        torch.save({
            "settings": settings, "offset": offset, "changed": changed, "stats": stats,
            "generators": [generator.get_state() for generator in generators],
        }, file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def position_pool(file, shape, offset):
    dtype = np.dtype(np.int32)
    row_bytes = shape[1] * dtype.itemsize
    if offset:
        version = np.lib.format.read_magic(file)
        readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        if version not in readers or readers[version](file) != (shape, False, dtype):
            raise ValueError("The partial pool has an unexpected shape, dtype, or array format.")
        data_start = file.tell()
        if file.seek(0, os.SEEK_END) != data_start + shape[0] * row_bytes:
            raise ValueError("The partial pool has an unexpected file size.")
    else:
        np.lib.format.write_array_header_1_0(file, {
            "descr": np.lib.format.dtype_to_descr(dtype), "fortran_order": False, "shape": shape,
        })
        data_start = file.tell()
        file.truncate(data_start + shape[0] * row_bytes)
    file.seek(data_start + offset * row_bytes)


def export_pool(model, training, tokenizer, device, seed, output, *, cache_cap=dfm.DEFAULT_CACHE_CAP,
                checkpoint_every=50, log_every=20, max_batches=None, token_mask_rate=None):
    device = torch.device(device)
    model.eval()
    dataset, batch_size = training.dataset, training.batch_size
    shape = (len(dataset), model.position_embedding.num_embeddings)
    provenance = {
        "base_model": dfm.STANDARD_DFM_MODEL, "split": "train", "batch_size": batch_size,
        "sampling_precision": str(model.token_embedding.weight.dtype).removeprefix("torch."),
    }
    if token_mask_rate is None:
        provenance.update(dfm.standard_pool_sampling(seed), cache_cap=cache_cap)
    else:
        provenance.update(dfm.token_pool_sampling(seed, token_mask_rate))
    settings = {
        **provenance, "version": 1, "shape": shape, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(output.with_name(f".{output.name}.lock"), timeout=0):
        unused_directory(output)
        stage = output.with_name(f"{output.name}.partial")
        stage.mkdir(exist_ok=True)
        checkpoint_path, pool_path = stage / "checkpoint.pt", stage / "dfm_train.npy"
        generators = sampling_generators(device, seed)
        offset, changed = 0, 0
        stats = {"capped_rounds": 0, "peak_cached": 0}
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
            if checkpoint["settings"] != settings:
                raise ValueError(f"Pool checkpoint in {stage} was created with different generation settings.")
            offset, changed = checkpoint["offset"], checkpoint["changed"]
            stats = checkpoint["stats"]
            for generator, state in zip(generators, checkpoint["generators"], strict=True):
                generator.set_state(state)
            print(f"Resuming {output.name} at block {offset:,} of {shape[0]:,}.", flush=True)
        else:
            if any(path.name != "checkpoint.tmp" for path in stage.iterdir()):
                raise FileExistsError(f"Pool staging directory has files but no checkpoint: {stage}")
            save_checkpoint(checkpoint_path, settings, offset, generators, changed, stats)

        if not 0 <= offset <= shape[0] or (offset < shape[0] and offset % batch_size):
            raise ValueError(f"The partial pool has an invalid checkpoint offset: {offset}")
        first_batch = offset // batch_size
        total_batches = math.ceil(shape[0] / batch_size)
        started, initial_offset = time.monotonic(), offset
        loader = DataLoader(Subset(dataset, range(offset, shape[0])), batch_size=batch_size)
        if token_mask_rate is None:
            batches = generate_batches(model, loader, tokenizer, device, seed, batch_size=batch_size,
                                       cache_cap=cache_cap, generators=generators, stats=stats, output_device="cpu")
        else:
            batches = generate_token_batches(model, loader, tokenizer, device, seed, mask_rate=token_mask_rate,
                                             generators=generators, output_device="cpu")
        with pool_path.open("r+b" if offset else "w+b") as pool:
            position_pool(pool, shape, offset)
            for index, (real, generated) in enumerate(batches, start=first_batch + 1):
                end = offset + len(real)
                block_bytes = generated.numpy().astype(np.int32, copy=False)
                pool.write(memoryview(block_bytes).cast("B"))
                changed += real.ne(generated).sum().item()
                offset = end
                stopping = max_batches is not None and index - first_batch >= max_batches
                if stopping or offset == shape[0] or index % checkpoint_every == 0:
                    pool.flush()
                    os.fsync(pool.fileno())
                    save_checkpoint(checkpoint_path, settings, offset, generators, changed, stats)
                if offset == shape[0] or index % log_every == 0:
                    minutes = max((time.monotonic() - started) / 60, 1e-9)
                    rate = (offset - initial_offset) / minutes
                    progress = (f"Pool batch {index:,}/{total_batches:,} ({offset / shape[0]:.1%}) | "
                                f"{rate:,.0f} blocks/min, ~{(shape[0] - offset) / rate / 60:.1f} h left")
                    if token_mask_rate is None:
                        progress += f" | peak cache {stats['peak_cached']:,} prefixes, {stats['capped_rounds']:,} capped rounds"
                    print(progress, flush=True)
                if stopping:
                    break

        if offset < shape[0]:
            print(f"Stopped at block {offset:,}. Rerun the same command to continue.", flush=True)
            return
        write_json(stage / "config.json", provenance)
        summary = {"blocks": shape[0], "train_changed_token_rate": changed / math.prod(shape)}
        if token_mask_rate is None:
            summary.update(capped_rounds=stats["capped_rounds"], peak_cached_prefixes=stats["peak_cached"])
        write_json(stage / "summary.json", summary)
        # Keep the checkpoint available until the finished pool has been published.
        stage.rename(output)
        (output / checkpoint_path.name).unlink()
