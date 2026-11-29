"""Measure the standard sampler on matched development blocks and probe masks."""

import copy
import csv
import json

import numpy as np
import torch
from torch.nn import functional as F

from dfm import SELECTED_SAMPLING, STANDARD_DFM_MODEL, STANDARD_DFM_SHA256
from dfm.baseline import load_standard_model
from dfm.research.sweep import HERE
from dfm.sampling import generate_batches
from gpt2LM.artifacts import staged_output, write_json
from gpt2LM.data import load_tokenizer


def probe_losses(model, tokens, probes, probe_rate, mask_id, batch_size):
    by_probe = []
    for probe in probes:
        parts = []
        for blocks, mask in zip(tokens.split(batch_size), probe.split(batch_size), strict=True):
            time = torch.full((len(blocks), 1), 1 - probe_rate, device=blocks.device)
            logits = model(blocks.masked_fill(mask, mask_id), time, mask)
            losses = F.cross_entropy(logits.float(), blocks[mask], reduction="none")
            parts.append(losses.reshape(len(blocks), -1).mean(dim=1).cpu().numpy())
        by_probe.append(np.concatenate(parts))
    return np.mean(by_probe, axis=0, dtype=np.float64)


def plot(path, rows, config):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    figure = Figure(figsize=(8.6, 5.0), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set(xlabel="Changed BPE tokens (% of all tokens)", ylabel="DFM masked perplexity ratio")
    axis.set_title("Sequential word infill · cosine DFM", loc="left", weight="bold", pad=25)
    axis.text(0, 1.015, f"Temperature {config['temperature']:.1f} · {config['blocks']} development blocks · "
              f"{len(config['mask_seeds'])} sampling seeds · 95% block-bootstrap intervals", transform=axis.transAxes,
              fontsize=9, color="#526071")
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}×"))
    axis.grid(axis="y", alpha=0.20)
    axis.spines[["top", "right"]].set_visible(False)
    axis.plot([row["changed_token_rate"] for row in rows], [row["dfm_ppl_ratio"] for row in rows],
              color="#a9bad0", linewidth=1, zorder=1)
    for row in rows:
        x, y = row["changed_token_rate"], row["dfm_ppl_ratio"]
        standard = row["mask_rate"] == SELECTED_SAMPLING["mask_rate"]
        axis.errorbar(x, y, xerr=np.maximum([[x - row["changed_lo"]], [row["changed_hi"] - x]], 0),
                      yerr=np.maximum([[y - row["ratio_lo"]], [row["ratio_hi"] - y]], 0),
                      fmt="*" if standard else "o", color="#155fa0", capsize=3, markersize=11 if standard else 5)
        label = f"{100 * row['mask_rate']:g}% mask"
        axis.annotate(label, (x, y), xytext=(8, 7), textcoords="offset points", color="#17283d", fontsize=9)
    figure.savefig(path, dpi=180)


@torch.inference_mode()
def run_sweep(args, device, output):
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    with np.load(HERE / "observations.npz", allow_pickle=False) as archive:
        indices = np.random.default_rng(manifest["data"]["source_seed"]).permutation(len(archive["source_indices"]))
        if args.offset + args.blocks > len(indices):
            raise ValueError(f"The calibration archive contains {len(indices)} development blocks.")
        indices = np.sort(indices[args.offset:args.offset + args.blocks])
        source_ids = archive["source_indices"][indices]
        source = torch.tensor(archive["source_tokens"][indices], dtype=torch.long)
        probes = torch.tensor(archive["probe_masks"][:, indices], dtype=torch.bool, device=device)

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    model, _ = load_standard_model(device)
    sampling_model = copy.deepcopy(model).half() if device.type == "cuda" else model
    tokenizer = load_tokenizer()
    probe_rate = manifest["probe_mask_rate"]
    mask_id = tokenizer.mask_token_id
    original = probe_losses(model, source.to(device), probes, probe_rate, mask_id, args.batch_size)
    seeds = manifest["sampling_seeds"][:args.replicates]
    draws = manifest["bootstrap_draws"]
    resamples = np.random.default_rng(manifest["bootstrap_seed"]).integers(args.blocks, size=(draws, args.blocks))
    rows, all_changed, all_delta = [], [], []
    for rate in sorted(set(args.mask_rates)):
        changes, losses = [], []
        for seed in seeds:
            (real, generated), = generate_batches(sampling_model, [source], tokenizer, device, seed,
                                                   batch_size=args.batch_size, mask_rate=rate)
            changes.append(generated.ne(real).float().mean(dim=1).cpu().numpy())
            losses.append(probe_losses(model, generated, probes, probe_rate, mask_id, args.batch_size))
        changed = np.mean(changes, axis=0, dtype=np.float64)
        generated_loss = np.mean(losses, axis=0)
        delta = generated_loss - original
        changed_lo, changed_hi = np.quantile(changed[resamples].mean(axis=1), (0.025, 0.975)).tolist()
        ratio_lo, ratio_hi = np.exp(np.quantile(delta[resamples].mean(axis=1), (0.025, 0.975))).tolist()
        row = {**SELECTED_SAMPLING, "mask_rate": rate, "changed_token_rate": float(changed.mean()),
               "changed_lo": changed_lo, "changed_hi": changed_hi, "dfm_ppl": float(np.exp(generated_loss.mean())),
               "dfm_ppl_ratio": float(np.exp(delta.mean())), "ratio_lo": ratio_lo, "ratio_hi": ratio_hi}
        rows.append(row)
        all_changed.append(changed)
        all_delta.append(delta)
        print(json.dumps(row), flush=True)

    config = {**SELECTED_SAMPLING, "base_model": STANDARD_DFM_MODEL, "checkpoint_sha256": STANDARD_DFM_SHA256,
              "dataset": manifest["data"], "blocks": args.blocks, "block_offset": args.offset,
              "source_indices": source_ids.tolist(), "batch_size": args.batch_size, "mask_seeds": seeds,
              "sampling_seeds": [seed + 1 for seed in seeds], "probe_seeds": manifest["probe_seeds"],
              "probe_mask_rate": probe_rate, "device": str(device), "bootstrap_draws": draws,
              "bootstrap_seed": manifest["bootstrap_seed"],
              "sampling_precision": str(sampling_model.token_embedding.weight.dtype).removeprefix("torch.")}
    with staged_output(output) as stage:
        write_json(stage / "config.json", config)
        write_json(stage / "summary.json", {"original_dfm_ppl": float(np.exp(original.mean())), "settings": rows})
        with (stage / "sweep.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(stage / "per_block.npz", source_indices=source_ids,
                            changed_token_rate=all_changed, dfm_nll_delta=all_delta)
        plot(stage / "tradeoff.png", rows, config)
