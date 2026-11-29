"""Replot or replay the archived token-infill calibration at 30% masking.

From the repository root, run `python -m dfm.research.sweep`
to rebuild the CSV and plot. Add `--replay` to reproduce the measurements
from the DFM checkpoint and the saved source blocks and masks. The run
manifest records the development sweep seeds.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BPE = "changed_token_rate"
WORDS = "word_edits_per_block"
PPL = "dfm_ppl_ratio"


def word_distance(source, generated):
    """Count the minimum word insertions, deletions, and substitutions."""
    previous = list(range(len(generated) + 1))
    for row, original in enumerate(source, 1):
        current = [row]
        for col, replacement in enumerate(generated, 1):
            current.append(min(previous[col] + 1, current[col - 1] + 1,
                               previous[col - 1] + (original != replacement)))
        previous = current
    return previous[-1]


def replay(manifest, archive):
    import torch
    from safetensors.torch import load_file
    from torch.nn.functional import cross_entropy

    from dfm.baseline import DiscreteFlowModel
    from dfm.sampling import WORD
    from gpt2LM.data import load_tokenizer

    device = torch.device(manifest["device_type"])
    torch.set_num_threads(manifest["cpu_threads"])
    torch.set_float32_matmul_precision(manifest["float32_matmul_precision"])
    checkpoint = HERE.parents[1] / manifest["checkpoints"]["dfm"]["path"]
    model = DiscreteFlowModel(**json.loads((checkpoint / "config.json").read_text(encoding="utf-8")))
    model.load_state_dict(load_file(checkpoint / "model.safetensors"))
    model.to(device).eval()
    tokenizer = load_tokenizer()
    mask_id, pad_id = tokenizer.mask_token_id, tokenizer.pad_token_id
    source = torch.as_tensor(archive["source_tokens"], dtype=torch.long, device=device)
    edit_masks = torch.as_tensor(archive["edit_masks"], device=device)
    probes = torch.as_tensor(archive["probe_masks"], device=device)
    batch_size = manifest["batch_size"]
    batches = [slice(i, i + batch_size) for i in range(0, len(source), batch_size)]
    observations = np.empty((len(manifest["settings"]), *edit_masks.shape[:2], 3), dtype=np.float64)

    def infill(tokens, mask, temperature, steps, generator):
        order = torch.rand(tokens.shape, device=device, generator=generator).masked_fill(~mask, torch.inf).argsort(dim=1)
        count = mask[0].sum().item()
        result = tokens.masked_fill(mask, mask_id)
        revealed = 0
        for step in range(1, steps + 1):
            next_count = step * count // steps
            if next_count == revealed:
                continue
            time = torch.full((len(tokens), 1), 1 - (count - revealed) / tokens.shape[1], device=device)
            update = torch.zeros_like(mask).scatter_(1, order[:, revealed:next_count], True)
            logits = model(result, time, update).float()
            logits[:, [mask_id, pad_id]] = -torch.inf
            probabilities = (logits / temperature).softmax(dim=-1)
            result[update] = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
            revealed = next_count
        return result

    def decode_words(tokens):
        texts = tokenizer.batch_decode(tokens.tolist(), clean_up_tokenization_spaces=False)
        return [WORD.findall(text.replace(tokenizer.eos_token, " ")) for text in texts]

    def score(tokens, masks):
        time = torch.full((len(tokens), 1), 1 - manifest["probe_mask_rate"], device=device)
        losses = []
        for mask in masks:
            logits = model(tokens.masked_fill(mask, mask_id), time, mask)
            nll = cross_entropy(logits.float(), tokens[mask], reduction="none")
            losses.append(nll.reshape(len(tokens), -1).mean(dim=1))
        return torch.stack(losses).mean(dim=0)

    source_words = decode_words(source.cpu())
    with torch.inference_mode():
        baseline = torch.cat([score(source[batch], probes[:, batch]) for batch in batches])
        for condition, setting in enumerate(manifest["settings"]):
            for replicate, seed in enumerate(manifest["infill_seeds"]):
                rng = torch.Generator(device=device).manual_seed(seed)
                for batch in batches:
                    original = source[batch]
                    generated = infill(original, edit_masks[replicate, batch], setting["temperature"], setting["steps"], rng)
                    changed = generated.ne(original).sum(dim=1).cpu().numpy() / original.shape[1]
                    edits = [word_distance(before, after) for before, after
                             in zip(source_words[batch], decode_words(generated.cpu()))]
                    delta = score(generated, probes[:, batch]) - baseline[batch]
                    observations[condition, replicate, batch] = np.column_stack((changed, edits, delta.cpu().numpy()))
            print(f"T={setting['temperature']:.1f}, {setting['steps']} steps", flush=True)
    return observations


def summarize(observations, manifest, targets):
    # Keep all seeds for each source together and reuse its bootstrap draw across settings.
    by_block = observations.mean(axis=1)
    blocks = by_block.shape[1]
    draws = manifest["bootstrap_draws"]
    rng = np.random.default_rng(manifest["bootstrap_seed"])
    resamples = rng.integers(blocks, size=(draws, blocks))
    weights = np.zeros((draws, blocks))
    np.add.at(weights, (np.arange(draws)[:, None], resamples), 1 / blocks)
    estimates, bootstrap = by_block.mean(axis=1), weights @ by_block
    estimates[:, 2], bootstrap[:, :, 2] = np.exp(estimates[:, 2]), np.exp(bootstrap[:, :, 2])

    rows = []
    for setting, point, samples in zip(manifest["settings"], estimates, bootstrap):
        row = {**setting, "actual_reveal_steps": setting["steps"]}
        for metric, value, distribution in zip((BPE, WORDS, PPL), point, samples.T):
            low, high = np.quantile(distribution, (0.025, 0.975))
            row.update({metric: value, f"{metric}_lo": low, f"{metric}_hi": high})
        row["meets_both_targets"] = all(lo <= row[key] <= hi for key, (lo, hi) in targets.items())
        row["both_intervals_inside_targets"] = all(
            lo <= row[f"{key}_lo"] <= row[f"{key}_hi"] <= hi for key, (lo, hi) in targets.items()
        )
        rows.append(row)
    return rows


def plot(rows, selected, targets, output):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    colors = {0.8: "#147489", 1.0: "#82478C", 1.2: "#AA4A14"}
    markers = {8: "o", 16: "s", 32: "D"}
    fig = Figure(figsize=(8.4, 5.5), layout="constrained")
    ax = fig.subplots()
    fig.suptitle("DFM calibration at 30% masking", weight="bold", ha="left", x=0.014)
    ax.set(xlabel="Changed BPE tokens", ylabel="DFM perplexity ratio", xlim=(15.8, 20),
           ylim=(0.84, 1.62), xticks=[16, 17, 18, 19, 20])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.2)
    low, high = targets[PPL]
    ax.axhspan(low, high, color="#E4EFE4")
    ax.axhline(1, color="#6C7771", linewidth=0.9, linestyle=":")
    ax.text(19.86, 1.09, f"DFM target {low:.2f}–{high:.2f}", ha="right", color="#345540", fontsize=9)
    for row in rows:
        x, y = 100 * row[BPE], row[PPL]
        color = colors[row["temperature"]]
        xerr = [[100 * (row[BPE] - row[BPE + "_lo"])], [100 * (row[BPE + "_hi"] - row[BPE])]]
        yerr = [[y - row[PPL + "_lo"]], [row[PPL + "_hi"] - y]]
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=color, alpha=0.34, capsize=2)
        ax.scatter(x, y, marker=markers[row["steps"]], facecolors="white", edgecolors=color, zorder=3)
    x, y = 100 * selected[BPE], selected[PPL]
    ax.scatter(x, y, s=145, facecolors="none", edgecolors="#133B46", linewidths=1.35, zorder=4)
    ax.annotate(f"Selected · T = {selected['temperature']:.1f}, {selected['steps']} steps\n"
                f"{x:.2f}% changed BPE · {y:.3f} DFM ratio", xy=(x, y), xytext=(16.05, 1.30),
                fontsize=9, color="#133B46", va="center",
                arrowprops={"arrowstyle": "-", "color": "#48656A", "linewidth": 0.9})
    legend = [
        *[Line2D([], [], marker="o", linestyle="none", color=color, label=f"T = {temp:.1f}")
          for temp, color in colors.items()],
        *[Line2D([], [], marker=marker, linestyle="none", color="#4B555A", markerfacecolor="white",
                 label=f"{steps} steps") for steps, marker in markers.items()],
    ]
    caption = "Bars show paired 95% intervals. All token-change intervals fit the 12–25% target."
    fig.legend(handles=legend, loc="outside lower center", ncols=6, frameon=False, title=caption, title_fontsize=9)
    fig.savefig(output, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Repeat infilling and DFM scoring on the saved inputs")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    targets = summary["proposal_thresholds"]
    with np.load(HERE / "observations.npz") as archive:
        observations = archive["observations"]
        if args.replay:
            regenerated = replay(manifest, archive)
            np.testing.assert_array_equal(regenerated, observations)
            observations = regenerated
    rows = summarize(observations, manifest, targets)
    selected = next(row for row in rows if all(row[key] == value for key, value in summary["selected_setting"].items()))
    if not selected["meets_both_targets"]:
        raise ValueError("The selected setting must meet both targets on pooled point estimates.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "sweep.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, selected, targets, args.output_dir / "selection.png")


if __name__ == "__main__":
    main()
