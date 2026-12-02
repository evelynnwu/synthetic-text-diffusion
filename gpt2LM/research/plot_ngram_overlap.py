"""Compare generated n-gram overlap across the seed-11 v2 checkpoints."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from safetensors.torch import load_file
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from fetch_weights import matches_manifest
from gpt2LM.data import load_tokenizer


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "gpt2LM/results_v2"
OUTPUT = ROOT / "gpt2LM/research/pretraining_plots"
WIDTHS = (256, 320, 384, 512)
CONDITIONS = {
    "real": ("Real only", "#275b9c", "o"),
    "random15": ("Random replacement 15%", "#b25421", "s"),
    "synth30": ("Synthetic 30%", "#00806e", "D"),
}
SPLITS = ("train", "test")
ORDERS = (8, 13)
SEED = 11
PROMPT_LENGTH = 32
CONTINUATION_LENGTH = 48
PROMPT_COUNT = 2048
BASENAME = "ngram_overlap_seed11"


def resolve_weights(width, condition, manifest, asset_dirs):
    run = RESULTS / f"width{width}" / condition / f"seed{SEED}" / "pretrain"
    path = run / "best_model/model.safetensors"
    key = path.relative_to(ROOT).as_posix()
    asset_name = key.replace("/", "__")
    for candidate in (path, *(directory / asset_name for directory in asset_dirs)):
        if candidate.is_file() and matches_manifest(candidate, manifest[key]):
            return run, candidate
    raise FileNotFoundError(f"No checkpoint matching the v2 manifest for {key}")


@torch.inference_mode()
def greedy_continuations(run, weights, prompts, device, batch_size):
    config = GPT2Config.from_pretrained(run / "best_model", local_files_only=True)
    model = GPT2LMHeadModel(config)
    missing, unexpected = model.load_state_dict(load_file(weights), strict=False)
    if set(missing) - {"lm_head.weight"} or unexpected:
        raise ValueError(f"Checkpoint does not match the exported model config: {weights}")
    model = model.eval().to(device)
    generated = []
    for offset in range(0, len(prompts), batch_size):
        tokens = torch.as_tensor(prompts[offset:offset + batch_size], device=device)
        cache = None
        continuation = []
        # Decode a fixed number of positions, including across packed line boundaries.
        for _ in range(CONTINUATION_LENGTH):
            output = model(tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            tokens = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            continuation.append(tokens)
        generated.append(torch.cat(continuation, dim=1).cpu().numpy())
    return np.concatenate(generated)


def ngram_windows(tokens, n, special_ids):
    windows = sliding_window_view(tokens, n, axis=1)
    valid = ~sliding_window_view(np.isin(tokens, special_ids), n, axis=1).any(axis=-1)
    return windows, valid


def ngram_records(windows):
    # Fixed-width byte records preserve exact token equality without hashing.
    tokens = np.ascontiguousarray(windows, dtype=np.dtype("<u2"))
    return tokens.view(np.dtype((np.void, tokens.shape[-1] * tokens.itemsize)))[..., 0]


def score(generated, source, n, special_ids, train_index):
    windows, valid = ngram_windows(generated, n, special_ids)
    records = ngram_records(windows)
    unique = [np.unique(row[mask]) for row, mask in zip(records, valid)]
    queries = np.concatenate(unique)
    positions = np.searchsorted(train_index, queries).clip(max=len(train_index) - 1)
    hits = np.count_nonzero(train_index[positions] == queries)
    target = source[:, :n]
    eligible = ~np.isin(target, special_ids).any(axis=1)
    recovered = np.count_nonzero(eligible & (generated[:, :n] == target).all(axis=1))
    return {
        "train_ngram_matches": hits,
        "generated_unique_ngrams": len(queries),
        "train_corpus_overlap_pct": 100 * hits / len(queries),
        "source_prefix_matches": recovered,
        "eligible_source_prefixes": np.count_nonzero(eligible),
        "source_prefix_recovery_pct": 100 * recovered / np.count_nonzero(eligible),
    }


def plot(rows, destination):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.05))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.69, bottom=0.23, wspace=0.32)
    fig.text(0.065, 0.93, "Verbatim overlap across model widths", size=20, weight="bold")
    fig.text(
        0.065, 0.873,
        f"BabyLM pretraining, seed {SEED}  •  {PROMPT_COUNT:,} prompts per split  •  "
        f"{PROMPT_LENGTH}-token prompts and {CONTINUATION_LENGTH}-token greedy continuations",
        size=10.5, color="#46586a",
    )
    values = {(r["width"], r["condition"], r["split"], r["n"]): r for r in rows}
    for ax, n in zip(axes[:2], ORDERS):
        for condition, (_, color, marker) in CONDITIONS.items():
            for split, style in zip(SPLITS, ("-", "--")):
                rates = [values[w, condition, split, n]["train_corpus_overlap_pct"] for w in WIDTHS]
                ax.plot(WIDTHS, rates, color=color, marker=marker, ls=style, lw=1.8, ms=4.5)
        ax.set_title(f"{n}-token overlap", loc="left", weight="bold", pad=10)
        ax.set_ylabel("Found in real training text")
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_ylim(bottom=0)

    recovery = axes[2]
    for condition, (_, color, marker) in CONDITIONS.items():
        gaps = [
            values[w, condition, "train", 13]["source_prefix_recovery_pct"]
            - values[w, condition, "test", 13]["source_prefix_recovery_pct"]
            for w in WIDTHS
        ]
        recovery.plot(WIDTHS, gaps, color=color, marker=marker, lw=1.8, ms=4.5)
    recovery.set_title("13-token source recovery gap", loc="left", weight="bold", pad=10)
    recovery.set_ylabel("Train − test (percentage points)")
    recovery.axhline(0, color="#8393a0", lw=0.8)

    for ax in axes:
        ax.set_xticks(WIDTHS)
        ax.set_xlabel("Model width")
        ax.grid(axis="y", color="#e4ebf0")
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#b7c3cc")
        ax.tick_params(color="#b7c3cc", labelcolor="#283c50")

    legend = [Line2D([0], [0], color=color, marker=marker, label=label, lw=2)
              for label, color, marker in CONDITIONS.values()]
    legend.extend([
        Line2D([0], [0], color="#46586a", label="Training prompts"),
        Line2D([0], [0], color="#46586a", ls="--", label="Held-out test prompts"),
    ])
    fig.legend(handles=legend, ncol=5, loc="upper left", bbox_to_anchor=(0.059, 0.832), frameon=False)
    fig.text(
        0.065, 0.113,
        "Overlap counts distinct generated n-grams per continuation. Recovery checks whether the first 13 generated tokens match the original suffix.",
        size=9, color="#46586a",
    )
    fig.text(0.065, 0.078, "N-grams containing special tokens are excluded. Tokens are BabyLM BPE subwords.",
             size=9, color="#46586a")
    recovery_counts = []
    for split, label in zip(SPLITS, ("training", "test")):
        split_rows = [r for r in rows if r["split"] == split and r["n"] == 13]
        counts = [r["source_prefix_matches"] for r in split_rows]
        eligible = split_rows[0]["eligible_source_prefixes"]
        recovery_counts.append(f"{min(counts)}–{max(counts)} of {eligible:,} eligible {label} prompts")
    fig.text(0.065, 0.043, f"Per checkpoint, exact recovery matched {' and '.join(recovery_counts)}.",
             size=9, color="#46586a")
    fig.savefig(destination, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed-dir", type=Path, required=True, help="Verified BabyLM packed train/test data")
    parser.add_argument("--asset-dir", type=Path, action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    blocks = {}
    for split in SPLITS:
        path, = args.packed_dir.glob(f"{split}_*.npy")
        blocks[split] = np.load(path, mmap_mode="r", allow_pickle=False)
    tokenizer = load_tokenizer()
    special_ids = tokenizer.all_special_ids
    rng = np.random.default_rng(SEED)
    sampled = [blocks[split][rng.choice(len(blocks[split]), PROMPT_COUNT, replace=False)] for split in SPLITS]
    sampled = np.stack(sampled)
    prompts = sampled[:, :, :PROMPT_LENGTH].reshape(-1, PROMPT_LENGTH)
    prompts = prompts.astype(np.int64)
    source = sampled[:, :, PROMPT_LENGTH:PROMPT_LENGTH + CONTINUATION_LENGTH]
    manifest = json.loads((RESULTS / "weights_manifest.json").read_text(encoding="utf-8"))["weights"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generated = {}
    epochs = {}
    for width, condition in product(WIDTHS, CONDITIONS):
        run, weights = resolve_weights(width, condition, manifest, args.asset_dir)
        epochs[width, condition] = json.loads((run / "summary.json").read_text())["selected_epoch"]
        print(f"Generating on {device}: width {width}, {condition}", flush=True)
        tokens = greedy_continuations(run, weights, prompts, device, args.batch_size)
        generated[width, condition] = tokens.reshape(source.shape)

    rows = []
    for n in ORDERS:
        print(f"Scoring {n}-token overlap", flush=True)
        windows, valid = ngram_windows(blocks["train"], n, special_ids)
        train_index = np.unique(ngram_records(windows[valid]))
        for (width, condition), continuations in generated.items():
            for split, tokens, target in zip(SPLITS, continuations, source):
                rows.append({
                    "width": width, "condition": condition, "seed": SEED,
                    "selected_epoch": epochs[width, condition], "split": split, "n": n,
                    "prompts": len(tokens), **score(tokens, target, n, special_ids, train_index),
                })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / f"{BASENAME}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, OUTPUT / f"{BASENAME}.png")


if __name__ == "__main__":
    main()
