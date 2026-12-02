"""Compare the selected pretraining checkpoints on shared clean BabyLM splits."""

import csv
from itertools import product
import json
from statistics import mean

from .plot_pretraining import (
    CONDITIONS,
    FIXED_RATES,
    FIXED_RATE_RESULTS,
    GRID,
    INK,
    MUTED,
    OUTPUT,
    RESULTS,
    heading,
    plt,
    read_epoch_metrics,
    save,
)


WIDTHS = tuple(FIXED_RATES)
SEEDS = (11, 22, 33)
MARKERS = {"real": "o", "random15": "s", "synth30": "D"}
SWEEPS = {
    "shared": (FIXED_RATE_RESULTS, "Shared peak LR within each width"),
    "tuned": (RESULTS, "Tuned peak LR for each condition"),
}
EVAL_KEYS = (
    "dataset_name", "dataset_revision", "tokenizer_path", "seq_len",
    "split_seed", "val_fraction", "test_fraction",
)
BASENAME = "clean_text_generalization"


def read_runs():
    rows = {}
    eval_configs = set()
    for sweep, width, condition, seed in product(SWEEPS, WIDTHS, MARKERS, SEEDS):
        root, _ = SWEEPS[sweep]
        run = root / f"width{width}" / condition / f"seed{seed}" / "pretrain"
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        eval_configs.add(tuple(config["data"][key] for key in EVAL_KEYS))
        training = config["training"]
        if training["seed"] != seed:
            raise ValueError(f"Unexpected training seed for {run}")
        peak_lr = training["learning_rate"]
        if sweep == "shared" and peak_lr != FIXED_RATES[width]:
            raise ValueError(f"Expected the shared peak LR for {run}")
        epochs = read_epoch_metrics(run, summary)
        last_epoch = max(epochs)
        test_loss = summary["real_test_loss"]
        train_loss = summary["real_train_loss"]
        rows[sweep, width, condition, seed] = {
            "peak_lr": peak_lr,
            "selected_epoch": summary["selected_epoch"],
            "last_epoch": last_epoch,
            "clean_train_nll": train_loss,
            "clean_test_nll": test_loss,
            "test_minus_train_nll": test_loss - train_loss,
            "best_dev_nll": summary["real_dev_loss"],
            "last_dev_nll": epochs[last_epoch]["real_dev_loss"],
            "last_minus_best_dev_nll": epochs[last_epoch]["real_dev_loss"] - summary["real_dev_loss"],
        }
    if len(eval_configs) != 1:
        raise ValueError("Expected the same clean-text evaluation configuration across runs")

    for (sweep, width, _, seed), values in rows.items():
        baseline = rows[sweep, width, "real", seed]
        values["test_nll_vs_real"] = values["clean_test_nll"] - baseline["clean_test_nll"]
    return rows


def draw_series(ax, rows, sweep):
    # Put the whiskers beside the markers so even nearly coincident caps stay visible.
    whisker_widths = [width + 8 for width in WIDTHS]
    for condition, marker in MARKERS.items():
        label, color = CONDITIONS[condition]
        samples = [
            [rows[sweep, width, condition, seed]["test_minus_train_nll"] for seed in SEEDS]
            for width in WIDTHS
        ]
        means = [mean(sample) for sample in samples]
        ranges = [
            [center - min(sample) for center, sample in zip(means, samples)],
            [max(sample) - center for center, sample in zip(means, samples)],
        ]
        ax.plot(WIDTHS, means, label=label, color=color, marker=marker, lw=1.8, ms=4.6)
        ax.errorbar(whisker_widths, means, yerr=ranges, fmt="none", ecolor=color,
                    capsize=3.3, capthick=1.35, elinewidth=1.35, zorder=4)


def plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.108, right=0.966, top=0.714, bottom=0.209, wspace=0.15)
    heading(
        fig, 0.108, "Train–test loss gap across model widths",
        "Clean BabyLM next-token loss at the checkpoint selected by development loss",
    )
    for ax, (sweep, (_, title)) in zip(axes, SWEEPS.items()):
        ax.set_title(title, loc="left", size=11, weight="bold", pad=10, color=INK)
        draw_series(ax, rows, sweep)
        ax.set_xlabel("Model width", color=INK)
        ax.set_xticks(WIDTHS)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#bdc9d2")
        ax.tick_params(color="#bdc9d2", labelcolor=INK)

    axes[0].set_ylabel("Test minus train NLL\n(nats per token)", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.10, 0.843), ncol=3, frameon=False)
    fig.text(
        0.108, 0.066,
        "Markers show the mean across seeds 11, 22 and 33. Whiskers to their right show the observed min–max.",
        size=9.2, color=MUTED,
    )
    save(fig, f"{BASENAME}.png")


def main():
    rows = read_runs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / f"{BASENAME}.csv").open("w", newline="", encoding="utf-8") as file:
        columns = ("lr_regime", "width", "condition", "seed", *next(iter(rows.values())))
        writer = csv.writer(file)
        writer.writerow(columns)
        for keys, values in rows.items():
            writer.writerow((*keys, *values.values()))
    plot(rows)


if __name__ == "__main__":
    main()
