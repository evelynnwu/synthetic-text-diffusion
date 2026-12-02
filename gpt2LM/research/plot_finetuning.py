"""Plot the held-out QQP scores and selected fine-tuning learning rates."""

from collections import defaultdict
import json
from statistics import mean

from plot_pretraining import (
    CONDITIONS,
    INK,
    MUTED,
    RESEARCH,
    RESULTS,
    heading,
    style_axis,
)
import matplotlib.pyplot as plt
import numpy as np


OUTPUT = RESEARCH / "finetuning_plots"
METRICS = (("balanced_accuracy", "Balanced accuracy (%)"), ("f1", "F1 (%)"))
RATE_SCALE = 10_000


def read_results():
    index = json.loads((RESULTS / "qqp_results.json").read_text(encoding="utf-8"))
    runs = defaultdict(dict)
    for run in index["runs"].values():
        runs[run["width"], run["condition"]][run["seed"]] = run
    widths = sorted({width for width, _ in runs})
    return widths, index["rate_selection_seed"], runs


def save(figure, filename):
    figure.savefig(OUTPUT / filename, dpi=210, facecolor="white")
    plt.close(figure)


def plot_heldout_scores(widths, runs):
    figure, axes = plt.subplots(1, 2, figsize=(14.9, 5.7), sharey=True)
    figure.subplots_adjust(left=0.145, right=0.955, bottom=0.16, top=0.79, wspace=0.18)
    heading(
        figure,
        0.045,
        "QQP fine-tuning performance",
        "Mean held-out scores across three seeds by model width and pretraining data type",
    )
    axes[0].set_yticks(
        np.arange(len(CONDITIONS)) + 0.5, [label for label, _ in CONDITIONS.values()]
    )
    axes[0].invert_yaxis()
    for axis, (metric, title) in zip(axes, METRICS):
        scores = [
            [
                [100 * run["test"][metric] for run in runs[width, condition].values()]
                for width in widths
            ]
            for condition in CONDITIONS
        ]
        values = np.array([[mean(cell) for cell in row] for row in scores])
        heatmap = axis.pcolormesh(
            values, cmap="Purples", edgecolors="white", linewidth=2.0
        )
        axis.set_title(title, loc="left", color=INK, fontsize=11, weight="bold", pad=9)
        axis.set_xticks(np.arange(len(widths)) + 0.5, widths)
        axis.set_xlabel("Model width", color=INK, labelpad=8)
        axis.tick_params(length=0, pad=8, colors=MUTED)
        for spine in axis.spines.values():
            spine.set_visible(False)

        for (row, column), value in np.ndenumerate(values):
            cell = scores[row][column]
            color = heatmap.cmap(heatmap.norm(value))
            foreground = (
                "white" if np.dot(color[:3], [0.213, 0.715, 0.072]) < 0.50 else INK
            )
            axis.text(
                column + 0.5,
                row + 0.40,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=foreground,
                fontsize=13,
                weight="bold",
            )
            axis.text(
                column + 0.5,
                row + 0.69,
                f"[{min(cell):.2f}–{max(cell):.2f}]",
                ha="center",
                va="center",
                color=foreground,
                fontsize=8.5,
            )

        bar = figure.colorbar(heatmap, ax=axis, pad=0.025, fraction=0.04, aspect=25)
        bar.ax.tick_params(length=0, colors=MUTED)
        bar.outline.set_visible(False)

    figure.text(
        0.045,
        0.038,
        "Brackets show the observed range across seeds.",
        color=MUTED,
        fontsize=9,
    )
    save(figure, "heldout_scores.png")


def plot_selected_rates(widths, selection_seed, runs):
    figure, axis = plt.subplots(figsize=(8.35, 5.4))
    figure.subplots_adjust(left=0.115, right=0.96, bottom=0.17, top=0.84)
    heading(
        figure,
        0.115,
        "Selected QQP fine-tuning learning rates",
        f"Constant learning rate by model width and data type, selected on seed {selection_seed}",
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    tied_points = defaultdict(list)
    styles = ("-", "--", "-.", ":", (0, (5, 2, 1, 2, 1, 2)))
    for (condition, (label, color)), linestyle in zip(CONDITIONS.items(), styles):
        rates = [
            RATE_SCALE * runs[width, condition][selection_seed]["learning_rate"]
            for width in widths
        ]
        axis.plot(widths, rates, color=color, linestyle=linestyle, lw=1.8, label=label)
        for point in zip(widths, rates):
            tied_points[point].append(color)

    for (width, rate), colors in tied_points.items():
        for ring, color in reversed(list(enumerate(colors))):
            axis.plot(
                width,
                rate,
                marker="o",
                markersize=5.3 + 3 * ring,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.35,
                linestyle="none",
                zorder=4,
            )

    axis.set_xticks(widths, widths)
    ticks = (2, 2.5, 3, 4, 5, 6)
    axis.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
    axis.set_xlim(min(widths) * 0.94, max(widths) * 1.07)
    plotted_rates = [rate for _, rate in tied_points]
    axis.set_ylim(min(plotted_rates) * 0.92, max(plotted_rates) * 1.08)
    axis.minorticks_off()
    axis.set_xlabel("Model width (log scale)", color=INK, labelpad=8)
    axis.set_ylabel("Learning rate (×10⁻⁴, log scale)", color=INK, labelpad=9)
    style_axis(axis)
    axis.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)
    figure.text(
        0.115,
        0.046,
        "Concentric markers indicate identical selected rates.",
        color=MUTED,
        fontsize=9,
    )
    save(figure, "selected_learning_rates.png")


def main():
    widths, selection_seed, runs = read_results()
    OUTPUT.mkdir(exist_ok=True)
    plot_heldout_scores(widths, runs)
    plot_selected_rates(widths, selection_seed, runs)


if __name__ == "__main__":
    main()
