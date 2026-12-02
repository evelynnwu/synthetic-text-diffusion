"""Plot the selected v2 runs and the original fixed-rate runs."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby, product
import json
import math
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np


RESEARCH = Path(__file__).resolve().parent
RESULTS = RESEARCH.parent / "results_v2"
FIXED_RATE_RESULTS = RESEARCH.parent / "results"
FIXED_RATES = {256: 0.0028, 320: 0.0025, 384: 0.0015, 512: 0.0011}
OUTPUT = RESEARCH / "pretraining_plots"
CONDITIONS = {
    "real": ("Real only", "#275b9c"),
    "random15": ("Random replacement 15%", "#b25421"),
    "synth30": ("DFM 30%", "#00806e"),
    "synth50": ("DFM 50%", "#8052a1"),
    "synth70": ("DFM 70%", "#626d19"),
}
INK = "#172c41"
MUTED = "#4b5d6e"
GRID = "#e5ebf0"
WARNING = "#ad4a16"
CURVE_WIDTHS = (256, 512)
CURVE_START = 11
LATE_SPIKE = (256, "synth30")


@dataclass
class SelectedCondition:
    rate: float
    runs: dict[int, dict[int, dict]]


def read_epoch_metrics(run, selected):
    epochs = {}
    path = run / "metrics.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        epoch = row["epoch"]
        previous = epochs.setdefault(epoch, row)
        # The archived width-320 DFM 30% log repeats some epochs with different timings.
        if any(previous[key] != row[key] for key in ("train_loss", "real_dev_loss")):
            raise ValueError(f"Conflicting losses for epoch {epoch} in {path}")
    if not epochs or sorted(epochs) != list(range(1, len(epochs) + 1)):
        raise ValueError(f"Expected consecutive epoch metrics in {path}")

    epochs = dict(sorted(epochs.items()))
    best = min(epochs.values(), key=lambda row: row["real_dev_loss"])
    if best["epoch"] != selected["selected_epoch"] or not math.isclose(
        best["real_dev_loss"], selected["real_dev_loss"]
    ):
        raise ValueError(
            f"Best development checkpoint differs from the recorded selection in {run}"
        )
    return epochs


def read_results():
    selection = json.loads((RESULTS / "lr_selection.json").read_text(encoding="utf-8"))
    widths = sorted(map(int, selection["widths"]))
    expected_seeds = 1 + len(selection["replication_seeds"])
    results = {}
    for width, condition in product(widths, CONDITIONS):
        entry = selection["widths"][str(width)]["conditions"][condition]
        rate = float(entry["selected_rate"])
        runs = {}
        for seed, selected in sorted(
            entry["seeds"].items(), key=lambda item: int(item[0])
        ):
            if selected["status"] != "finalized":
                continue
            run = RESULTS / f"width{width}" / condition / f"seed{seed}" / "pretrain"
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            if not math.isclose(config["training"]["learning_rate"], rate):
                raise ValueError(
                    f"Peak learning rate differs from the selection record in {run}"
                )
            runs[int(seed)] = read_epoch_metrics(run, selected)
        results[width, condition] = SelectedCondition(rate, runs)
    return widths, expected_seeds, results


def read_fixed_rate_results():
    results = {}
    for width, condition in product(FIXED_RATES, CONDITIONS):
        rate = FIXED_RATES[width]
        runs = {}
        folder = FIXED_RATE_RESULTS / f"width{width}" / condition
        for summary_path in sorted(folder.glob("seed*/pretrain/summary.json")):
            run = summary_path.parent
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            training = config["training"]
            if not math.isclose(training["learning_rate"], rate):
                raise ValueError(
                    f"Expected a fixed peak learning rate of {rate:g} in {run}"
                )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            runs[training["seed"]] = read_epoch_metrics(run, summary)
        results[width, condition] = SelectedCondition(rate, runs)
    return results


def convergence_epoch(losses):
    """Return the first epoch sustaining 95% of the loss improvement from epoch 1."""
    best = min(losses)
    threshold = best + 0.05 * (losses[0] - best)
    for epoch, loss in reversed(list(enumerate(losses, start=1))):
        if loss > threshold:
            return epoch + 1 if epoch < len(losses) else None
    return 1


def heading(figure, x, title, subtitle):
    figure.text(x, 0.96, title, va="top", fontsize=19, weight="bold", color=INK)
    figure.text(x, 0.894, subtitle, va="top", fontsize=10, color=MUTED)


def save(figure, filename):
    figure.savefig(OUTPUT / filename, dpi=210, facecolor="white")
    plt.close(figure)


def plot_heatmap(widths, results, expected_seeds, *, convergence):
    footer = "Brackets show the observed range across seeds."
    if convergence:
        title = "Pretraining convergence at fixed learning rates"
        subtitle = "First epoch that sustains 95% of the improvement from epoch 1 to each run’s best dev loss"
        color_label, cmap, filename = (
            "Median epoch",
            "Purples_r",
            "convergence_speed.png",
        )
        format_value, summarize = "g", median
        columns = [f"{width}\n{1000 * FIXED_RATES[width]:g} × 10⁻³" for width in widths]
        x_label = "Model width and peak learning rate"
    else:
        title = "Minimum pretraining dev loss"
        subtitle = (
            "Mean of each seed’s lowest loss on the shared real-text development set"
        )
        color_label, cmap, filename = (
            "Mean minimum loss",
            "Blues_r",
            "minimum_dev_loss.png",
        )
        format_value, summarize = ".3f", mean
        columns = widths
        x_label = "Model width"

    values = np.full((len(CONDITIONS), len(widths)), np.nan)
    annotations = {}
    for row, condition in enumerate(CONDITIONS):
        for column, width in enumerate(widths):
            runs = results[width, condition].runs
            losses = [
                [point["real_dev_loss"] for point in run.values()]
                for run in runs.values()
            ]
            measures = [
                convergence_epoch(series) if convergence else min(series)
                for series in losses
            ]
            observed = [value for value in measures if value is not None]
            incomplete = len(observed) < len(runs)
            detail = ""
            if not runs:
                detail = "No run at this rate" if convergence else "No run"
            elif incomplete:
                detail = f"{len(observed)}/{len(runs)} reached"
            elif len(runs) < expected_seeds:
                detail = "1 seed" if len(runs) == 1 else f"{len(runs)} seeds"

            label = "—"
            if observed:
                values[row, column] = summarize(observed)
                label = format(values[row, column], format_value)
                if len(observed) > 1:
                    spread = f"[{min(observed):{format_value}}–{max(observed):{format_value}}]"
                    detail = f"{spread}\n{detail}" if detail else spread
            annotations[row, column] = (label, detail, incomplete)

    figure, axis = plt.subplots(figsize=(9.3, 5.35))
    figure.subplots_adjust(
        left=0.235, right=0.885, bottom=0.20 if convergence else 0.17, top=0.83
    )
    heading(figure, 0.057, title, subtitle)
    colors = plt.get_cmap(cmap).with_extremes(bad="#edf0f2")
    heatmap = axis.pcolormesh(values, cmap=colors, edgecolors="white", linewidth=2.0)
    axis.invert_yaxis()
    axis.set_xticks(np.arange(len(widths)) + 0.5, columns)
    axis.set_yticks(
        np.arange(len(CONDITIONS)) + 0.5, [label for label, _ in CONDITIONS.values()]
    )
    axis.set_xlabel(x_label, color=INK, labelpad=8)
    for (row, column), (label, detail, incomplete) in annotations.items():
        value = values[row, column]
        color = heatmap.cmap(heatmap.norm(value))
        foreground = (
            "white"
            if np.isfinite(value) and np.dot(color[:3], [0.213, 0.715, 0.072]) < 0.55
            else INK
        )
        axis.text(
            column + 0.5,
            row + (0.40 if detail else 0.5),
            label,
            ha="center",
            va="center",
            color=foreground,
            weight="bold",
            fontsize=13,
        )
        if detail:
            axis.text(
                column + 0.5,
                row + 0.69,
                detail,
                ha="center",
                va="center",
                color=foreground,
                fontsize=8.5,
            )
        if incomplete:
            axis.add_patch(
                Rectangle(
                    (column + 0.035, row + 0.06),
                    0.93,
                    0.88,
                    fill=False,
                    edgecolor=WARNING,
                    linewidth=1.5,
                )
            )

    bar = figure.colorbar(heatmap, ax=axis, pad=0.025, fraction=0.04, aspect=25)
    bar.set_label(color_label, color=INK, labelpad=8)
    bar.ax.tick_params(length=0, colors=MUTED)
    bar.outline.set_visible(False)
    axis.tick_params(length=0, pad=8, colors=MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)
    if any(incomplete for _, _, incomplete in annotations.values()):
        footer += " Outlined cells include runs that missed the sustained threshold."
    figure.text(0.057, 0.038, footer, color=MUTED, fontsize=9)
    save(figure, filename)


def style_axis(axis):
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=5, colors=MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot_seed_mean(axis, runs, metric, epochs, color):
    def active_seeds(epoch):
        return tuple(seed for seed, run in runs.items() if epoch in run)

    for seeds, cohort_epochs in groupby(epochs, key=active_seeds):
        if not seeds:
            continue
        x = list(cohort_epochs)
        losses = np.array(
            [[runs[seed][epoch][metric] for epoch in x] for seed in seeds]
        )
        if len(seeds) > 1:
            lower, upper = losses.min(axis=0), losses.max(axis=0)
            if len(x) == 1:
                axis.vlines(x, lower, upper, color=color, alpha=0.35, linewidth=3)
            else:
                axis.fill_between(x, lower, upper, color=color, alpha=0.15, linewidth=0)
        axis.plot(
            x,
            losses.mean(axis=0),
            color=color,
            marker="o",
            markersize=3.2,
            linestyle="-" if len(seeds) == len(runs) else "--",
            linewidth=1.65,
        )


def plot_curves(results):
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(12.7, 7.55),
        sharex=True,
        gridspec_kw={"width_ratios": (1, 1, 0.81)},
    )
    figure.subplots_adjust(
        left=0.085, right=0.97, bottom=0.14, top=0.755, wspace=0.25, hspace=0.34
    )
    heading(
        figure,
        0.085,
        "Pretraining loss after epoch 10",
        "The first two columns show seed means on a zoomed scale. The right column shows the late spikes at full scale.",
    )
    figure.legend(
        handles=[
            Line2D([], [], color=color, marker="o", markersize=4, label=label)
            for label, color in CONDITIONS.values()
        ],
        loc="upper left",
        bbox_to_anchor=(0.08, 0.86),
        ncol=5,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
        columnspacing=1.9,
    )

    spike_runs = results[LATE_SPIKE].runs
    epochs = range(
        CURVE_START,
        max(
            max(run)
            for (width, _), result in results.items()
            if width in CURVE_WIDTHS
            for run in result.runs.values()
        )
        + 1,
    )
    for column, title in enumerate(
        ("Width 256", "Width 512", "Width 256 · DFM 30% by seed")
    ):
        axes[0, column].set_title(
            title, loc="left", color=INK, weight="bold", fontsize=11, pad=9
        )

    for row, (metric, label) in enumerate(
        (("real_dev_loss", "Real-text dev loss"), ("train_loss", "Training loss"))
    ):
        comparison_axes = axes[row, :2]
        focus_losses = [
            point[metric]
            for key, result in results.items()
            if key[0] in CURVE_WIDTHS and key != LATE_SPIKE
            for run in result.runs.values()
            for epoch, point in run.items()
            if epoch in epochs
        ]
        lower, upper = min(focus_losses), max(focus_losses)
        padding = 0.06 * (upper - lower)
        for width, axis in zip(CURVE_WIDTHS, comparison_axes):
            for condition, (_, color) in CONDITIONS.items():
                plot_seed_mean(
                    axis,
                    results[width, condition].runs,
                    metric,
                    epochs,
                    color,
                )
            axis.set_ylim(lower - padding, upper + padding)
        comparison_axes[0].set_ylabel(label, color=INK, labelpad=8)

        full_axis = axes[row, 2]
        spike_color = CONDITIONS[LATE_SPIKE[1]][1]
        for (seed, run), linestyle in zip(spike_runs.items(), ("-", "--", ":")):
            x = [epoch for epoch in run if epoch in epochs]
            full_axis.plot(
                x,
                [run[epoch][metric] for epoch in x],
                color=spike_color,
                linestyle=linestyle,
                marker="o",
                markersize=3.2,
                lw=1.65,
                label=str(seed),
            )
        if row == 0:
            full_axis.legend(
                title="Seed",
                loc="upper left",
                fontsize=8,
                title_fontsize=8,
                frameon=False,
                labelcolor=INK,
            )

    for axis in axes.flat:
        style_axis(axis)
        axis.set_xlim(epochs.start - 0.25, epochs[-1] + 0.25)
        axis.set_xticks([*epochs[:-2:2], epochs[-1]])
    for axis in axes[-1]:
        axis.set_xlabel("Epoch", color=INK, labelpad=7)
    figure.text(
        0.085,
        0.047,
        "Shading shows the seed range. Dashed comparison segments follow early stopping in one or more seeds.",
        color=MUTED,
        fontsize=9,
    )
    save(figure, "loss_curves_width256_512.png")


def plot_selected_rates(widths, results):
    figure, axis = plt.subplots(figsize=(8.35, 5.4))
    figure.subplots_adjust(left=0.115, right=0.96, bottom=0.17, top=0.84)
    heading(
        figure,
        0.115,
        "Selected pretraining learning rates",
        "Peak learning rate by model width and data type, selected on seed 11",
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    tied_points = defaultdict(list)
    styles = ("-", "--", "-.", ":", (0, (5, 2, 1, 2, 1, 2)))
    for (condition, (label, color)), linestyle in zip(CONDITIONS.items(), styles):
        rates = [1000 * results[width, condition].rate for width in widths]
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
    axis.set_yticks((1, 1.5, 2, 3, 4, 5), ("1", "1.5", "2", "3", "4", "5"))
    axis.set_xlim(min(widths) * 0.94, max(widths) * 1.07)
    axis.set_ylim(0.95, 5.05)
    axis.minorticks_off()
    axis.set_xlabel("Model width (log scale)", color=INK, labelpad=8)
    axis.set_ylabel("Peak learning rate (×10⁻³, log scale)", color=INK, labelpad=9)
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


def plot_fixed_rate_seed_curves(results):
    conditions = ("real", "synth30", "random15")
    seed_styles = {11: ("-", "o"), 22: ("--", "s"), 33: (":", "^")}
    figure, axes = plt.subplots(2, 2, figsize=(12.1, 8.0), sharex=True, sharey=True)
    figure.subplots_adjust(
        left=0.09, right=0.97, bottom=0.09, top=0.78, hspace=0.28, wspace=0.15
    )
    heading(
        figure,
        0.09,
        "Pretraining dev loss by width and seed",
        "One peak learning rate per width. Insets magnify epochs 11–20.",
    )
    figure.legend(
        handles=[
            Line2D([], [], color=CONDITIONS[c][1], label=CONDITIONS[c][0])
            for c in conditions
        ],
        loc="upper left",
        bbox_to_anchor=(0.084, 0.856),
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
        columnspacing=1.55,
    )
    figure.legend(
        handles=[
            Line2D(
                [],
                [],
                color=MUTED,
                linestyle=style,
                marker=marker,
                markersize=4,
                markerfacecolor="white",
                label=f"Seed {seed}",
            )
            for seed, (style, marker) in seed_styles.items()
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.856),
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
        columnspacing=1.55,
    )

    late_losses = [
        point["real_dev_loss"]
        for width, condition in product(FIXED_RATES, conditions)
        for run in results[width, condition].runs.values()
        for epoch, point in run.items()
        if epoch >= CURVE_START
    ]
    zoom_min, zoom_max = min(late_losses) - 0.008, max(late_losses) + 0.008
    for axis, (width, rate) in zip(axes.flat, FIXED_RATES.items()):
        axis.set_title(
            f"Width {width}  ·  Peak LR {rate:g}",
            loc="left",
            color=INK,
            weight="bold",
            fontsize=11,
            pad=7,
        )
        zoom = axis.inset_axes((0.45, 0.43, 0.53, 0.53))
        for condition in conditions:
            color = CONDITIONS[condition][1]
            for offset, (seed, (linestyle, marker)) in enumerate(seed_styles.items()):
                run = results[width, condition].runs[seed]
                epochs = list(run)
                dev_loss = [point["real_dev_loss"] for point in run.values()]
                for panel in (axis, zoom):
                    panel.plot(
                        epochs,
                        dev_loss,
                        color=color,
                        linestyle=linestyle,
                        marker=marker,
                        markevery=(offset, 4),
                        markerfacecolor="white",
                        markersize=3.8,
                        markeredgewidth=0.9,
                        linewidth=1.45,
                    )

        style_axis(axis)
        axis.set_xlim(0.7, 20.3)
        axis.set_xticks((1, 5, 10, 15, 20))
        axis.tick_params(labelbottom=True)

        style_axis(zoom)
        zoom.set_xlim(10.75, 20.25)
        zoom.set_ylim(zoom_min, zoom_max)
        zoom.set_xticks((11, 15, 20))
        zoom.yaxis.set_major_locator(MaxNLocator(3))
        zoom.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        zoom.tick_params(labelsize=7, pad=3)
        for spine in zoom.spines.values():
            spine.set_visible(True)
            spine.set_color(GRID)

    figure.supylabel("Real-text dev loss", x=0.024, y=0.43, color=INK)
    figure.supxlabel("Epoch", x=0.53, y=0.025, color=INK)
    save(figure, "fixed_rate_dev_loss_by_seed.png")


def main():
    widths, expected_seeds, results = read_results()
    fixed_rate_results = read_fixed_rate_results()
    OUTPUT.mkdir(exist_ok=True)
    plot_heatmap(widths, results, expected_seeds, convergence=False)
    plot_curves(results)
    plot_selected_rates(widths, results)
    plot_heatmap(
        list(FIXED_RATES), fixed_rate_results, expected_seeds, convergence=True
    )
    plot_fixed_rate_seed_curves(fixed_rate_results)


if __name__ == "__main__":
    main()
