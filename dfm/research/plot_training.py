"""Plot DFM training and checkpoint selection from saved epoch metrics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


RESEARCH = Path(__file__).resolve().parent
STUDY = RESEARCH / "learning_rates"
RELEASED = RESEARCH.parent / "results"
INK = "#172c41"
MUTED = "#4b5d6e"
GRID = "#e5ebf0"
COLORS = ("#275b9c", "#00806e", "#b25421", "#8052a1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dev_loss(axis, records, **kwargs):
    return axis.plot(
        [row["epoch"] for row in records],
        [row["masked_dev_loss"] for row in records],
        **kwargs,
    )[0]


def style_axis(axis):
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=5, colors=MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)


def main():
    provenance = read_json(STUDY / "provenance.json")
    trials = []
    for name, trial in provenance["runs"].items():
        path = (STUDY / trial.get("run_directory", f"runs/{name}")).resolve()
        config = read_json(path / "config.json")
        records = [
            json.loads(line)
            for line in (path / "metrics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        trials.append((config["training"]["learning_rate"], path, config, records))
    trials.sort(key=lambda trial: trial[0])
    _, _, released_config, released_records = next(
        trial for trial in trials if trial[1] == RELEASED
    )
    best = read_json(RELEASED / "summary.json")
    rescore = provenance["historical_variable_mask_dev"]

    figure, (training, selection) = plt.subplots(1, 2, figsize=(12.0, 5.8))
    figure.subplots_adjust(left=0.085, right=0.966, bottom=0.19, top=0.705, wspace=0.23)
    figure.text(
        0.085,
        0.958,
        "DFM training and checkpoint selection",
        color=INK,
        fontsize=19,
        weight="bold",
        va="top",
    )
    figure.text(
        0.085,
        0.89,
        f"Width {released_config['model']['width']} · seed {released_config['training']['seed']} · variable-mask development evaluation",
        color=MUTED,
        fontsize=10,
        va="top",
    )

    training.set_title(
        "Released checkpoint", loc="left", color=INK, weight="bold", pad=10
    )
    training.plot(
        [row["epoch"] for row in released_records],
        [row["train_loss"] for row in released_records],
        color=MUTED,
        linewidth=1.9,
        linestyle="--",
        label="Training loss",
    )
    dev_loss(
        training, released_records, color=COLORS[0], lw=2.0, label="Masked dev loss"
    )
    training.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK)
    point = best["selected_epoch"], best["masked_dev_loss"]
    training.scatter(*point, color=COLORS[0], edgecolor="white", s=49, zorder=3)
    training.annotate(
        f"Epoch {point[0]} selected\nDev loss {point[1]:.5f}",
        point,
        xytext=(-10, 28),
        textcoords="offset points",
        ha="right",
        color=COLORS[0],
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": COLORS[0], "lw": 0.8},
    )
    training.set_ylabel("Masked cross-entropy", color=INK, labelpad=7)

    selection.set_title(
        "Cosine training recipes", loc="left", color=INK, weight="bold", pad=10
    )
    zoom = selection.inset_axes((0.46, 0.43, 0.53, 0.54))
    handles = []
    for (rate, _, config, records), color in zip(trials, COLORS, strict=True):
        cap = config["training"]["max_grad_norm"]
        label = f"{rate * 10_000:g} × 10⁻⁴ · clip {cap:g}"
        handles.append(dev_loss(selection, records, color=color, lw=1.85, label=label))
        if len(records) >= 16:
            dev_loss(zoom, records, color=color, lw=1.4, marker="o", markersize=2.9)
    selection.set_ylabel("Masked dev loss", color=INK, labelpad=7)
    figure.legend(
        handles=handles,
        title="Peak learning rate and clipping cap",
        loc="upper center",
        bbox_to_anchor=(0.525, 0.855),
        ncol=4,
        fontsize=8.5,
        title_fontsize=8.5,
        frameon=False,
        labelcolor=INK,
        columnspacing=1.6,
    )

    zoom.scatter(*point, s=30, edgecolor="white", color=COLORS[0], zorder=4)
    zoom.scatter(
        point[0],
        rescore["masked_dev_loss"],
        marker="D",
        s=23,
        edgecolor=INK,
        facecolor="white",
        zorder=5,
        label="Constant LR rescore",
    )
    zoom.legend(loc="upper right", fontsize=7, frameon=False, labelcolor=INK)
    style_axis(zoom)
    zoom.set_xlim(15.8, 20.2)
    zoom.set_ylim(4.145, 4.225)
    zoom.set_xticks((16, 17, 18, 19, 20))
    zoom.set_yticks((4.15, 4.18, 4.21))
    zoom.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    zoom.tick_params(labelsize=7, pad=3)
    for spine in zoom.spines.values():
        spine.set_visible(True)
        spine.set_color(GRID)

    for axis in (training, selection):
        style_axis(axis)
        axis.set_xlim(0.7, 20.3)
        axis.set_xticks((1, 5, 10, 15, 20))
        axis.set_xlabel("Epoch", color=INK, labelpad=7)

    figure.text(
        0.085,
        0.046,
        "The constant-rate checkpoint was rescored using the same development masks as epoch 19.",
        color=MUTED,
        fontsize=9,
    )
    figure.savefig(
        RESEARCH / "training_and_checkpoint_selection.png", dpi=200, facecolor="white"
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
