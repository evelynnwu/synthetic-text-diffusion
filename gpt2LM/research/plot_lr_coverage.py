"""Plot the completed seed-11 pretraining LR sweeps and next width-512 trials."""

from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


PACKAGE = Path(__file__).resolve().parents[1]
WIDTHS = (256, 320, 384, 512)
CONDITIONS = {
    "real": ("Real only", 0.0008),
    "random15": ("Random replacement (15%)", 0.0014),
    "synth30": ("Synthetic mix (30%)", 0.00175),
    "synth50": ("Synthetic mix (50%)", 0.0013),
    "synth70": ("Synthetic mix (70%)", 0.0020),
}
SOURCES = (
    "research/learning_rates/width*/summary.json",
    "research/learning_rates_v2/width*/*/lr-*/summary.json",
    "results/width*/*/seed11/pretrain/summary.json",
    "results_v2/width*/*/seed11/pretrain/summary.json",
)
INK = "#143852"
TRIAL = "#92a4b1"
BASELINE = "#596978"
CANDIDATE = "#aa4b14"


@dataclass(frozen=True)
class Trial:
    width: int
    condition: str
    rate: float
    dev_loss: float
    summary: Path


def read_trials():
    for pattern in SOURCES:
        for summary in sorted(PACKAGE.glob(pattern)):
            config = json.loads(summary.with_name("config.json").read_text(encoding="utf-8"))
            width = config["model"]["n_embd"]
            training = config["training"]
            if width not in WIDTHS or training["seed"] != 11 or training["max_grad_norm"] != 1:
                continue
            data = config["data"]
            condition = "random15" if data.get("random_replacement_rate") == 0.15 else "real"
            if "synthetic_percent" in data:
                condition = f"synth{data['synthetic_percent']}"
            result = json.loads(summary.read_text(encoding="utf-8"))
            yield Trial(width, condition, training["learning_rate"], result["real_dev_loss"], summary)


def plot(trials):
    figure, axes = plt.subplots(2, 3, figsize=(13.4, 7.2), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.075, right=0.97, bottom=0.10, top=0.82, wspace=0.26, hspace=0.38)
    figure.text(0.075, 0.942, "Best pretraining learning rate by model width",
                color=INK, fontsize=21, weight="bold")
    figure.text(0.075, 0.891, "Seed 11  •  ranked by lowest real-text development loss",
                color=BASELINE, fontsize=11)
    figure.supylabel("Peak learning rate (×10⁻³, log scale)", x=0.023, color=INK, fontsize=11)

    for axis, (condition, (title, candidate)) in zip(axes.flat, CONDITIONS.items()):
        axis.set_title(title, loc="left", color=INK, fontsize=11, weight="bold", pad=9)
        axis.set_yscale("log")
        axis.set_ylim(0.43, 7.6)
        axis.set_yticks((0.5, 1, 2, 3, 4, 6), labels=("0.5", "1", "2", "3", "4", "6"))
        axis.set_xlim(235, 542)
        axis.set_xticks(WIDTHS)
        axis.tick_params(axis="both", which="both", length=0, pad=6, labelcolor=BASELINE,
                         labelbottom=True, labelleft=True)
        axis.grid(axis="y", color="#e2eaf0", linewidth=0.8)
        axis.minorticks_off()
        for spine in axis.spines.values():
            spine.set_visible(False)

        sweep_winners = []
        for width in WIDTHS[:-1]:
            runs = [run for run in trials if run.width == width and run.condition == condition]
            winner = min(runs, key=lambda run: run.dev_loss)
            sweep_winners.append(winner.rate * 1000)
            tested = sorted({run.rate * 1000 for run in runs if run.rate != winner.rate})
            axis.scatter([width] * len(tested), tested, color=TRIAL, s=26, zorder=3)
        axis.plot(WIDTHS[:-1], sweep_winners, color=INK, marker="o", lw=1.8, zorder=4)
        for width, peak in zip(WIDTHS[:-1], sweep_winners):
            axis.annotate(f"{peak:.4g}", (width, peak), xytext=(8, 5),
                          textcoords="offset points", ha="left", color=INK, fontsize=9)

        baseline_path = PACKAGE / f"results/width512/{condition}/seed11/pretrain/summary.json"
        baseline = next((run for run in trials if run.summary == baseline_path), None)
        if baseline is not None:
            axis.scatter(512, baseline.rate * 1000, marker="s", facecolors="white",
                         edgecolors=BASELINE, s=54, linewidths=1.5, zorder=4)
        else:
            axis.annotate("v1 missing", (512, 1.1), xytext=(0, -4), textcoords="offset points",
                          ha="center", va="top", color=BASELINE, fontsize=9)
        axis.scatter(512, candidate * 1000, marker="D", color=CANDIDATE, s=44, zorder=5)
        offset, alignment = (-8, "top") if candidate < 0.0011 else (8, "bottom")
        axis.annotate(f"{candidate * 1000:g}", (512, candidate * 1000), xytext=(0, offset),
                      textcoords="offset points", ha="center", va=alignment, color=CANDIDATE,
                      fontsize=9, weight="bold")

    legend = axes[1, 2]
    legend.set_axis_off()
    legend.legend(handles=[
        Line2D([], [], color=INK, marker="o", label="Best completed rate"),
        Line2D([], [], color=TRIAL, marker="o", linestyle="none", label="Other completed rates"),
        Line2D([], [], color=BASELINE, marker="s", markerfacecolor="white",
               linestyle="none", label="Width-512 v1 baseline (1.1)"),
        Line2D([], [], color=CANDIDATE, marker="D", linestyle="none", label="Proposed width-512 trial"),
    ], loc="center left", frameon=False, labelcolor=INK, fontsize=10, labelspacing=1.2)
    figure.supxlabel("Model width", y=0.035, color=INK, fontsize=11)
    output = Path(__file__).with_name("width_lr_coverage.png")
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    plot(list(read_trials()))
