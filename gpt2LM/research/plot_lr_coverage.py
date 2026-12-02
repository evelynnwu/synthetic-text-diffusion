"""Plot the seed-11 pretraining LR sweeps and the width-512 development curves."""

from dataclasses import dataclass
import json
from pathlib import Path

from matplotlib import patheffects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
WIDTHS = (256, 320, 384, 512)
CONDITIONS = {
    "real": ("Real only", 0.00075),
    "random15": ("Random replacement (15%)", 0.0008),
    "synth30": ("Synthetic mix (30%)", 0.0018),
    "synth50": ("Synthetic mix (50%)", 0.00143),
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
FIT = "#6c879c"
GUIDE_COLORS = {256: "#865675", 320: "#258274", 384: "#a37127"}
RESEARCH = Path(__file__).resolve().parent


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
    narrowest, widest = min(WIDTHS), max(WIDTHS)
    label_outline = [patheffects.withStroke(linewidth=2.5, foreground="white")]
    label_offset = (8, 5)
    figure, axes = plt.subplots(2, 3, figsize=(13.4, 7.2), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.075, right=0.97, bottom=0.10, top=0.82, wspace=0.26, hspace=0.38)
    figure.text(0.075, 0.942, "Best pretraining learning rate by model width",
                color=INK, fontsize=21, weight="bold")
    figure.text(0.075, 0.891, "Seed 11  •  ranked by lowest real-text development loss",
                color=BASELINE, fontsize=11)
    figure.supylabel("Peak learning rate (×10⁻³, log scale)", x=0.023, color=INK, fontsize=11)

    for axis, (condition, (title, candidate)) in zip(axes.flat, CONDITIONS.items()):
        axis.set_title(title, loc="left", color=INK, fontsize=11, weight="bold", pad=9)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(narrowest * 0.94, widest * 1.09)
        axis.set_ylim(0.43, 7.6)
        axis.set_xticks(WIDTHS, labels=[str(width) for width in WIDTHS])
        axis.set_yticks((0.5, 1, 2, 3, 4, 6), labels=("0.5", "1", "2", "3", "4", "6"))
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
        sweep_widths = WIDTHS[:-1]
        log_widths = np.log(sweep_widths)
        log_rates = np.log(sweep_winners)
        trend = np.polyfit(log_widths, log_rates, deg=1)
        fit_widths = np.array([narrowest, widest])
        fit_rates = np.exp(np.polyval(trend, np.log(fit_widths)))
        axis.plot(fit_widths, fit_rates, color=FIT, linestyle="--",
                  lw=1.1, zorder=2)
        axis.plot(sweep_widths, sweep_winners, color=INK, marker="o", lw=1.8, zorder=4)
        for width, peak in zip(sweep_widths, sweep_winners):
            axis.plot(fit_widths, peak * width / fit_widths, color=GUIDE_COLORS[width],
                      linestyle=":", lw=1.5, zorder=2.5)
            axis.annotate(f"{peak:.4g}", (width, peak), xytext=label_offset,
                          textcoords="offset points", ha="left", color=INK, fontsize=9,
                          path_effects=label_outline)

        baseline_path = PACKAGE / f"results/width512/{condition}/seed11/pretrain/summary.json"
        baseline = next((run for run in trials if run.summary == baseline_path), None)
        width512 = [run for run in trials if run.width == widest and run.condition == condition]
        measured = next((run for run in width512 if run.rate == candidate), None)
        if width512:
            winner = min(width512, key=lambda run: run.dev_loss)
            axis.plot((sweep_widths[-1], widest), (sweep_winners[-1], winner.rate * 1000),
                      color=INK, lw=1.8, zorder=3)
            axis.scatter(widest, winner.rate * 1000, s=98, facecolors="none", edgecolors=INK,
                         linewidths=1.4, zorder=5)
        if baseline is not None:
            axis.scatter(widest, baseline.rate * 1000, marker="s", facecolors="white",
                         edgecolors=BASELINE, s=36, linewidths=1.5, zorder=4)
        else:
            axis.annotate("v1 missing", (widest, 1.1), xytext=(0, -4), textcoords="offset points",
                          ha="center", va="top", color=BASELINE, fontsize=9)
        axis.scatter(widest, candidate * 1000, marker="D", facecolors=CANDIDATE if measured else "white",
                     edgecolors=CANDIDATE, s=32, zorder=5)
        axis.annotate(f"{candidate * 1000:g}", (widest, candidate * 1000), xytext=label_offset,
                      textcoords="offset points", ha="left", color=CANDIDATE,
                      fontsize=9, weight="bold", path_effects=label_outline)

    legend = axes[1, 2]
    legend.set_axis_off()
    legend.legend(handles=[
        Line2D([], [], color=INK, marker="o", label="Best completed rate"),
        Line2D([], [], color=TRIAL, marker="o", linestyle="none", label="Other completed rates"),
        Line2D([], [], color=FIT, linestyle="--", label="Log–log fit to sweep winners"),
        *(Line2D([], [], color=color, linestyle=":", lw=1.5, label=f"Slope −1 through width {width}")
          for width, color in GUIDE_COLORS.items()),
        Line2D([], [], color=BASELINE, marker="s", markerfacecolor="white",
               linestyle="none", label="Width-512 v1 baseline (1.1)"),
        Line2D([], [], color=CANDIDATE, marker="D", linestyle="none", label="Width-512 LR trial"),
        Line2D([], [], color=INK, marker="o", markerfacecolor="none", linestyle="none",
               markersize=9, label="Selected width-512 rate"),
    ], loc="center left", frameon=False, labelcolor=INK, fontsize=10, labelspacing=1.2)
    figure.supxlabel("Model width (log scale)", y=0.035, color=INK, fontsize=11)
    output = RESEARCH / "width_lr_coverage.png"
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)
    print(output)


def plot_width512_development():
    index_dir = RESEARCH / "learning_rates_v2"
    index = json.loads((index_dir / "runs.json").read_text(encoding="utf-8"))
    width = index["widths"].get("512")
    if width is None:
        return

    figure, axes = plt.subplots(2, 3, figsize=(13.0, 7.2), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.082, right=0.97, bottom=0.11, top=0.82, wspace=0.16, hspace=0.40)
    figure.text(0.082, 0.942, "Width-512 pretraining learning-rate trials",
                color=INK, fontsize=21, weight="bold")
    figure.text(0.082, 0.891, "Real-text development loss by epoch  •  markers show each run’s best checkpoint",
                color=BASELINE, fontsize=11)
    figure.supylabel("Development loss", x=0.027, color=INK, fontsize=11)
    figure.supxlabel("Epoch", y=0.038, color=INK, fontsize=11)

    def plot_run(axis, run, color, linestyle):
        records = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        best = min(records, key=lambda record: record["real_dev_loss"])
        axis.plot([r["epoch"] for r in records], [r["real_dev_loss"] for r in records],
                  color=color, linestyle=linestyle, linewidth=1.8)
        axis.scatter(best["epoch"], best["real_dev_loss"], s=23, color=color, zorder=3)
        return best["real_dev_loss"]

    for axis, (condition, (title, _)) in zip(axes.flat, CONDITIONS.items()):
        entry = width["conditions"][condition]
        candidate = entry["trials"][0]
        axis.set_title(title, loc="left", color=INK, fontsize=11, weight="bold", pad=10)
        if entry["baseline"]:
            baseline = plot_run(axis, index_dir / entry["baseline"], BASELINE, "--")
        trial = plot_run(axis, index_dir / candidate["run"], CANDIDATE, "-")
        if entry["baseline"]:
            note = f"Trial LR {float(candidate['peak_lr']):g}  ·  Δ dev loss {trial - baseline:+.4f}"
        else:
            note = f"Peak LR {float(candidate['peak_lr']):g}  ·  Three seeds"
            for seed, color, linestyle in ((22, "#258274", "--"), (33, "#865675", ":")):
                run = PACKAGE / f"results_v2/width512/{condition}/seed{seed}/pretrain"
                if (run / "metrics.jsonl").is_file():
                    plot_run(axis, run, color, linestyle)
        axis.text(0.98, 0.93, note, transform=axis.transAxes, ha="right", va="top",
                  fontsize=9, color=INK)
        axis.set_xticks((1, 5, 10, 15, 20))
        axis.set_xlim(0.8, 20.5)
        axis.grid(axis="y", color="#e2eaf0", linewidth=0.8)
        axis.tick_params(labelcolor=BASELINE, length=0, labelbottom=True, labelleft=True)
        for spine in axis.spines.values():
            spine.set_visible(False)

    axes[1, 2].set_axis_off()
    axes[1, 2].legend(handles=[
        Line2D([], [], color=BASELINE, linestyle="--", label="Seed 11 · v1 LR 0.0011"),
        Line2D([], [], color=CANDIDATE, label="Seed 11 · trial LR"),
        Line2D([], [], color="#258274", linestyle="--", label="Seed 22 · synthetic 70%"),
        Line2D([], [], color="#865675", linestyle=":", label="Seed 33 · synthetic 70%"),
    ], loc="center left", frameon=False, labelcolor=INK, fontsize=11, labelspacing=1.2)

    output = RESEARCH / "width512_lr_curves.png"
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    plot(list(read_trials()))
    plot_width512_development()
