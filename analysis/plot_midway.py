"""Figures and tables for the Midway Executive Summary.

Real results come from the official BabyLM replication in ``replication/``.
Skeleton figures and tables for the main experiment are drawn empty.

    python analysis/plot_midway.py
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from replicate_babylm import EVAL_DATASET, EVAL_REVISION, QQP_DIR  # noqa: E402

PUBLISHED_F1 = 0.6167
WIDTHS = (256, 320, 384)
SEEDS = (11, 22, 33)
# Approximate parameter counts for the six-layer GPT-2 configs in gpt2LM/configs.
PARAMS = {256: "7M", 320: "10M", 384: "14M"}

# Categorical slots 1-2 of the default dataviz palette; ink and grid are neutral.
REAL = "#2a78d6"
MIXED = "#eb6834"
INK = "#3d3d3a"
MUTED = "#8a8980"
GRID = "#e6e5e0"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)
# One column of the two-column course template.
FIGSIZE = (3.3, 2.0)


def load_pretrain_losses(replication_dir):
    exported = replication_dir / "pretrain" / "metrics.jsonl"
    if exported.is_file():
        losses = [
            float(json.loads(line)["train_loss"])
            for line in exported.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not losses or not all(math.isfinite(loss) for loss in losses):
            raise ValueError(f"Missing or non-finite training losses in {exported}")
        return losses

    log_dir = replication_dir / "logging"
    paths = sorted(log_dir.glob("epoch_*_metrics.pth"), key=lambda p: int(p.stem.split("_")[1]))
    if not paths:
        raise FileNotFoundError(f"No {exported} or epoch_*_metrics.pth files in {log_dir}")
    import torch

    return [float(torch.load(path, map_location="cpu", weights_only=True)["loss"]) for path in paths]


def load_results(path):
    results = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(":")
        if value:
            results[key.strip()] = float(value)
    return results


def load_labels(revision):
    snapshot = snapshot_download(
        EVAL_DATASET,
        repo_type="dataset",
        revision=revision,
        allow_patterns=[(QQP_DIR / "qqp.valid.jsonl").as_posix()],
    )
    path = Path(snapshot) / QQP_DIR / "qqp.valid.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line)["label"] for line in f]


def load_predictions(path):
    rows = json.loads(path.read_text(encoding="utf-8"))["qqp"]["predictions"]
    preds = {}
    for row in rows:
        preds[int(row["id"].removeprefix("qqp_"))] = row["pred"]
    return [preds[i] for i in range(len(preds))]


def binary_metrics(labels, preds):
    if len(labels) != len(preds):
        raise ValueError(f"{len(labels)} labels but {len(preds)} predictions")
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, preds))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, preds))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, preds))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, preds))
    recall_pos = tp / (tp + fn)
    recall_neg = tn / (tn + fp)
    precision = tp / (tp + fp)
    mcc_denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / len(labels),
        "f1": 2 * precision * recall_pos / (precision + recall_pos),
        "mcc": (tp * tn - fp * fn) / mcc_denom,
        "recall_pos": recall_pos,
        "recall_neg": recall_neg,
        "balanced_accuracy": (recall_pos + recall_neg) / 2,
        "majority_accuracy": max(tp + fn, tn + fp) / len(labels),
    }


def check_against_scorer(metrics, results):
    for key in ("accuracy", "f1", "mcc"):
        if not math.isclose(metrics[key], results[key], abs_tol=1e-6):
            raise ValueError(
                f"Recomputed {key} {metrics[key]:.6f} does not match results.txt "
                f"{results[key]:.6f}; labels and predictions are misaligned"
            )


def plot_pretrain_loss(losses, out):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    epochs = range(1, len(losses) + 1)
    ax.plot(epochs, losses, color=REAL, linewidth=1.5, marker="o", markersize=3.5)
    ax.annotate(
        f"{losses[-1]:.2f}",
        (len(losses), losses[-1]),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        color=INK,
    )
    ax.set_xlabel("Epoch (10M words each)")
    ax.set_ylabel("Training loss (nats/token)")
    ax.set_xticks(list(epochs))
    fig.savefig(out)
    plt.close(fig)


def plot_confusion(m, out):
    cells = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    total = sum(map(sum, cells))
    fig, ax = plt.subplots(figsize=(2.4, 2.1))
    ax.grid(False)
    ax.imshow(cells, cmap="Blues", vmin=0, vmax=max(map(max, cells)) * 1.4)
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cells[i][j]:,}\n({cells[i][j] / total:.1%})",
                ha="center",
                va="center",
                color=INK,
            )
    ax.set_xticks([0, 1], ["Not para.", "Paraphrase"])
    ax.set_yticks([0, 1], ["Not para.", "Paraphrase"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(out)
    plt.close(fig)


def write_replication_table(results, m, out):
    pct = lambda x: f"{100 * x:.2f}"
    ours = [pct(results["f1"]), pct(results["accuracy"]), pct(results["mcc"])]
    ours.append(pct(m["balanced_accuracy"]) if m else "--")
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\setlength{\abovecaptionskip}{4pt}",
        r"\begin{adjustbox}{max width=\columnwidth}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & F1 & Acc. & MCC & Bal. acc. \\",
        r"\midrule",
        rf"Published & {pct(PUBLISHED_F1)} & -- & -- & -- \\",
        r"Reproduced (ours) & " + " & ".join(ours) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\caption{Official BabyLM 2026 Strict-Small GPT-2 baseline on the 20,215-pair "
        r"filtered QQP validation set. Scores are percentages.}",
        r"\label{tab:replication}",
        r"\end{table}",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_skeleton_curves(out):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for color, name in ((REAL, "Real-only"), (MIXED, "70/30 mixed")):
        ax.plot([], [], color=color, linewidth=1.5, label=f"{name}, train")
        ax.plot([], [], color=color, linewidth=1.5, linestyle="--", label=f"{name}, dev")
    ax.set_xlim(0, 20)
    ax.set_ylim(2, 6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Real-text loss (nats/token)")
    ax.legend(ncol=2, fontsize=6.5, loc="upper right")
    ax.text(10, 3.2, "Pending", ha="center", color=MUTED, fontsize=9)
    fig.savefig(out)
    plt.close(fig)


def plot_skeleton_gains(out):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.axhline(0, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(WIDTHS)), [str(w) for w in WIDTHS])
    ax.set_xlim(-0.5, len(WIDTHS) - 0.5)
    ax.set_ylim(-5, 5)
    ax.set_xlabel("LM hidden width")
    ax.set_ylabel(r"$\Delta$ balanced acc. (mixed $-$ real, pp)")
    ax.plot([], [], "o", color=MIXED, markersize=4, alpha=0.5, label="Per seed")
    ax.errorbar([], [], yerr=[], fmt="o", color=MIXED, markersize=5, label=r"Mean $\pm$ std")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.text(1, 2.5, "Pending", ha="center", color=MUTED, fontsize=9)
    fig.savefig(out)
    plt.close(fig)


def write_skeleton_table(out, header, caption, label, mixed_only=()):
    """Empty width x condition table; ``mixed_only`` columns hold paired values, so "--" for Real."""
    n = len(header)
    real_cells = ["--" if col in mixed_only else "" for col in header]
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\setlength{\abovecaptionskip}{4pt}",
        r"\begin{adjustbox}{max width=\columnwidth}",
        r"\begin{tabular}{ll" + "c" * n + "}",
        r"\toprule",
        r"Width & Data & " + " & ".join(header) + r" \\",
        r"\midrule",
    ]
    for i, width in enumerate(WIDTHS):
        lines.append(rf"\multirow{{2}}{{*}}{{{width} ({PARAMS[width]})}} & Real & " + " & ".join(real_cells) + r" \\")
        lines.append(r" & Mixed & " + " & ".join([""] * n) + r" \\")
        lines.append(r"\midrule" if i < len(WIDTHS) - 1 else r"\bottomrule")
    lines += [
        r"\end{tabular}",
        r"\end{adjustbox}",
        rf"\caption{{{caption} Mean $\pm$ std over seeds {', '.join(map(str, SEEDS))}.}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_skeleton_pretrain_table(out):
    write_skeleton_table(
        out,
        ["Epoch", "Train loss", "Dev loss", "Test loss"],
        "Real-text next-token loss (nats/token) of the selected pretraining checkpoint "
        "for real-only and 70/30 mixed LMs. Epoch is the checkpoint with the lowest "
        "development loss (early stopping, patience 3, at most 20 epochs).",
        "tab:pretrain",
    )


def write_skeleton_qqp_table(out):
    write_skeleton_table(
        out,
        ["Bal. acc.", "F1", r"$\Delta$ bal. acc."],
        "Held-out QQP results (percentages) after fine-tuning each selected LM. "
        r"$\Delta$ is the paired mixed minus real-only gain.",
        "tab:qqp",
        mixed_only=(r"$\Delta$ bal. acc.",),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replication", type=Path, default=ROOT / "replication")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--data-revision", default=EVAL_REVISION)
    parser.add_argument("--no-labels", action="store_true", help="Skip the gold-label download.")
    args = parser.parse_args()

    qqp_dir = args.replication / "qqp"
    if not (qqp_dir / "results.txt").is_file():
        qqp_dir = args.replication / "replication-qqp" / "main" / "finetune" / "qqp"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    losses = load_pretrain_losses(args.replication)
    plot_pretrain_loss(losses, args.out_dir / "replication_pretrain_loss.pdf")
    print(f"Pretraining loss: {losses[0]:.3f} -> {losses[-1]:.3f} over {len(losses)} epochs")

    results = load_results(qqp_dir / "results.txt")
    metrics = None
    if not args.no_labels:
        metrics = binary_metrics(load_labels(args.data_revision), load_predictions(qqp_dir / "predictions.json"))
        check_against_scorer(metrics, results)
        plot_confusion(metrics, args.out_dir / "replication_confusion.pdf")
        print(
            f"Balanced accuracy {metrics['balanced_accuracy']:.4f} "
            f"(recall: paraphrase {metrics['recall_pos']:.4f}, non-paraphrase {metrics['recall_neg']:.4f}; "
            f"majority-class accuracy {metrics['majority_accuracy']:.4f})"
        )
    write_replication_table(results, metrics, args.out_dir / "table_replication.tex")
    print(f"QQP F1 {100 * results['f1']:.2f} (published {100 * PUBLISHED_F1:.2f})")

    plot_skeleton_curves(args.out_dir / "skeleton_pretrain_curves.pdf")
    plot_skeleton_gains(args.out_dir / "skeleton_paired_gains.pdf")
    pretrain_table = args.out_dir / "table_pretrain.tex"
    if not pretrain_table.exists():
        write_skeleton_pretrain_table(pretrain_table)
    write_skeleton_qqp_table(args.out_dir / "table_qqp_skeleton.tex")
    print(f"Wrote figures and tables to {args.out_dir}")


if __name__ == "__main__":
    main()
