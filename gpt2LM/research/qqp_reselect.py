"""Rerun the v2 QQP fine-tunes with epochs selected by development balanced accuracy.

The v2 runs selected epochs by class-balanced development loss, which can favor underconfident
epoch-1 checkpoints. Each rerun copies its v2 run's recorded training settings and changes only
the selection metric, so the two result sets differ in checkpoint selection alone.

    python -m gpt2LM.research.qqp_reselect run                  # all 60 runs, skipping finished ones
    python -m gpt2LM.research.qqp_reselect run --only width512  # runs whose path contains the text
    python -m gpt2LM.research.qqp_reselect summarize            # compare with v2 and write summary.json
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "gpt2LM" / "results_v2"
OUTPUT = ROOT / "gpt2LM" / "results_v2_reselect"
MANIFEST = V2 / "weights_manifest.json"
SELECTION_METRIC = "balanced_accuracy"
CONDITIONS = ("real", "random15", "synth30", "synth50", "synth70")


def v2_runs():
    runs = json.loads((V2 / "qqp_results.json").read_text(encoding="utf-8"))["runs"]
    return sorted(runs.values(), key=lambda run: (run["width"], CONDITIONS.index(run["condition"]), run["seed"]))


def output_dir(run):
    return OUTPUT / f"width{run['width']}" / run["condition"] / f"seed{run['seed']}" / "qqp"


def command(run):
    config = json.loads((ROOT / run["path"] / "config.json").read_text(encoding="utf-8"))
    training = config["training"]
    return [
        sys.executable, "-m", "gpt2LM.qqp",
        "--model", config["base_model"],
        "--output-dir", str(output_dir(run).relative_to(ROOT)),
        "--seed", str(training["seed"]),
        "--batch-size", str(training["batch_size"]),
        "--learning-rate", repr(training["learning_rate"]),
        "--weight-decay", repr(training["weight_decay"]),
        "--lr-schedule", training["lr_schedule"],
        "--warmup-updates", str(training["warmup_updates"]),
        "--max-epochs", str(training["max_epochs"]),
        "--early-stopping-patience", str(training["early_stopping_patience"]),
        "--selection-metric", SELECTION_METRIC,
    ], config["base_model"]


def run_all(only, dry_run):
    runs = [run for run in v2_runs() if only is None or only in run["path"]]
    for index, run in enumerate(runs, start=1):
        name = run["path"].removeprefix("gpt2LM/results_v2/")
        if output_dir(run).exists():
            print(f"[{index}/{len(runs)}] {name}: already finished", flush=True)
            continue
        argv, base_model = command(run)
        weights = Path(base_model) / "model.safetensors"
        print(f"[{index}/{len(runs)}] {name}: {' '.join(argv[1:])}", flush=True)
        if dry_run:
            continue
        if not (ROOT / weights).is_file():
            subprocess.run([sys.executable, "fetch_weights.py", "--manifest", str(MANIFEST.relative_to(ROOT)),
                            weights.as_posix()], cwd=ROOT, check=True)
        subprocess.run(argv, cwd=ROOT, check=True)


def summarize():
    cells, runs = {}, []
    for run in v2_runs():
        new = output_dir(run) / "summary.json"
        if not new.is_file():
            continue
        old = json.loads((ROOT / run["path"] / "summary.json").read_text(encoding="utf-8"))
        new = json.loads(new.read_text(encoding="utf-8"))
        row = {
            "width": run["width"], "condition": run["condition"], "seed": run["seed"],
            "v2_epoch": old["selected_epoch"], "epoch": new["selected_epoch"],
            "v2_test": {key: old["test"][key] for key in ("balanced_accuracy", "f1")},
            "test": {key: new["test"][key] for key in ("balanced_accuracy", "f1")},
        }
        runs.append(row)
        cells.setdefault((run["width"], run["condition"]), []).append(row)

    table = []
    print("| width | condition | seeds | v2 balanced acc. | reselected balanced acc. | v2 F1 | reselected F1 | epochs (v2 -> new) |")
    print("|---|---|---|---|---|---|---|---|")
    for (width, condition), rows in cells.items():
        mean = lambda key, metric: 100 * statistics.mean(row[key][metric] for row in rows)
        cell = {
            "width": width, "condition": condition, "seeds": [row["seed"] for row in rows],
            "v2_balanced_accuracy": mean("v2_test", "balanced_accuracy"),
            "balanced_accuracy": mean("test", "balanced_accuracy"),
            "v2_f1": mean("v2_test", "f1"), "f1": mean("test", "f1"),
        }
        table.append(cell)
        epochs = " ".join(f"{row['v2_epoch']}->{row['epoch']}" for row in rows)
        print(f"| {width} | {condition} | {len(rows)} | {cell['v2_balanced_accuracy']:.2f} | "
              f"{cell['balanced_accuracy']:.2f} | {cell['v2_f1']:.2f} | {cell['f1']:.2f} | {epochs} |")

    # Runs that keep their v2 epoch show how closely the reruns reproduce v2.
    same = [100 * (row["test"]["balanced_accuracy"] - row["v2_test"]["balanced_accuracy"])
            for row in runs if row["epoch"] == row["v2_epoch"]]
    if same:
        print(f"\nSame-epoch reruns: {len(same)}, mean test balanced-accuracy change {statistics.mean(same):+.2f}, "
              f"largest {max(same, key=abs):+.2f} points.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps({
        "selection_metric": SELECTION_METRIC, "source": "gpt2LM/results_v2/qqp_results.json",
        "cells": table, "runs": runs,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\n{len(runs)} of 60 runs summarized in {(OUTPUT / 'summary.json').relative_to(ROOT)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Fine-tune every unfinished run.")
    run.add_argument("--only", help="Only run v2 paths that contain this text, such as width512.")
    run.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
    commands.add_parser("summarize", help="Compare finished reruns with v2.")
    args = parser.parse_args()
    if args.command == "run":
        run_all(args.only, args.dry_run)
    else:
        summarize()


if __name__ == "__main__":
    main()
