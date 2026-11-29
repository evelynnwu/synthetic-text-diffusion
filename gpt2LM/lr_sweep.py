"""Train real-only GPT-2 learning-rate candidates and compare development loss."""

import argparse
import json
import math
import subprocess
import sys
from decimal import Decimal
from pathlib import Path


DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "data" / "gpt2_lr"


def train_candidate(args, rate):
    output = args.output_root / f"width{args.width}_seed{args.seed}_lr{rate}_cosine"
    if output.exists():
        print(f"Skipping existing directory {output}", flush=True)
        return
    command = [
        sys.executable, "-m", "gpt2LM.train",
        "--width", str(args.width), "--seed", str(args.seed), "--max-epochs", str(args.epochs),
        "--learning-rate", rate, "--lr-schedule", "cosine",
        "--min-learning-rate", str(Decimal(rate) * Decimal(str(args.min_ratio))),
        "--warmup-updates", str(args.warmup_updates), "--max-grad-norm", str(args.max_grad_norm),
        "--bf16" if args.bf16 else "--no-bf16", "--output-dir", str(output),
    ]
    print(f"Training at peak LR {rate}", flush=True)
    result = subprocess.run(command)
    if result.returncode:
        print(f"Run failed with exit code {result.returncode} in {output}", flush=True)


def summarize(args):
    prefix = f"width{args.width}_seed{args.seed}_lr"
    rows = []
    for run in args.output_root.glob(f"{prefix}*_cosine"):
        metrics_path = run / "metrics.jsonl"
        if not metrics_path.is_file():
            continue
        metrics = [
            json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not metrics:
            continue
        peak = run.name.removeprefix(prefix).removesuffix("_cosine")
        best = min(metrics, key=lambda row: row["real_dev_loss"])
        status = "complete" if (run / "summary.json").is_file() else "incomplete"
        rows.append((float(peak), status, metrics[-1]["epoch"], best["epoch"], best["real_dev_loss"]))

    if not rows:
        print("No run metrics found.")
        return
    print(f"Real-text development loss for width {args.width}, seed {args.seed}")
    print(f"{'Peak LR':>10} {'Status':>11} {'Epochs':>6} {'Best epoch':>10} {'Best dev':>10}")
    for rate, status, epochs, best_epoch, best_loss in sorted(rows):
        print(f"{rate:10g} {status:>11} {epochs:6} {best_epoch:10} {best_loss:10.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", nargs="+", help="Peak learning rates to try.")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-updates", type=int, default=500)
    parser.add_argument("--min-ratio", type=float, default=0.1, help="Final rate as a fraction of the peak.")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        if not args.rates:
            parser.error("--rates is required when training.")
        try:
            rates = [float(rate) for rate in args.rates]
        except ValueError:
            parser.error("Learning rates must be numbers.")
        if any(not 0 < rate < math.inf for rate in rates) or len(set(rates)) != len(rates):
            parser.error("Learning rates must be finite, positive, and distinct.")
        if not 0 <= args.min_ratio <= 1:
            parser.error("--min-ratio must be between zero and one.")
        for rate in args.rates:
            train_candidate(args, rate)
    summarize(args)


if __name__ == "__main__":
    main()
