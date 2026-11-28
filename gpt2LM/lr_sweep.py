"""Learning-rate pilot: train real-only GPT-2 runs with warmup and cosine decay, then compare dev loss.

Select the rate on development loss only. Test loss is not shown so it cannot influence the choice.
Runs use bfloat16 by default, and a run is stopped once its dev loss is clearly worse than the
existing constant-rate baseline at the same epoch.

    python -m gpt2LM.lr_sweep                          # 3e-4 6e-4 1e-3 2e-3 at width 320, seed 11
    python -m gpt2LM.lr_sweep --rates 6e-4 1e-3        # split rates across instances
    python -m gpt2LM.lr_sweep --summary-only           # compare finished runs
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_RATES = ("3e-4", "6e-4", "1e-3", "2e-3")


def run_dir(output_root, width, seed, rate):
    return output_root / f"width{width}_seed{seed}_lr{rate}_cosine"


def read_metrics(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def baseline_dev(width, seed):
    """Dev loss per epoch of the existing constant-rate real-only run, the reference for stopping early."""
    metrics = read_metrics(PACKAGE_DIR / "results" / f"width{width}_seed{seed}" / "metrics.jsonl")
    return {row["epoch"]: row["real_dev_loss"] for row in metrics}


def stop_limit(row, reference, margin, first_epoch):
    """Return the exceeded dev-loss limit if this epoch is clearly losing, otherwise None."""
    limit = reference.get(row["epoch"], math.inf) + margin
    if margin > 0 and row["epoch"] >= first_epoch and row["real_dev_loss"] > limit:
        return limit
    return None


def train(args, rate, reference):
    output = run_dir(args.output_root, args.width, args.seed, rate)
    if (output / "summary.json").exists():
        print(f"Skipping finished run: {output}", flush=True)
        return
    if output.exists():
        print(f"Skipping incomplete run; remove it to retry: {output}", flush=True)
        return
    command = [
        sys.executable, "-m", "gpt2LM.train",
        "--width", str(args.width), "--seed", str(args.seed), "--max-epochs", str(args.epochs),
        "--learning-rate", rate, "--lr-schedule", "cosine",
        "--min-learning-rate", repr(float(rate) * args.min_ratio),
        "--warmup-updates", str(args.warmup_updates), "--max-grad-norm", str(args.max_grad_norm),
        "--output-dir", str(output),
    ] + (["--bf16"] if args.bf16 else [])
    print(f"\n=== learning rate {rate} → {output}", flush=True)
    process = subprocess.Popen(command)
    checked = 0
    while process.poll() is None:
        time.sleep(30)
        for row in read_metrics(output / "metrics.jsonl")[checked:]:
            checked += 1
            limit = stop_limit(row, reference, args.stop_margin, args.stop_after)
            if limit is not None:
                print(f"Stopping {rate}: epoch {row['epoch']} dev {row['real_dev_loss']:.4f} "
                      f"exceeds baseline + margin ({limit:.4f}).", flush=True)
                process.terminate()
                process.wait()
                return
    if process.returncode:
        print(f"Run failed (often divergence at a high rate): {output}", flush=True)


def summarize(args):
    rows = []
    baseline = PACKAGE_DIR / "results" / f"width{args.width}_seed{args.seed}"
    candidates = [("3e-4 constant (existing)", baseline)] + [
        (path.name.split("_lr")[1].removesuffix("_cosine") + " cosine", path)
        for path in sorted(args.output_root.glob(f"width{args.width}_seed{args.seed}_lr*_cosine"))
    ]
    for label, path in candidates:
        metrics = read_metrics(path / "metrics.jsonl")
        if not metrics:
            continue
        best = min(metrics, key=lambda row: row["real_dev_loss"])
        last = metrics[-1]
        rows.append({
            "run": label,
            "done": (path / "summary.json").exists(),
            "epochs": last["epoch"],
            "best_epoch": best["epoch"],
            "best_dev": best["real_dev_loss"],
            "last_dev": last["real_dev_loss"],
            "gap": last["real_dev_loss"] - last["train_loss"],
            "seconds": last.get("epoch_seconds"),
        })
    if not rows:
        print("No runs found.")
        return
    print(f"\nWidth {args.width}, seed {args.seed} (lower best_dev is better; select on dev only)")
    print(f"{'run':26} {'done':>5} {'epochs':>6} {'best_ep':>7} {'best_dev':>9} {'last_dev':>9} {'gap':>6} "
          f"{'s/epoch':>7}  dev turned up?")
    for row in sorted(rows, key=lambda row: row["best_dev"]):
        turned = "yes" if row["best_epoch"] < row["epochs"] else "no"
        seconds = "-" if row["seconds"] is None else f"{row['seconds']:.0f}"
        print(f"{row['run']:26} {str(row['done']):>5} {row['epochs']:>6} {row['best_epoch']:>7} "
              f"{row['best_dev']:9.4f} {row['last_dev']:9.4f} {row['gap']:6.3f} {seconds:>7}  {turned}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rates", nargs="+", default=list(DEFAULT_RATES), help="Peak learning rates to try.")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-updates", type=int, default=500)
    parser.add_argument("--min-ratio", type=float, default=0.1, help="Final rate as a fraction of the peak.")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                        help="bfloat16 autocast (default: on; --no-bf16 for float32).")
    parser.add_argument("--stop-margin", type=float, default=0.15,
                        help="Stop a run whose dev loss exceeds the constant-rate baseline by this much (0 disables).")
    parser.add_argument("--stop-after", type=int, default=3, help="First epoch at which a run may be stopped.")
    parser.add_argument("--output-root", type=Path, default=PACKAGE_DIR / "results" / "lr_sweep")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    for rate in args.rates:
        if not float(rate) > 0:
            parser.error(f"Learning rates must be positive: {rate}")
    if not args.summary_only:
        reference = baseline_dev(args.width, args.seed)
        if args.stop_margin > 0 and not reference:
            print("No constant-rate baseline metrics found; runs will not be stopped early.", flush=True)
        for rate in args.rates:
            train(args, rate, reference)
    summarize(args)


if __name__ == "__main__":
    main()
