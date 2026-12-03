"""Sweep QQP hyperparameters across two grouped 90/10 splits."""

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from huggingface_hub import hf_hub_download
from transformers import set_seed

from replicate_babylm import EVAL_DATASET, EVAL_REVISION, QQP_DIR

from .artifacts import staged_output, unused_directory, write_json, write_jsonl
from .model import has_model_export
from .qqp import (
    MAX_EPOCHS,
    SPLIT_SEED,
    fit,
    grouped_dev_indices,
    load_classifier,
    pair_loader,
    question_components,
    read_pairs,
)


LEARNING_RATES = (1e-4, 2.2e-4, 5e-4)
BATCH_SIZES = (16, 32)
WEIGHT_DECAYS = (0.0, 0.01)
WARMUP_RATIO = 0.05


def validation_splits(rows, seed=SPLIT_SEED):
    """Use the standard dev split and a second, disjoint dev split."""
    components = question_components(rows)
    target = max(1, round(0.1 * len(rows)))
    first = grouped_dev_indices(components, target, seed)
    # Each component is entirely inside or outside the first holdout.
    eligible = [component for component in components if component[0] not in first]
    second = grouped_dev_indices(eligible, target, seed + 1)
    if len(first) != target or len(second) != target:
        raise ValueError(f"Expected {target} pairs in each grouped QQP dev split.")

    splits = []
    for indices in (first, second):
        train = [row for index, row in enumerate(rows) if index not in indices]
        dev = [row for index, row in enumerate(rows) if index in indices]
        if any({row["label"] for row in split} != {0, 1} for split in (train, dev)):
            raise ValueError("Each QQP split must contain both classes in train and dev.")
        splits.append((train, dev))
    return splits


def cross_validate(model_dir, output, seed, trials=None):
    grid = (
        tuple(itertools.product(LEARNING_RATES, BATCH_SIZES, WEIGHT_DECAYS))
        if trials is None else trials
    )
    model_dir = model_dir.resolve()
    if (model_dir / "best_model").is_dir():
        model_dir = model_dir / "best_model"
    if not has_model_export(model_dir):
        raise ValueError(f"Expected a GPT-2 export with local model.safetensors in {model_dir}.")
    output = unused_directory(output)
    train_path = Path(hf_hub_download(
        EVAL_DATASET, (QQP_DIR / "qqp.train.jsonl").as_posix(),
        repo_type="dataset", revision=EVAL_REVISION,
    ))
    splits = validation_splits(read_pairs(train_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    settings = {
        "base_model": str(model_dir),
        "dataset_name": EVAL_DATASET,
        "revision": EVAL_REVISION,
        "seed": seed,
        "device": str(device),
        "validation_splits": [
            {
                "fold": fold,
                "split_seed": SPLIT_SEED + fold - 1,
                "train_pairs": len(train),
                "dev_pairs": len(dev),
                "dev_label_counts": [sum(row["label"] == label for row in dev) for label in (0, 1)],
            }
            for fold, (train, dev) in enumerate(splits, start=1)
        ],
        "learning_rates": sorted({lr for lr, _, _ in grid}),
        "batch_sizes": sorted({batch for _, batch, _ in grid}),
        "weight_decays": sorted({decay for _, _, decay in grid}),
        "trials": [
            {"learning_rate": lr, "batch_size": batch, "weight_decay": decay}
            for lr, batch, decay in grid
        ],
        "max_epochs": MAX_EPOCHS,
        "lr_schedule": "cosine",
        "warmup_ratio": WARMUP_RATIO,
        "selection_metric": "balanced_loss",
    }
    print(f"QQP_CV_CONFIG {json.dumps(settings)}", flush=True)
    all_metrics = []
    failures = []
    candidates = []
    for learning_rate, batch_size, weight_decay in grid:
        candidate = {"learning_rate": learning_rate, "batch_size": batch_size, "weight_decay": weight_decay}
        histories = []
        for fold, (train_pairs, dev_pairs) in enumerate(splits, start=1):
            trial = {**candidate, "fold": fold}
            print(f"QQP_CV_TRIAL {json.dumps(trial)}", flush=True)
            set_seed(seed)
            model, tokenizer = load_classifier(model_dir)
            model.to(device)
            limit = tokenizer.model_max_length
            train = pair_loader(train_pairs, tokenizer, limit, batch_size, seed=seed)
            dev = pair_loader(dev_pairs, tokenizer, limit, batch_size)
            warmup_updates = round(WARMUP_RATIO * MAX_EPOCHS * len(train))
            args = SimpleNamespace(
                learning_rate=learning_rate, weight_decay=weight_decay,
                max_epochs=MAX_EPOCHS, lr_schedule="cosine", warmup_updates=warmup_updates,
                early_stopping_patience=0, selection_metric="balanced_loss",
            )
            try:
                _, history, _ = fit(model, train, dev, args, device)
            except FloatingPointError as exc:
                failure = {**trial, "error": str(exc)}
                failures.append(failure)
                print(f"QQP_CV_FAILED {json.dumps(failure)}", flush=True)
            else:
                histories.append(history)
                all_metrics.extend({
                    **trial, "peak_learning_rate": learning_rate, "warmup_updates": warmup_updates, **epoch,
                } for epoch in history)
            finally:
                del model

        if len(histories) == 2:
            averages = [
                {
                    "epoch": epoch,
                    "mean_balanced_loss": mean(row["dev"]["balanced_loss"] for row in observations),
                    "mean_balanced_accuracy": mean(row["dev"]["balanced_accuracy"] for row in observations),
                    "fold_balanced_loss": [row["dev"]["balanced_loss"] for row in observations],
                    "fold_balanced_accuracy": [row["dev"]["balanced_accuracy"] for row in observations],
                }
                for epoch, observations in enumerate(zip(*histories), start=1)
            ]
            best = min(averages, key=lambda row: (row["mean_balanced_loss"], -row["mean_balanced_accuracy"]))
            candidates.append({**candidate, **best, "epochs": averages})

    candidates.sort(key=lambda row: (row["mean_balanced_loss"], -row["mean_balanced_accuracy"]))
    with staged_output(output) as stage:
        write_json(stage / "config.json", settings)
        write_jsonl(stage / "metrics.jsonl", all_metrics)
        write_json(stage / "summary.json", {"ranked": candidates, "failed_folds": failures})
    if not candidates:
        raise RuntimeError(f"No QQP configuration completed both folds. See {output}.")
    print(f"QQP_CV_BEST {json.dumps(candidates[0])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Project run or best_model directory.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, help="Match the pretraining seed.")
    parser.add_argument("--trial", action="append", nargs=3, metavar=("LR", "BATCH", "DECAY"),
                        help="Run this configuration on both splits. Repeat to replace the default grid.")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in the range 0 to 2**32 - 1.")
    trials = None
    if args.trial:
        try:
            trials = [(float(lr), int(batch), float(decay)) for lr, batch, decay in args.trial]
        except ValueError:
            parser.error("--trial expects numeric LR and decay, and an integer batch size.")
        if any(not (0 < lr < math.inf and batch > 0 and 0 <= decay < math.inf)
               for lr, batch, decay in trials):
            parser.error("--trial expects a positive learning rate and batch size, and nonnegative weight decay.")
        if len(set(trials)) != len(trials):
            parser.error("--trial configurations must be distinct.")
    cross_validate(args.model, args.output_dir, args.seed, trials)


if __name__ == "__main__":
    main()
