import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
from transformers import set_seed

from .data import DATASET, DATASET_REVISION, prepare_data
from .mixed_data import (
    DEFAULT_SYNTHETIC_PERCENT,
    SWEEP_SYNTHETIC_PERCENTS,
    prepare_mixed_data,
)
from .model import build_model
from .trainer import Trainer


PACKAGE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description="Pretrain a project GPT-2 model on BabyLM."
    )
    widths = sorted(int(p.stem.removeprefix("model")) for p in (PACKAGE_DIR / "configs").glob("model*.json"))
    parser.add_argument("--width", type=int, choices=widths, default=256)
    parser.add_argument(
        "--seed", type=int, help="Model and data-order seed (default: 11)."
    )
    parser.add_argument(
        "--synthetic",
        type=Path,
        help="Tokenized synthetic blocks (.npy) for a mixed run.",
    )
    parser.add_argument(
        "--synthetic-percent",
        type=int,
        choices=SWEEP_SYNTHETIC_PERCENTS,
        help="Percentage of training blocks drawn from the infill pool (default: 30).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        help="Override the config's max_epochs; adds _ep{N} to the run name.",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config_path = PACKAGE_DIR / "configs" / f"model{args.width}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_config = config["data"]
    training = config["training"]
    if data_config["dataset_name"] == DATASET:
        data_config["dataset_revision"] = DATASET_REVISION
    if args.seed is not None:
        training["seed"] = args.seed
    if args.max_epochs is not None:
        if args.max_epochs < 1:
            parser.error("--max-epochs must be at least 1.")
        training["max_epochs"] = args.max_epochs
    if args.synthetic is not None:
        if not args.synthetic.is_file():
            parser.error(f"Synthetic data file does not exist: {args.synthetic}")
        data_config["synthetic_path"] = str(args.synthetic.resolve())

    seed = training["seed"]
    if not 0 <= seed < 2**32:
        parser.error("Seed must be in the range 0 to 2**32 - 1.")
    run_name = f"width{args.width}_seed{seed}"
    mixed = data_config.get("synthetic_path") is not None
    if args.synthetic_percent is not None and not mixed:
        parser.error("--synthetic-percent requires --synthetic.")
    if mixed:
<<<<<<< Updated upstream
        synthetic_percent = args.synthetic_percent or DEFAULT_SYNTHETIC_PERCENT
        data_config["synthetic_percent"] = synthetic_percent
        run_name += "_mixed" if args.synthetic_percent is None else f"_synth{synthetic_percent}"
=======
        run_name += "_mixed"
    if args.max_epochs is not None:
        run_name += f"_ep{args.max_epochs}"
>>>>>>> Stashed changes
    output_dir = args.output_dir or PACKAGE_DIR / "results" / run_name
    if output_dir.exists():
        parser.error(f"Output directory already exists: {output_dir}")

    prepare = prepare_mixed_data if mixed else prepare_data
    tokenizer, loaders = prepare(config)
    set_seed(seed)
    model = build_model(config, tokenizer)
    output_dir.mkdir(parents=True, exist_ok=False)

    trainer = Trainer(model, loaders["train"], loaders["val"], config, output_dir)
    trainer.fit()

    best = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=True)
    trainer.model.load_state_dict(best["model"])
    with tempfile.TemporaryDirectory(dir=output_dir) as staging:
        model_dir = Path(staging) / "model"
        trainer.model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        model_dir.rename(output_dir / "best_model")

    steps_per_epoch = math.ceil(
        len(loaders["train"]) / training["gradient_accumulation_steps"]
    )
    summary = {
        "selected_epoch": best["next_epoch"],
        "real_train_loss": trainer.evaluate(
            loaders.get("real_train", loaders["train"])
        ),
        "real_dev_loss": best["val_loss"],
        "real_test_loss": trainer.evaluate(loaders["test"]),
        "optimizer_updates": trainer.global_step,
        "max_optimizer_updates": training["max_epochs"] * steps_per_epoch,
        "max_prediction_targets": (
            training["max_epochs"]
            * len(loaders["train"].sampler)
            * (config["data"]["seq_len"] - 1)
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
