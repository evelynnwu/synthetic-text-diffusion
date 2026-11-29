import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
from transformers import set_seed

from .data import (
    DATASET,
    DATASET_REVISION,
    DEFAULT_TOKENIZER_PATH,
    DEFAULT_TOKENIZER_SHA256,
    REPO_ROOT,
    prepare_data,
)
from .mixed_data import (
    DEFAULT_SYNTHETIC_PERCENT,
    SWEEP_SYNTHETIC_PERCENTS,
    prepare_mixed_data,
)
from .model import build_model, prune_redundant_export_metadata
from .trainer import Trainer


PACKAGE_DIR = Path(__file__).resolve().parent
RANDOM_REPLACEMENT_RATE = 0.15


def main():
    parser = argparse.ArgumentParser(
        description="Pretrain a project GPT-2 model on BabyLM."
    )
    widths = sorted(int(p.stem.removeprefix("model")) for p in (PACKAGE_DIR / "configs").glob("model*.json"))
    parser.add_argument("--width", type=int, choices=widths, default=256)
    parser.add_argument(
        "--seed", type=int, help="Model and data-order seed (default: 11)."
    )
    augmentation = parser.add_mutually_exclusive_group()
    augmentation.add_argument(
        "--synthetic",
        type=Path,
        help="Tokenized synthetic blocks (.npy). DFM pools must use the standard recipe and match --seed.",
    )
    augmentation.add_argument(
        "--random-replacement", action="store_true",
        help="Replace 15%% of training input tokens, keeping the original targets.",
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
        help="Override the config's training epoch limit. Use a fresh --output-dir for reruns.",
    )
    parser.add_argument("--learning-rate", type=float, help="Peak learning rate (default: the config's).")
    parser.add_argument("--warmup-updates", type=int, help="Linear warmup length in optimizer updates.")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), help="Schedule after warmup.")
    parser.add_argument("--min-learning-rate", type=float, help="Final rate of the cosine schedule.")
    parser.add_argument("--max-grad-norm", type=float, help="Clip the gradient norm before each update.")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, help="Use bfloat16 autocast.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config_path = PACKAGE_DIR / "configs" / f"model{args.width}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_config = config["data"]
    training = config["training"]
    data_config.setdefault("tokenizer_path", DEFAULT_TOKENIZER_PATH)
    if data_config["dataset_name"] == DATASET:
        data_config["dataset_revision"] = DATASET_REVISION
    if args.seed is not None:
        training["seed"] = args.seed
    if args.max_epochs is not None:
        if args.max_epochs < 1:
            parser.error("--max-epochs must be at least 1.")
        training["max_epochs"] = args.max_epochs
    optimization = {
        "learning_rate": args.learning_rate,
        "warmup_updates": args.warmup_updates,
        "lr_schedule": args.lr_schedule,
        "min_learning_rate": args.min_learning_rate,
        "max_grad_norm": args.max_grad_norm,
    }
    if any(
        value is not None and not 0 <= value < math.inf
        for key, value in optimization.items()
        if key != "lr_schedule"
    ):
        parser.error("Learning-rate, warmup, and clipping settings must be finite and nonnegative.")
    if args.learning_rate is not None and args.learning_rate == 0:
        parser.error("--learning-rate must be positive.")
    if args.learning_rate is not None and args.min_learning_rate is None and "min_learning_rate" in training:
        floor_ratio = training["min_learning_rate"] / training["learning_rate"]
        training["min_learning_rate"] = args.learning_rate * floor_ratio
    training.update({key: value for key, value in optimization.items() if value is not None})
    if training.get("lr_schedule") == "cosine" and training.get("min_learning_rate", 0) > training["learning_rate"]:
        parser.error("The cosine floor must be at most the peak learning rate.")
    if args.bf16 is not None:
        training["bf16"] = args.bf16
    if training.get("bf16") and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        parser.error("This GPU does not support bfloat16. Pass --no-bf16 to use float32.")
    if args.synthetic is not None:
        if not args.synthetic.is_file():
            parser.error(f"Synthetic data file does not exist: {args.synthetic}")
        data_config["synthetic_path"] = str(args.synthetic.resolve())
    if args.random_replacement:
        data_config["random_replacement_rate"] = RANDOM_REPLACEMENT_RATE

    seed = training["seed"]
    if not 0 <= seed < 2**32:
        parser.error("Seed must be in the range 0 to 2**32 - 1.")
    run_name = f"width{args.width}_seed{seed}"
    mixed = data_config.get("synthetic_path") is not None
    replacement = data_config.get("random_replacement_rate", 0)
    if replacement and mixed:
        parser.error("Random replacement and synthetic mixing are separate conditions.")
    if args.synthetic_percent is not None and not mixed:
        parser.error("--synthetic-percent requires --synthetic.")
    if mixed:
        synthetic_percent = args.synthetic_percent or DEFAULT_SYNTHETIC_PERCENT
        data_config["synthetic_percent"] = synthetic_percent
        run_name += "_mixed" if args.synthetic_percent is None else f"_synth{synthetic_percent}"
    elif replacement:
        run_name += "_random15"
    output_dir = args.output_dir or PACKAGE_DIR / "results" / run_name
    if output_dir.exists():
        parser.error(f"Output directory already exists: {output_dir}")

    prepare = prepare_mixed_data if mixed else prepare_data
    tokenizer, loaders = prepare(config)
    set_seed(seed)
    model = build_model(config, tokenizer)
    output_dir.mkdir(parents=True, exist_ok=False)

    trainer = Trainer(
        model, loaders["train"], loaders["val"], config, output_dir, tokenizer=tokenizer,
    )
    with tempfile.TemporaryDirectory() as working_dir:
        best_checkpoint = Path(working_dir) / "best.pt"
        trainer.fit(best_checkpoint)
        best = torch.load(best_checkpoint, map_location="cpu", weights_only=True)

    trainer.model.load_state_dict(best["model"])
    with tempfile.TemporaryDirectory(dir=output_dir) as staging:
        model_dir = Path(staging) / "model"
        trainer.model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        prune_redundant_export_metadata(model_dir, trainer.model.config)

        if (
            data_config["tokenizer_path"] == DEFAULT_TOKENIZER_PATH
            and not (model_dir / "special_tokens_map.json").exists()
        ):
            tokenizer_files = [model_dir / name for name in DEFAULT_TOKENIZER_SHA256]
            shared_dir = REPO_ROOT / DEFAULT_TOKENIZER_PATH
            if all(
                path.is_file()
                and path.read_bytes().replace(b"\r\n", b"\n")
                == (shared_dir / path.name).read_bytes().replace(b"\r\n", b"\n")
                for path in tokenizer_files
            ):
                for path in tokenizer_files:
                    path.unlink()

        model_dir.rename(output_dir / "best_model")

    steps_per_epoch = math.ceil(
        len(loaders["train"]) / training["gradient_accumulation_steps"]
    )
    summary = {
        "selected_epoch": best["epoch"],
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
