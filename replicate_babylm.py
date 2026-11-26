"""Run the upstream BabyLM 2026 Strict-Small GPT-2 and QQP recipes."""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.utils import validate_repo_id

from gpt2LM.artifacts import require_files, unused_directory, write_json, write_jsonl


DATASET = "BabyLM-2026-Strict-Small"
EVAL_DATASET = "BabyLM-community/BabyLM-2026-Strict-Evals"
TRAIN_REVISION = "c92ab16b4f08858304b0815706065b3354d8fc0a"
EVAL_REVISION = "8d52da9424a9ff30b9e8266c4f751aba9c504233"
TRAIN_FILES = (
    "bnc_spoken.train.txt",
    "childes.train.txt",
    "gutenberg.train.txt",
    "open_subtitles.train.txt",
    "simple_wiki.train.txt",
    "switchboard.train.txt",
)
QQP_DIR = Path("evaluation_data/full_eval/glue_filtered")
CHECKPOINT_WORDS = 100_000_000


def run_python(directory, *arguments):
    subprocess.run(
        [sys.executable, "-X", "utf8", *map(str, arguments)], cwd=directory, check=True
    )


def require_bf16_cuda():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "Official GPT-2 pretraining requires a CUDA GPU with bfloat16 support."
        )


def pretrain_run_config(model_config, upstream, data_revision=None):
    upstream = upstream.copy()
    config = {
        "model": model_config,
        "data": {
            "dataset_name": f"BabyLM-community/{upstream.pop('dataset')}",
            "seq_len": upstream.pop("datapoint_length"),
            "words_per_epoch": upstream.pop("words_per_epoch"),
        },
        "training": {
            "seed": upstream.pop("seed"),
            "batch_size": upstream.pop("batch_size"),
            "learning_rate": upstream.pop("learning_rate"),
            "weight_decay": upstream.pop("weight_decay"),
            "max_epochs": upstream.pop("n_epochs"),
            "warmup_ratio": upstream.pop("warmup_ratio"),
            "gradient_clip_norm": upstream.pop("gradient_clip_norm"),
        },
        "upstream": upstream,
    }
    if data_revision is not None:
        config["data"]["revision"] = data_revision
    return config


def write_pretrain_results(run_dir, log_dir, model_config, data_revision=None):
    import torch
    import yaml

    config_path, = require_files(log_dir, ("exp_cfg.yaml",))
    upstream = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = pretrain_run_config(model_config, upstream, data_revision)
    epochs = config["training"]["max_epochs"]
    logs = require_files(log_dir, [f"epoch_{i}_metrics.pth" for i in range(epochs)])
    metrics = []
    for epoch, log in enumerate(logs, start=1):
        loss = float(torch.load(log, map_location="cpu", weights_only=True)["loss"])
        if not math.isfinite(loss):
            raise ValueError(f"Invalid training loss in {log}: {loss}")
        metrics.append({"epoch": epoch, "train_loss": loss})

    write_json(run_dir / "config.json", config)
    write_jsonl(run_dir / "metrics.jsonl", metrics)
    write_json(
        run_dir / "summary.json",
        {
            "selected_epoch": math.ceil(CHECKPOINT_WORDS / upstream["words_per_epoch"]),
            "checkpoint_words": CHECKPOINT_WORDS,
            "final_logged_train_loss": metrics[-1]["train_loss"],
        },
    )


def export_checkpoint(run_dir, data_revision=None, *, output_dir=None):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    from gpt2LM.model import prune_redundant_export_metadata

    delivery_dir = run_dir if output_dir is None else unused_directory(output_dir)
    model_dir = unused_directory(delivery_dir / "best_model")
    run_config_path = run_dir / "config.json"
    if data_revision is None and run_config_path.is_file():
        run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        data_revision = run_config.get("data", {}).get("revision")
    tokenizer_dir = run_dir / "tokenizers" / DATASET
    require_files(tokenizer_dir, ("tokenizer.json", "tokenizer_config.json"))
    config = GPT2Config.from_pretrained(run_dir / "configs" / DATASET)
    experiment = run_dir / "experiments" / DATASET
    checkpoint = experiment / "checkpoints" / "epoch_100M" / "latest_student.pt"
    model = GPT2LMHeadModel(config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    delivery_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=delivery_dir.parent) as staging:
        staged_run = Path(staging)
        staged_model = staged_run / "best_model"
        model.save_pretrained(staged_model)
        shutil.copytree(tokenizer_dir, staged_model, dirs_exist_ok=True)
        prune_redundant_export_metadata(staged_model, model.config)
        write_pretrain_results(
            staged_run, experiment / "logging", model.config.to_dict(), data_revision
        )
        delivery_dir.mkdir(exist_ok=output_dir is None)
        for name in ("config.json", "metrics.jsonl", "summary.json"):
            (staged_run / name).replace(delivery_dir / name)
        staged_model.rename(model_dir)
    print(f"Exported {model_dir}")


def pretrain(args):
    source = args.checkout.resolve() / "strict-gpt2"
    require_files(
        source, ("config.yaml", "clean_dataset.py", "train_tokenizer.py", "training.py")
    )

    output_dir = unused_directory(args.output_dir)
    run_dir = unused_directory(output_dir.parent / ".upstream" / output_dir.name)
    require_bf16_cuda()
    snapshot = Path(
        snapshot_download(
            f"BabyLM-community/{DATASET}",
            repo_type="dataset",
            revision=args.data_revision,
            allow_patterns=list(TRAIN_FILES),
        )
    )
    sources = require_files(snapshot, TRAIN_FILES)

    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Upstream training files: {run_dir}", flush=True)
    write_json(run_dir / "config.json", {"data": {"revision": snapshot.name}})
    data_dir = run_dir / "data" / DATASET
    data_dir.mkdir(parents=True)
    for path in sources:
        shutil.copyfile(path, data_dir / path.name)
    shutil.copyfile(source / "config.yaml", run_dir / "config.yaml")

    run_python(run_dir, source / "clean_dataset.py", DATASET)
    run_python(run_dir, source / "train_tokenizer.py", DATASET)
    run_python(
        run_dir,
        source / "training.py",
        "--dataset",
        DATASET,
        "--words_per_epoch",
        "10000000",
        "--experiment_name",
        DATASET,
        "--seed",
        args.seed,
    )
    export_checkpoint(run_dir, output_dir=output_dir)


def collect_qqp_results(output_dir, results_dir, checkpoint_dir, config):
    scores_path, predictions = require_files(results_dir, ("results.txt", "predictions.json"))
    checkpoint, = require_files(checkpoint_dir, ("model.pt",))
    scores = {}
    for line in scores_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip():
            scores[key.strip()] = float(value)
    if not 0 <= scores.get("f1", math.nan) <= 1:
        raise ValueError(f"Missing or invalid QQP F1 in {scores_path}")

    for name in ("config.json", "summary.json", "results.txt", "predictions.json", "best.pt"):
        if (output_dir / name).exists():
            raise FileExistsError(output_dir / name)

    write_json(output_dir / "config.json", config)
    write_json(output_dir / "summary.json", scores)
    scores_path.rename(output_dir / "results.txt")
    predictions.rename(output_dir / "predictions.json")
    checkpoint.rename(output_dir / "best.pt")
    return scores


def download_qqp(data_revision):
    train_file = QQP_DIR / "qqp.train.jsonl"
    valid_file = QQP_DIR / "qqp.valid.jsonl"
    snapshot = Path(
        snapshot_download(
            EVAL_DATASET,
            repo_type="dataset",
            revision=data_revision,
            allow_patterns=[train_file.as_posix(), valid_file.as_posix()],
        )
    )
    return snapshot, require_files(snapshot, (train_file, valid_file))


def qqp(args):
    source = args.checkout.resolve() / "strict"
    require_files(source, ("evaluation_pipeline/finetune/run.py",))

    model_path = Path(args.model)
    model = args.model
    sequence_length = 512
    if model_path.is_dir():
        config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        positions = config.get("max_position_embeddings") or config.get("n_positions") or sequence_length
        # Existing project exports carry these GPT-2 settings even when copied on their own.
        if (
            config.get("model_type") == "gpt2" and positions == 128
            and config.get("bos_token_id") is None and config.get("use_cache") is False
        ):
            raise ValueError("Use python -m gpt2LM.qqp for project checkpoints.")
        model = str(model_path.resolve())
        sequence_length = min(sequence_length, positions)
    else:
        validate_repo_id(model)
    output_dir = unused_directory(args.output_dir)
    upstream_dir = unused_directory(output_dir.parent / ".upstream" / output_dir.name)
    _, (train_file, valid_file) = download_qqp(args.data_revision)

    upstream_dir.mkdir(parents=True, exist_ok=False)
    command = (
        "-m",
        "evaluation_pipeline.finetune.run",
        "--model_name_or_path",
        model,
        "--train_data",
        train_file,
        "--valid_data",
        valid_file,
        "--predict_data",
        valid_file,
        "--task",
        "qqp",
        "--num_labels",
        "2",
        "--batch_size",
        "32",
        "--learning_rate",
        "3e-5",
        "--num_epochs",
        "10",
        "--sequence_length",
        str(sequence_length),
        "--results_dir",
        upstream_dir,
        "--save",
        "--save_dir",
        upstream_dir,
        "--metrics",
        "accuracy",
        "f1",
        "mcc",
        "--metric_for_valid",
        "f1",
        "--seed",
        "42",
        "--verbose",
        "--padding_side",
        "left",
        "--take_final",
    )
    run_python(source, *command)
    model_dir = upstream_dir / Path(model).stem
    results_dir = model_dir / "main" / "finetune" / "qqp"
    checkpoint_dir = model_dir / "qqp"
    output_dir.mkdir(parents=True, exist_ok=False)
    scores = collect_qqp_results(
        output_dir,
        results_dir,
        checkpoint_dir,
        {
            "task": "qqp",
            "base_model": args.model,
            "checkpoint_format": "BabyLM evaluator state_dict",
            "data": {"dataset_name": EVAL_DATASET, "revision": args.data_revision},
            "command_args": [str(arg) for arg in command],
        },
    )
    print(
        f"QQP F1 {100 * scores['f1']:.2f} (published 61.67). "
        f"Results in {output_dir / 'summary.json'}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pretrain_parser = commands.add_parser(
        "pretrain", help="Train the official GPT-2 setup from scratch."
    )
    export_parser = commands.add_parser(
        "export", help="Export an already trained 100M-word checkpoint."
    )
    qqp_parser = commands.add_parser(
        "qqp", help="Run the official QQP fine-tuning and scoring recipe."
    )
    for command in (pretrain_parser, qqp_parser):
        command.add_argument(
            "checkout", type=Path, help="Path to the corresponding upstream checkout."
        )
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument(
            "--data-revision", help="Hugging Face dataset commit or tag."
        )

    pretrain_parser.add_argument(
        "--seed", type=int, default=42, help="Pretraining seed (default: 42)."
    )
    pretrain_parser.set_defaults(run=pretrain, data_revision=TRAIN_REVISION)
    export_parser.add_argument(
        "run_dir", type=Path, help="Existing replication pretraining output."
    )
    export_parser.add_argument("--output-dir", type=Path, help="Directory for the exported run.")
    export_parser.set_defaults(
        run=lambda args: export_checkpoint(args.run_dir, output_dir=args.output_dir)
    )
    qqp_parser.add_argument(
        "--model", required=True, help="Local Hugging Face export or Hub model ID."
    )
    qqp_parser.set_defaults(run=qqp, data_revision=EVAL_REVISION)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
