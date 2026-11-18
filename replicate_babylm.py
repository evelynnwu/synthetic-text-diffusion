"""Run the upstream BabyLM 2026 Strict-Small GPT-2 and QQP recipes."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.utils import validate_repo_id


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


def run_python(directory, *arguments):
    subprocess.run(
        [sys.executable, "-X", "utf8", *map(str, arguments)], cwd=directory, check=True
    )


def require_files(directory, filenames):
    paths = [directory / filename for filename in filenames]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))
    return paths


def unused_directory(path):
    directory = path.resolve()
    if directory.exists():
        raise FileExistsError(f"Output directory already exists: {directory}")
    return directory


def require_bf16_cuda():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "Official GPT-2 pretraining requires a CUDA GPU with bfloat16 support."
        )


def export_checkpoint(run_dir):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    model_dir = unused_directory(run_dir / "model")
    tokenizer_dir = run_dir / "tokenizers" / DATASET
    require_files(tokenizer_dir, ("tokenizer.json", "tokenizer_config.json"))
    config = GPT2Config.from_pretrained(run_dir / "configs" / DATASET)
    checkpoint = (
        run_dir
        / "experiments"
        / DATASET
        / "checkpoints"
        / "epoch_100M"
        / "latest_student.pt"
    )
    model = GPT2LMHeadModel(config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    with tempfile.TemporaryDirectory(dir=run_dir) as staging:
        staged_model = Path(staging) / "model"
        model.save_pretrained(staged_model)
        shutil.copytree(tokenizer_dir, staged_model, dirs_exist_ok=True)
        staged_model.rename(model_dir)
    print(f"Exported {model_dir}")


def pretrain(args):
    source = args.checkout.resolve() / "strict-gpt2"
    require_files(
        source, ("config.yaml", "clean_dataset.py", "train_tokenizer.py", "training.py")
    )

    run_dir = unused_directory(args.output_dir)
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
    export_checkpoint(run_dir)


def qqp(args):
    source = args.checkout.resolve() / "strict"
    require_files(source, ("evaluation_pipeline/finetune/run.py",))

    model_path = Path(args.model)
    model = args.model
    if model_path.is_dir():
        model = str(model_path.resolve())
    else:
        validate_repo_id(model)
    output_dir = unused_directory(args.output_dir)
    train_file = QQP_DIR / "qqp.train.jsonl"
    valid_file = QQP_DIR / "qqp.valid.jsonl"
    snapshot = Path(
        snapshot_download(
            EVAL_DATASET,
            repo_type="dataset",
            revision=args.data_revision,
            allow_patterns=[train_file.as_posix(), valid_file.as_posix()],
        )
    )
    train_file, valid_file = require_files(snapshot, (train_file, valid_file))

    output_dir.mkdir(parents=True, exist_ok=False)
    run_python(
        source,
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
        "512",
        "--results_dir",
        output_dir,
        "--save",
        "--save_dir",
        output_dir / "models",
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
    results_path = (
        output_dir / Path(model).stem / "main" / "finetune" / "qqp" / "results.txt"
    )
    for line in results_path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(":")
        if key == "f1":
            score = float(value)
            if not 0 <= score <= 1:
                raise ValueError(f"Invalid QQP F1 in {results_path}: {score}")
            print(
                f"QQP F1 {100 * score:.2f} (published 61.67). Results in {results_path}"
            )
            return
    raise ValueError(f"Missing QQP F1 in {results_path}")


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
    export_parser.set_defaults(run=lambda args: export_checkpoint(args.run_dir))
    qqp_parser.add_argument(
        "--model", required=True, help="Local Hugging Face export or Hub model ID."
    )
    qqp_parser.set_defaults(run=qqp, data_revision=EVAL_REVISION)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
