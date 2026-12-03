"""Fine-tune project GPT-2 checkpoints on grouped Quora Question Pairs splits."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import GPT2ForSequenceClassification, set_seed
from transformers.trainer_pt_utils import LengthGroupedSampler

from replicate_babylm import EVAL_DATASET, EVAL_REVISION, QQP_DIR, download_qqp

from .artifacts import staged_output, unused_directory, write_json, write_jsonl
from .data import DEFAULT_TOKENIZER_PATH, LEGACY_TOKENIZER_PATH, REPO_ROOT, load_tokenizer
from .model import has_model_export
from .optim import learning_rate_factor


SPLIT_SEED = 42
EARLY_STOPPING_PATIENCE = 2
MAX_EPOCHS = 3


def read_pairs(path):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if {row["label"] for row in rows} != {0, 1}:
        raise ValueError(f"QQP needs both binary labels in {path}.")
    return rows


def question_components(rows):
    """Return groups of row indices connected by shared questions."""
    parents = {}

    def root(question):
        question = " ".join(question.casefold().split())
        parents.setdefault(question, question)
        while parents[question] != question:
            parents[question] = parents[parents[question]]
            question = parents[question]
        return question

    for row in rows:
        first, second = root(row["question1"]), root(row["question2"])
        parents[first] = second
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(root(row["question1"]), []).append(index)

    return list(groups.values())


def grouped_dev_indices(components, target, seed):
    components = list(components)
    random.Random(seed).shuffle(components)
    dev_indices = set()
    for component in components:
        remaining = target - len(dev_indices)
        if abs(remaining - len(component)) < abs(remaining):
            dev_indices.update(component)
    return dev_indices


def grouped_split(rows, seed=SPLIT_SEED):
    """Keep connected components of the question-pair graph together."""
    target = max(1, round(0.1 * len(rows)))
    dev_indices = grouped_dev_indices(question_components(rows), target, seed)
    train = [row for index, row in enumerate(rows) if index not in dev_indices]
    dev = [row for index, row in enumerate(rows) if index in dev_indices]
    if any({row["label"] for row in split} != {0, 1} for split in (train, dev)):
        raise ValueError("The grouped QQP split needs both labels in train and development.")
    return train, dev


def load_project_tokenizer(model_dir):
    if any((model_dir / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json")):
        return load_tokenizer(model_dir)
    config_path = model_dir.parent / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        path = config.get("data", {}).get("tokenizer_path")
        if path not in (None, DEFAULT_TOKENIZER_PATH, LEGACY_TOKENIZER_PATH):
            raise ValueError(f"The custom tokenizer is missing from {model_dir}.")
    return load_tokenizer()


def pair_loader(rows, tokenizer, limit, batch_size, *, seed=None):
    pad, sep, eos = tokenizer.pad_token_id, tokenizer.sep_token_id, tokenizer.eos_token_id
    budget = limit - 2
    first_questions, second_questions = (
        tokenizer(
            [row[key] for row in rows], add_special_tokens=False,
            split_special_tokens=True, truncation=True, max_length=budget,
        )["input_ids"]
        for key in ("question1", "question2")
    )
    pairs = []
    for row, first, second in zip(rows, first_questions, second_questions):
        # Truncate the longer question first and reserve both boundary tokens.
        first_length = min(len(first), max(budget // 2, budget - len(second)))
        ids = first[:first_length] + [sep] + second[:budget - first_length] + [eos]
        pairs.append((torch.tensor(ids), int(row["label"])))

    def collate(batch):
        sequences, labels = zip(*batch)
        ids = pad_sequence(sequences, batch_first=True, padding_value=pad)
        return {"input_ids": ids, "attention_mask": ids.ne(pad), "labels": torch.tensor(labels)}

    # Group shuffled training examples by their final input lengths to reduce padding.
    # Evaluation stays in input order so exported predictions match the original rows.
    sampler = None if seed is None else LengthGroupedSampler(
        batch_size=batch_size,
        lengths=[len(ids) for ids, _ in pairs],
        generator=torch.Generator().manual_seed(seed),
    )
    return DataLoader(
        pairs, batch_size=batch_size, collate_fn=collate, sampler=sampler,
        generator=None if seed is None else torch.Generator().manual_seed(seed),
    )


def scores(labels, predictions):
    tn, fp, fn, tp = torch.bincount(
        2 * torch.tensor(labels) + torch.tensor(predictions), minlength=4
    ).tolist()
    negative_recall = tn / (tn + fp)
    positive_recall = tp / (tp + fn)
    return {
        "balanced_accuracy": (negative_recall + positive_recall) / 2,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "non_paraphrase_recall": negative_recall,
        "paraphrase_recall": positive_recall,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    labels, predictions, losses, probabilities = [], [], [], []
    for batch in loader:
        targets = batch.pop("labels")
        labels.extend(targets.tolist())
        logits = model(**{key: value.to(device) for key, value in batch.items()}).logits
        predictions.extend(logits.argmax(dim=-1).tolist())
        losses.extend(cross_entropy(logits.float(), targets.to(device), reduction="none").tolist())
        probabilities.extend(logits.float().softmax(dim=-1)[:, 1].tolist())
    per_class = [
        sum(loss for label, loss in zip(labels, losses) if label == target) / labels.count(target)
        for target in (0, 1)
    ]
    result = scores(labels, predictions)
    result["loss"] = sum(losses) / len(losses)
    result["balanced_loss"] = sum(per_class) / len(per_class)
    if not math.isfinite(result["loss"]):
        raise FloatingPointError("Non-finite QQP evaluation loss.")
    return result, predictions, probabilities


def fit(model, train_loader, dev_loader, args, device):
    weight_decay = getattr(args, "weight_decay", 0.01)
    schedule = getattr(args, "lr_schedule", "constant")
    warmup_updates = getattr(args, "warmup_updates", 0)
    patience = getattr(args, "early_stopping_patience", EARLY_STOPPING_PATIENCE)
    selection = getattr(args, "selection_metric", "balanced_accuracy")
    updates_per_epoch = len(train_loader)
    total_updates = args.max_epochs * updates_per_epoch
    if warmup_updates >= total_updates:
        raise ValueError("Warmup must be shorter than the training run.")
    checks_per_epoch = min(getattr(args, "dev_checks_per_epoch", 1), updates_per_epoch)
    intermediate_steps = {
        check * updates_per_epoch // checks_per_epoch for check in range(1, checks_per_epoch)
    }
    # The shared cosine denominator refers to the update that reaches the floor.
    lr_factor = learning_rate_factor(warmup_updates, total_updates - 1, schedule, 0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=weight_decay)
    best_epoch, best_score = 0, -math.inf
    metrics, dev_probabilities = [], []
    updates = 0
    for epoch in range(1, args.max_epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_sum = 0.0
        intermediate_dev = []
        for step, batch in enumerate(train_loader, start=1):
            lr = args.learning_rate * lr_factor(updates)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = model(**{key: value.to(device) for key, value in batch.items()}).loss
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError("Non-finite QQP training loss.")
            loss.backward()
            optimizer.step()
            updates += 1
            loss_sum += loss_value * len(batch["labels"])
            if step in intermediate_steps:
                # Iterating the dev loader draws a CPU seed even in inference mode.
                with torch.random.fork_rng(devices=[]):
                    dev_scores, _, _ = evaluate(model, dev_loader, device)
                model.train()
                check = {"optimizer_updates": updates, "learning_rate": lr, "dev": dev_scores}
                intermediate_dev.append(check)
                print(f"QQP_DEV {json.dumps({'epoch': epoch, **check}, allow_nan=False)}", flush=True)
        dev_scores, _, probabilities = evaluate(model, dev_loader, device)
        dev_probabilities.append(probabilities)
        score = dev_scores[selection]
        if selection != "balanced_accuracy":
            score = -score
        row = {
            "epoch": epoch,
            "optimizer_updates": updates,
            "learning_rate": lr,
            "seconds": time.perf_counter() - started,
            "train_loss": loss_sum / len(train_loader.dataset),
            "dev": dev_scores,
        }
        if intermediate_dev:
            row["intermediate_dev"] = intermediate_dev
        metrics.append(row)
        print(f"QQP_EPOCH {json.dumps(row, allow_nan=False)}", flush=True)
        if score > best_score:
            best_epoch, best_score = epoch, score
            best_weights = {
                name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()
            }
        elif patience and epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_weights)
    return best_epoch, metrics, dev_probabilities


def load_classifier(model_dir):
    tokenizer = load_project_tokenizer(model_dir)
    model = GPT2ForSequenceClassification.from_pretrained(model_dir, num_labels=2, local_files_only=True)
    tokenizer_ids = (tokenizer.pad_token_id, tokenizer.eos_token_id)
    model_ids = (model.config.pad_token_id, model.config.eos_token_id)
    if len(tokenizer) != model.config.vocab_size or None in tokenizer_ids or tokenizer_ids != model_ids:
        raise ValueError(f"The tokenizer vocabulary, [PAD], and [EOS] must match {model_dir}.")
    tokenizer.add_special_tokens({"sep_token": "[SEP]"})
    if len({*tokenizer_ids, tokenizer.sep_token_id}) != 3:
        raise ValueError("QQP requires distinct [PAD], [SEP], and [EOS] token IDs.")
    model.resize_token_embeddings(len(tokenizer))
    tokenizer.model_max_length = min(model.config.max_position_embeddings, tokenizer.model_max_length)
    if tokenizer.model_max_length < 3:
        raise ValueError("The model needs at least three token positions for QQP.")
    return model, tokenizer


def fine_tune(args):
    model_dir = args.model.resolve()
    if (model_dir / "best_model").is_dir():
        model_dir = model_dir / "best_model"
    if not has_model_export(model_dir):
        raise ValueError(f"Expected a GPT-2 export with local model.safetensors in {model_dir}.")
    base_model = (
        model_dir.relative_to(REPO_ROOT).as_posix()
        if model_dir.is_relative_to(REPO_ROOT)
        else str(model_dir)
    )
    output = unused_directory(args.output_dir)
    set_seed(args.seed)
    model, tokenizer = load_classifier(model_dir)
    limit = tokenizer.model_max_length

    if getattr(args, "dev_only", False):
        train_path = Path(hf_hub_download(
            EVAL_DATASET, (QQP_DIR / "qqp.train.jsonl").as_posix(),
            repo_type="dataset", revision=EVAL_REVISION,
        ))
        revision, test_path = EVAL_REVISION, None
    else:
        snapshot, (train_path, test_path) = download_qqp(EVAL_REVISION)
        revision = snapshot.name
    train, dev = grouped_split(read_pairs(train_path))
    train_loader = pair_loader(train, tokenizer, limit, args.batch_size, seed=args.seed)
    dev_loader = pair_loader(dev, tokenizer, limit, args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    best_epoch, metrics, dev_probabilities = fit(model, train_loader, dev_loader, args, device)

    summary = {"selected_epoch": best_epoch, "dev": metrics[best_epoch - 1]["dev"]}
    # Paraphrase probabilities in input order: dev after every epoch, test for the selected epoch.
    probabilities = {"dev": {
        "labels": [int(row["label"]) for row in dev],
        "epochs": [[round(p, 6) for p in epoch] for epoch in dev_probabilities],
    }}
    test = []
    if test_path is not None:
        test = read_pairs(test_path)
        test_loader = pair_loader(test, tokenizer, limit, args.batch_size)
        summary["test"], predictions, test_probabilities = evaluate(model, test_loader, device)
        probabilities["test"] = {
            "labels": [int(row["label"]) for row in test],
            "epoch": best_epoch,
            "probabilities": [round(p, 6) for p in test_probabilities],
        }
    with staged_output(output) as stage:
        export = stage / "best_model"
        model.save_pretrained(export)
        tokenizer.save_pretrained(export, legacy_format=False)
        # The fast tokenizer stores special token metadata in tokenizer_config.json.
        (export / "special_tokens_map.json").unlink(missing_ok=True)
        write_json(stage / "config.json", {
            "task": "qqp",
            "base_model": base_model,
            "data": {
                "dataset_name": EVAL_DATASET,
                "revision": revision,
                "split_seed": SPLIT_SEED,
                "train_pairs": len(train),
                "dev_pairs": len(dev),
                "test_pairs": len(test),
                "seq_len": limit,
            },
            "training": {
                "seed": args.seed,
                "batch_size": args.batch_size,
                "group_by_length": True,
                "learning_rate": args.learning_rate,
                "lr_schedule": getattr(args, "lr_schedule", "constant"),
                "warmup_updates": getattr(args, "warmup_updates", 0),
                "weight_decay": getattr(args, "weight_decay", 0.01),
                "selection_metric": getattr(args, "selection_metric", "balanced_accuracy"),
                "dev_checks_per_epoch": getattr(args, "dev_checks_per_epoch", 1),
                "max_epochs": args.max_epochs,
                "early_stopping_patience": getattr(args, "early_stopping_patience", EARLY_STOPPING_PATIENCE),
            },
        })
        write_jsonl(stage / "metrics.jsonl", metrics)
        write_json(stage / "summary.json", summary)
        (stage / "probabilities.json").write_text(json.dumps(probabilities, allow_nan=False) + "\n", encoding="utf-8")
        if test_path is not None:
            prediction_rows = [
                {"id": row.get("id", f"qqp_{index}"), "pred": prediction}
                for index, (row, prediction) in enumerate(zip(test, predictions))
            ]
            write_json(stage / "predictions.json", {"qqp": {"predictions": prediction_rows}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Project run or best_model directory.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-updates", type=int, default=0)
    parser.add_argument("--selection-metric", choices=("balanced_accuracy", "balanced_loss"), default="balanced_accuracy")
    parser.add_argument("--early-stopping-patience", type=int, default=EARLY_STOPPING_PATIENCE,
                        help="Epochs without improvement. Pass 0 to train for the full budget.")
    parser.add_argument("--dev-checks-per-epoch", type=int, default=1,
                        help="Dev evaluations spread across each epoch, including its last update. "
                             "Checkpoint selection uses the epoch-end scores.")
    parser.add_argument("--dev-only", action="store_true", help="Skip loading and scoring the held-out test set.")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    if args.dev_checks_per_epoch < 1:
        parser.error("--dev-checks-per-epoch must be positive.")
    if (
        args.batch_size < 1 or args.max_epochs < 1 or not 0 <= args.seed < 2**32
        or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
        or not math.isfinite(args.weight_decay) or args.weight_decay < 0
        or args.warmup_updates < 0 or args.early_stopping_patience < 0
    ):
        parser.error("Use positive batch size, epochs and learning rate, nonnegative decay, warmup and patience, "
                     "and a seed in the range 0 to 2**32 - 1.")
    fine_tune(args)


if __name__ == "__main__":
    main()
