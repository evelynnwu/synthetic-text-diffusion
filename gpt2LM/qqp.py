"""Fine-tune project GPT-2 checkpoints on grouped Quora Question Pairs splits."""

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import GPT2ForSequenceClassification, set_seed
from transformers.trainer_pt_utils import LengthGroupedSampler

from replicate_babylm import EVAL_DATASET, EVAL_REVISION, download_qqp

from .artifacts import staged_output, unused_directory, write_json, write_jsonl
from .data import DEFAULT_TOKENIZER_PATH, LEGACY_TOKENIZER_PATH, REPO_ROOT, load_tokenizer
from .model import has_model_export


SPLIT_SEED = 42
EARLY_STOPPING_PATIENCE = 2


def read_pairs(path):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if {row["label"] for row in rows} != {0, 1}:
        raise ValueError(f"QQP needs both binary labels in {path}.")
    return rows


def grouped_split(rows, seed=SPLIT_SEED):
    """Keep connected components of the question-pair graph together."""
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

    components = list(groups.values())
    random.Random(seed).shuffle(components)
    target = max(1, round(0.1 * len(rows)))
    dev_indices = set()
    for component in components:
        remaining = target - len(dev_indices)
        if abs(remaining - len(component)) < abs(remaining):
            dev_indices.update(component)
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
    labels, predictions = [], []
    for batch in loader:
        labels.extend(batch.pop("labels").tolist())
        logits = model(**{key: value.to(device) for key, value in batch.items()}).logits
        predictions.extend(logits.argmax(dim=-1).tolist())
    return scores(labels, predictions), predictions


def fit(model, train_loader, dev_loader, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    best_epoch, best_accuracy = 0, -math.inf
    metrics = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**{key: value.to(device) for key, value in batch.items()}).loss
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError("Non-finite QQP training loss.")
            loss.backward()
            optimizer.step()
            loss_sum += loss_value * len(batch["labels"])
        dev_scores, _ = evaluate(model, dev_loader, device)
        accuracy = dev_scores["balanced_accuracy"]
        metrics.append({"epoch": epoch, "train_loss": loss_sum / len(train_loader.dataset), "dev": dev_scores})
        print(f"Epoch {epoch}: development balanced accuracy {accuracy:.4f}", flush=True)
        if accuracy > best_accuracy:
            best_epoch, best_accuracy = epoch, accuracy
            best_weights = {
                name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()
            }
        elif epoch - best_epoch >= EARLY_STOPPING_PATIENCE:
            break
    model.load_state_dict(best_weights)
    return best_epoch, metrics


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

    snapshot, (train_path, test_path) = download_qqp(EVAL_REVISION)
    train, dev = grouped_split(read_pairs(train_path))
    train_loader = pair_loader(train, tokenizer, limit, args.batch_size, seed=args.seed)
    dev_loader = pair_loader(dev, tokenizer, limit, args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    best_epoch, metrics = fit(model, train_loader, dev_loader, args, device)

    test = read_pairs(test_path)
    test_loader = pair_loader(test, tokenizer, limit, args.batch_size)
    test_scores, predictions = evaluate(model, test_loader, device)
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
                "revision": snapshot.name,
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
                "max_epochs": args.max_epochs,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            },
        })
        write_jsonl(stage / "metrics.jsonl", metrics)
        write_json(stage / "summary.json", {
            "selected_epoch": best_epoch,
            "dev": metrics[best_epoch - 1]["dev"],
            "test": test_scores,
        })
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
    parser.add_argument("--max-epochs", type=int, default=10)
    args = parser.parse_args()
    if (
        args.batch_size < 1 or args.max_epochs < 1 or not 0 <= args.seed < 2**32
        or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        parser.error("Provide positive training settings and a seed in the range 0 to 2**32 - 1.")
    fine_tune(args)


if __name__ == "__main__":
    main()
