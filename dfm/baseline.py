"""Train a text DFM, measure infill settings, and export a pool with chosen settings."""

# The mask-to-data method follows Gat et al. (https://arxiv.org/abs/2407.15595).

import argparse
import itertools
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import set_seed

from dfm import SELECTED_SAMPLING
from gpt2LM.artifacts import staged_output, unused_directory, write_json, write_jsonl
from gpt2LM.data import DATASET_REVISION, DEFAULT_TOKENIZER_SHA256, REPO_ROOT, prepare_data


DEV_MASK_RATE = 0.30
MASK_RATES = (0.15, 0.30)
TEMPERATURES = (0.8, 1.0, 1.2)
SAMPLING_STEPS = (8, 16, 32)
EARLY_STOPPING_PATIENCE = 3
TRAINING_CHECKPOINT = "checkpoint.pt"


class DiscreteFlowModel(nn.Module):
    def __init__(self, vocab_size, seq_len, width, layers, heads):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(seq_len, width)
        self.time_embedding = nn.Linear(1, width)
        self.blocks = nn.Sequential(*(
            nn.TransformerEncoderLayer(
                width, heads, dim_feedforward=4 * width, activation="gelu",
                batch_first=True, norm_first=True,
            ) for _ in range(layers)
        ))
        self.norm = nn.LayerNorm(width)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        nn.init.normal_(self.time_embedding.weight, std=0.02)
        nn.init.zeros_(self.time_embedding.bias)

    def forward(self, tokens, time, score_mask):
        positions = self.position_embedding.weight[:tokens.shape[1]]
        hidden = self.token_embedding(tokens) + positions + self.time_embedding(time).unsqueeze(1)
        # Bidirectional attention with vocabulary scores computed only where needed.
        hidden = self.norm(self.blocks(hidden))
        return F.linear(hidden[score_mask], self.token_embedding.weight)


def exact_mask(tokens, rate, generator):
    count = max(1, round(tokens.shape[1] * rate))
    draws = torch.rand(tokens.shape, device=tokens.device, generator=generator)
    positions = draws.topk(count, dim=1).indices
    return torch.zeros_like(tokens, dtype=torch.bool).scatter_(1, positions, True)


def token_classes(tokenizer):
    """Label byte-level BPE tokens as word starts (0), word continuations (1), or other (2)."""
    pieces = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    return torch.tensor([0 if piece.startswith("Ġ") else 1 if piece[:1].isalnum() else 2 for piece in pieces])


def word_ids(tokens, classes):
    """Number each token's word; continuation tokens join the preceding token's word."""
    starts = classes[tokens] != 1
    starts[:, 0] = True
    return starts.cumsum(dim=1) - 1


def word_mask(tokens, rate, generator, classes):
    """Mask whole words in random order until at least round(rate * length) tokens are masked."""
    count = max(1, round(tokens.shape[1] * rate))
    words = word_ids(tokens, classes)
    priority = torch.rand(tokens.shape, device=tokens.device, generator=generator).gather(1, words)
    rank = priority.argsort(dim=1).argsort(dim=1)
    # Tokens of one word share a priority, so each word occupies consecutive ranks.
    first = torch.full_like(rank, tokens.shape[1]).scatter_reduce(1, words, rank, "amin")
    return first.gather(1, words) < count


def reconstruction(model, tokens, mask, time, mask_id):
    logits = model(tokens.masked_fill(mask, mask_id), time, mask)
    return F.cross_entropy(logits.float(), tokens[mask], reduction="sum")


def epoch_loss(model, loader, mask_id, device, generator, optimizer=None, classes=None):
    """With token classes, mask whole words instead of independent tokens."""
    training = optimizer is not None
    model.train(training)
    total_loss, total_masked = 0.0, 0
    with torch.set_grad_enabled(training):
        for tokens in loader:
            tokens = tokens.to(device)
            if training:
                time = torch.rand((len(tokens), 1), device=device, generator=generator)
                draws = torch.rand(tokens.shape, device=device, generator=generator)
                if classes is not None:
                    draws = draws.gather(1, word_ids(tokens, classes))
                mask = draws >= time
            else:
                time = torch.full((len(tokens), 1), 1 - DEV_MASK_RATE, device=device)
                if classes is None:
                    mask = exact_mask(tokens, DEV_MASK_RATE, generator)
                else:
                    mask = word_mask(tokens, DEV_MASK_RATE, generator, classes)
            count = mask.sum().item()
            if count == 0:
                continue

            loss = reconstruction(model, tokens, mask, time, mask_id)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError("Non-finite DFM reconstruction loss.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss / count).backward()
                optimizer.step()
            total_loss += loss_value
            total_masked += count
    if not total_masked:
        raise ValueError("DFM needs masked targets to compute reconstruction loss.")
    return total_loss / total_masked


@contextmanager
def replace_file(path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(model, loaders, mask_id, device, config, output, *, resume=False, classes=None):
    config_path = output / "config.json"
    summary_path = output / "summary.json"
    checkpoint_path = output / TRAINING_CHECKPOINT
    if not resume:
        with staged_output(output) as stage:
            write_json(stage / "config.json", config)
    elif not config_path.is_file():
        raise FileNotFoundError(f"No DFM run configuration at {config_path}.")

    with FileLock(output / ".train.lock", timeout=0):
        if summary_path.exists():
            raise FileExistsError(f"DFM training is already complete: {output}")
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("To resume DFM training, use the original training settings.")
        if not checkpoint_path.is_file() and (output / "metrics.jsonl").exists():
            raise FileNotFoundError(f"Cannot resume without {checkpoint_path}.")

        summary = fit(model, loaders, mask_id, device, config["training"], output, classes)
        export = output / "best_model"
        if not export.exists():
            with staged_output(export) as stage:
                write_json(stage / "config.json", config["model"])
                save_file(model.state_dict(), stage / "model.safetensors")
        with replace_file(summary_path) as temporary:
            write_json(temporary, summary)
        checkpoint_path.unlink()


def fit(model, loaders, mask_id, device, training, output, classes=None):
    seed = training["seed"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=0.01)
    mask_rng = torch.Generator(device=device).manual_seed(seed + 1)
    eval_rng = torch.Generator(device=device)
    loader_rngs = {name: loader.generator for name, loader in loaders.items() if loader.generator is not None}
    checkpoint_path = output / TRAINING_CHECKPOINT
    metrics_path = output / "metrics.jsonl"
    metrics, best_weights = [], None
    best_dev, best_epoch = math.inf, 0
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["device"] != device.type:
            raise ValueError("Resume DFM training on the original device type.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        metrics, best_weights = checkpoint["metrics"], checkpoint["best_model"]
        best = min(metrics, key=lambda row: row["masked_dev_loss"])
        best_dev, best_epoch = best["masked_dev_loss"], best["epoch"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        mask_rng.set_state(checkpoint["mask_rng"])
        for name, rng in loader_rngs.items():
            rng.set_state(checkpoint["loader_rngs"][name])
        del checkpoint
        # The checkpoint is authoritative if interruption preceded the metrics write.
        with replace_file(metrics_path) as temporary:
            write_jsonl(temporary, metrics)
        print(f"Restored DFM training after epoch {len(metrics)}.", flush=True)

    for epoch in range(len(metrics) + 1, training["max_epochs"] + 1):
        if epoch - best_epoch > training["early_stopping_patience"]:
            break
        train_loss = epoch_loss(model, loaders["train"], mask_id, device, mask_rng, optimizer, classes)
        dev_loss = epoch_loss(model, loaders["val"], mask_id, device, eval_rng.manual_seed(seed + 2), classes=classes)
        metrics.append({"epoch": epoch, "train_loss": train_loss, "masked_dev_loss": dev_loss})
        if dev_loss < best_dev:
            best_dev, best_epoch = dev_loss, epoch
            best_weights = {name: weight.detach().to("cpu", copy=True) for name, weight in model.state_dict().items()}
        with replace_file(checkpoint_path) as temporary:
            with temporary.open("wb") as file:
                torch.save({
                    "device": device.type,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_model": best_weights,
                    "metrics": metrics,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    "mask_rng": mask_rng.get_state(),
                    "loader_rngs": {name: rng.get_state() for name, rng in loader_rngs.items()},
                }, file)
                file.flush()
                os.fsync(file.fileno())
        with replace_file(metrics_path) as temporary:
            write_jsonl(temporary, metrics)
        print(f"Epoch {epoch}: masked train loss {train_loss:.4f}, masked dev loss {dev_loss:.4f}", flush=True)

    model.load_state_dict(best_weights)
    test_loss = epoch_loss(model, loaders["test"], mask_id, device, eval_rng.manual_seed(seed + 3), classes=classes)
    return {
        "selected_epoch": best_epoch,
        "masked_dev_loss": best_dev,
        "masked_test_loss": test_loss,
    }


@torch.inference_mode()
def infill(model, tokens, mask, temperature, steps, mask_id, pad_id, generator, classes=None):
    """Reveal a uniformly ordered subset of masked positions on each linear step.

    With token classes, each infill keeps the original token's word-boundary class.
    """
    draws = torch.rand(tokens.shape, device=tokens.device, generator=generator)
    rank = draws.masked_fill(~mask, torch.inf).argsort(dim=1).argsort(dim=1)
    counts = mask.sum(dim=1, keepdim=True)  # Whole-word masks can differ in size between rows.
    result = tokens.masked_fill(mask, mask_id)
    revealed = torch.zeros_like(counts)
    for step in range(1, steps + 1):
        next_counts = step * counts // steps
        update = (rank >= revealed) & (rank < next_counts)
        if not update.any():
            continue
        time = (1 - (counts - revealed).double() / tokens.shape[1]).float()
        logits = model(result, time, update).float()
        logits[:, [mask_id, pad_id]] = -torch.inf
        if classes is not None:
            logits[classes[None, :] != classes[tokens[update]][:, None]] = -torch.inf
        probabilities = (logits / temperature).softmax(dim=-1)
        result[update] = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
        revealed = next_counts
    return result


def generate_batches(model, loader, settings, mask_id, pad_id, device, seed, classes=None):
    mask_rng = torch.Generator(device=device).manual_seed(seed)
    sampling_rng = torch.Generator(device=device).manual_seed(seed + 1)
    for real in loader:
        real = real.to(device)
        if settings.get("whole_words"):
            mask = word_mask(real, settings["mask_rate"], mask_rng, classes)
        else:
            mask = exact_mask(real, settings["mask_rate"], mask_rng)
        generated = infill(
            model, real, mask, settings["temperature"], settings["steps"], mask_id, pad_id, sampling_rng,
            classes if settings.get("word_boundaries") else None,
        )
        yield real, generated


@torch.inference_mode()
def sweep(model, dev_loader, mask_id, pad_id, device, seed, model_dir, output, classes=None, options=None):
    score_seed = seed + 2
    score_rng = torch.Generator(device=device)
    base_loss = epoch_loss(model, dev_loader, mask_id, device, score_rng.manual_seed(score_seed))
    rows = []
    rate = SELECTED_SAMPLING["mask_rate"]
    for temperature, steps in itertools.product(TEMPERATURES, SAMPLING_STEPS):
        settings = {"mask_rate": rate, "temperature": temperature, "steps": steps, **(options or {})}
        changed, tokens, masked, loss = 0, 0, 0, 0.0
        score_rng.manual_seed(score_seed)
        for real, generated in generate_batches(
            model, dev_loader, settings, mask_id, pad_id, device, seed, classes,
        ):
            mask = exact_mask(generated, DEV_MASK_RATE, score_rng)
            time = torch.full((len(real), 1), 1 - DEV_MASK_RATE, device=device)
            loss += reconstruction(model, generated, mask, time, mask_id).item()
            masked += mask.sum().item()
            changed += real.ne(generated).sum().item()
            tokens += real.numel()
        row = {
            **settings,
            "changed_token_rate": changed / tokens,
            "relative_perplexity": math.exp(loss / masked - base_loss),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with staged_output(output) as stage:
        write_json(stage / "config.json", {
            "base_model": str(model_dir),
            "split": "val",
            "batch_size": dev_loader.batch_size,
            "seed": seed,
            "scoring_mask_rate": DEV_MASK_RATE,
            **(options or {}),
        })
        write_jsonl(stage / "metrics.jsonl", rows)
        write_json(stage / "summary.json", {"masked_dev_loss": base_loss})


def export_pool(model, training, mask_id, pad_id, device, seed, settings, model_dir, output, classes=None):
    model.eval()
    train_loader = DataLoader(training.dataset, batch_size=training.batch_size)
    shape = (len(training.dataset), model.position_embedding.num_embeddings)
    with staged_output(output) as stage:
        pool = np.lib.format.open_memmap(stage / "dfm_train.npy", mode="w+", dtype=np.int32, shape=shape)
        offset, changed = 0, 0
        try:
            for real, generated in generate_batches(
                model, train_loader, settings, mask_id, pad_id, device, seed, classes,
            ):
                end = offset + len(real)
                pool[offset:end] = generated.cpu().numpy()
                changed += real.ne(generated).sum().item()
                offset = end
            pool.flush()
        finally:
            del pool
        write_json(stage / "config.json", {
            "base_model": str(model_dir),
            "split": "train",
            "batch_size": train_loader.batch_size,
            "seed": seed,
            **settings,
        })
        write_json(stage / "summary.json", {
            "blocks": shape[0],
            "train_changed_token_rate": changed / math.prod(shape),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train and select a DFM checkpoint.")
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--max-epochs", type=int, default=20)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--resume", action="store_true", help="Resume with the original settings.")
    train_parser.add_argument("--whole-words", action="store_true", help="Mask whole words, not single tokens.")
    sweep_parser = commands.add_parser("sweep", help="Measure all infill settings on development blocks.")
    pool_parser = commands.add_parser("generate", help="Infill training blocks for one LM training seed.")
    pool_parser.add_argument("--seed", type=int, required=True, help="Use the same seed as the LM training run.")
    pool_parser.add_argument("--mask-rate", type=float, choices=MASK_RATES, default=SELECTED_SAMPLING["mask_rate"])
    pool_parser.add_argument("--temperature", type=float, choices=TEMPERATURES, default=SELECTED_SAMPLING["temperature"])
    pool_parser.add_argument("--steps", type=int, choices=SAMPLING_STEPS, default=SELECTED_SAMPLING["steps"])
    for command in (sweep_parser, pool_parser):
        command.add_argument("--model", type=Path, required=True, help="Completed DFM training run directory.")
        command.add_argument("--whole-words", action="store_true", help="Mask whole words, not single tokens.")
        command.add_argument(
            "--word-boundaries", action="store_true",
            help="Keep each infill a word start, word continuation, or other token, like the original.",
        )
    for command in (train_parser, sweep_parser, pool_parser):
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=32)
        command.add_argument("--require-cuda", action="store_true", help="Exit if PyTorch cannot see CUDA.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.command == "generate" and not 0 <= args.seed < 2**32:
        parser.error("Generation seed must be in the range 0 to 2**32 - 1.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        parser.error("CUDA is required, but PyTorch cannot see a CUDA device.")
    resume = args.command == "train" and args.resume
    output = args.output_dir.resolve() if resume else unused_directory(args.output_dir)
    if args.command == "train":
        if not 0 <= args.seed < 2**32 or args.max_epochs < 1 or not 0 < args.learning_rate < math.inf:
            parser.error("Provide positive training settings and a seed in the range 0 to 2**32 - 1.")
        project_config = json.loads((REPO_ROOT / "gpt2LM/configs/model384.json").read_text(encoding="utf-8"))
        config = {
            "model": {
                "vocab_size": 8192,
                "seq_len": project_config["data"]["seq_len"],
                "width": 384,
                "layers": 6,
                "heads": 8,
            },
            "data": {
                **project_config["data"],
                "dataset_revision": DATASET_REVISION,
                "tokenizer_sha256": DEFAULT_TOKENIZER_SHA256["tokenizer.json"],
            },
            "training": {
                "seed": args.seed,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "max_epochs": args.max_epochs,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            },
        }
        if args.whole_words:
            config["training"]["whole_words"] = True
        architecture = config["model"]
    else:
        model_dir = args.model.resolve()
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if (config["data"]["dataset_revision"], config["data"]["tokenizer_sha256"]) != (
            DATASET_REVISION, DEFAULT_TOKENIZER_SHA256["tokenizer.json"]
        ):
            raise ValueError("DFM export uses a different corpus revision or tokenizer.")
        export = model_dir / "best_model"
        architecture = json.loads((export / "config.json").read_text(encoding="utf-8"))
        weights = load_file(export / "model.safetensors")

    seed = args.seed if args.command == "generate" else config["training"]["seed"]
    set_seed(seed)
    loader_config = {**config, "training": {**config["training"], "batch_size": args.batch_size}}
    requested_splits = {"train": ("train", "val", "test"), "sweep": ("val",), "generate": ("train",)}
    tokenizer, loaders = prepare_data(loader_config, split_names=requested_splits[args.command])
    model = DiscreteFlowModel(**architecture).to(device)
    if args.command == "train":
        classes = token_classes(tokenizer).to(device) if config["training"].get("whole_words") else None
        train(model, loaders, tokenizer.mask_token_id, device, config, output, resume=resume, classes=classes)
        return

    model.load_state_dict(weights)
    options = {"whole_words": args.whole_words, "word_boundaries": args.word_boundaries}
    classes = token_classes(tokenizer).to(device) if any(options.values()) else None
    if args.command == "sweep":
        sweep(
            model, loaders["val"], tokenizer.mask_token_id, tokenizer.pad_token_id,
            device, seed + 10, model_dir, output, classes, options,
        )
    else:
        settings = {
            "mask_rate": args.mask_rate, "temperature": args.temperature, "steps": args.steps, **options,
        }
        export_pool(
            model, loaders["train"], tokenizer.mask_token_id, tokenizer.pad_token_id, device, seed,
            settings, model_dir, output, classes,
        )


if __name__ == "__main__":
    main()
