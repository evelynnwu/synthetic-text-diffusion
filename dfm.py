"""Train a text DFM, measure infill settings, and export a pool with chosen settings."""

import argparse
import itertools
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import set_seed

from gpt2LM.artifacts import staged_output, unused_directory, write_json, write_jsonl
from gpt2LM.data import DATASET_REVISION, DEFAULT_TOKENIZER_SHA256, REPO_ROOT, prepare_data


DEV_MASK_RATE = 0.30
MASK_RATES = (0.15, 0.30)
TEMPERATURES = (0.8, 1.0, 1.2)
SAMPLING_STEPS = (8, 16, 32)
EARLY_STOPPING_PATIENCE = 3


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


def reconstruction(model, tokens, mask, time, mask_id):
    logits = model(tokens.masked_fill(mask, mask_id), time, mask)
    return F.cross_entropy(logits.float(), tokens[mask], reduction="sum")


def epoch_loss(model, loader, mask_id, device, generator, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_masked = 0.0, 0
    with torch.set_grad_enabled(training):
        for tokens in loader:
            tokens = tokens.to(device)
            if training:
                time = torch.rand((len(tokens), 1), device=device, generator=generator)
                mask = torch.rand(tokens.shape, device=device, generator=generator) >= time
            else:
                time = torch.full((len(tokens), 1), 1 - DEV_MASK_RATE, device=device)
                mask = exact_mask(tokens, DEV_MASK_RATE, generator)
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


def train(model, loaders, mask_id, device, config, output):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    with TemporaryDirectory() as temporary:
        selected_weights = Path(temporary) / "model.safetensors"
        summary = fit(model, loaders, mask_id, device, config["training"], output, selected_weights)
        with staged_output(output / "best_model") as stage:
            write_json(stage / "config.json", config["model"])
            shutil.copyfile(selected_weights, stage / "model.safetensors")
    write_json(output / "summary.json", summary)


def fit(model, loaders, mask_id, device, training, output, selected_weights):
    seed = training["seed"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=0.01)
    mask_rng = torch.Generator(device=device).manual_seed(seed + 1)
    eval_rng = torch.Generator(device=device)
    best_dev, best_epoch = math.inf, 0
    with (output / "metrics.jsonl").open("w", encoding="utf-8") as file:
        for epoch in range(1, training["max_epochs"] + 1):
            train_loss = epoch_loss(model, loaders["train"], mask_id, device, mask_rng, optimizer)
            dev_loss = epoch_loss(model, loaders["val"], mask_id, device, eval_rng.manual_seed(seed + 2))
            metrics = {"epoch": epoch, "train_loss": train_loss, "masked_dev_loss": dev_loss}
            file.write(json.dumps(metrics) + "\n")
            file.flush()
            print(f"Epoch {epoch}: masked train loss {train_loss:.4f}, masked dev loss {dev_loss:.4f}", flush=True)
            if dev_loss < best_dev:
                best_dev, best_epoch = dev_loss, epoch
                save_file(model.state_dict(), selected_weights)
            elif epoch - best_epoch >= training["early_stopping_patience"]:
                break
    model.load_state_dict(load_file(selected_weights))
    test_loss = epoch_loss(model, loaders["test"], mask_id, device, eval_rng.manual_seed(seed + 3))
    return {
        "selected_epoch": best_epoch,
        "masked_dev_loss": best_dev,
        "masked_test_loss": test_loss,
    }


@torch.inference_mode()
def infill(model, tokens, mask, temperature, steps, mask_id, pad_id, generator):
    """Reveal a uniformly ordered subset of masked positions on each linear step."""
    draws = torch.rand(tokens.shape, device=tokens.device, generator=generator)
    order = draws.masked_fill(~mask, torch.inf).argsort(dim=1)
    count = mask[0].sum().item()  # exact_mask selects the same count in every row.
    result = tokens.masked_fill(mask, mask_id)
    revealed = 0
    for step in range(1, steps + 1):
        next_count = step * count // steps
        if next_count == revealed:
            continue
        visible_fraction = 1 - (count - revealed) / tokens.shape[1]
        time = torch.full((len(tokens), 1), visible_fraction, device=tokens.device)
        update = torch.zeros_like(mask).scatter_(1, order[:, revealed:next_count], True)
        logits = model(result, time, update).float()
        logits[:, [mask_id, pad_id]] = -torch.inf
        probabilities = (logits / temperature).softmax(dim=-1)
        result[update] = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
        revealed = next_count
    return result


def generate_batches(model, loader, settings, mask_id, pad_id, device, seed):
    mask_rng = torch.Generator(device=device).manual_seed(seed)
    sampling_rng = torch.Generator(device=device).manual_seed(seed + 1)
    for real in loader:
        real = real.to(device)
        mask = exact_mask(real, settings["mask_rate"], mask_rng)
        generated = infill(
            model, real, mask, settings["temperature"], settings["steps"], mask_id, pad_id, sampling_rng,
        )
        yield real, generated


@torch.inference_mode()
def sweep(model, dev_loader, mask_id, pad_id, device, seed, model_dir, output):
    score_seed = seed + 2
    score_rng = torch.Generator(device=device)
    base_loss = epoch_loss(model, dev_loader, mask_id, device, score_rng.manual_seed(score_seed))
    rows = []
    for rate, temperature, steps in itertools.product(MASK_RATES, TEMPERATURES, SAMPLING_STEPS):
        settings = {"mask_rate": rate, "temperature": temperature, "steps": steps}
        changed, tokens, masked, loss = 0, 0, 0, 0.0
        score_rng.manual_seed(score_seed)
        for real, generated in generate_batches(model, dev_loader, settings, mask_id, pad_id, device, seed):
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
        })
        write_jsonl(stage / "metrics.jsonl", rows)
        write_json(stage / "summary.json", {"masked_dev_loss": base_loss})


def export_pool(model, training, mask_id, pad_id, device, seed, settings, model_dir, output):
    model.eval()
    train_loader = DataLoader(training.dataset, batch_size=training.batch_size)
    shape = (len(training.dataset), model.position_embedding.num_embeddings)
    with staged_output(output) as stage:
        pool = np.lib.format.open_memmap(stage / "dfm_train.npy", mode="w+", dtype=np.int32, shape=shape)
        offset, changed = 0, 0
        try:
            for real, generated in generate_batches(
                model, train_loader, settings, mask_id, pad_id, device, seed,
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
    sweep_parser = commands.add_parser("sweep", help="Measure all infill settings on development blocks.")
    pool_parser = commands.add_parser("generate", help="Infill training blocks with explicitly chosen settings.")
    pool_parser.add_argument("--mask-rate", type=float, choices=MASK_RATES, required=True)
    pool_parser.add_argument("--temperature", type=float, choices=TEMPERATURES, required=True)
    pool_parser.add_argument("--steps", type=int, choices=SAMPLING_STEPS, required=True)
    for command in (sweep_parser, pool_parser):
        command.add_argument("--model", type=Path, required=True, help="Completed DFM training run directory.")
    for command in (train_parser, sweep_parser, pool_parser):
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    output = unused_directory(args.output_dir)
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

    set_seed(config["training"]["seed"])
    loader_config = {**config, "training": {**config["training"], "batch_size": args.batch_size}}
    requested_splits = {"train": ("train", "val", "test"), "sweep": ("val",), "generate": ("train",)}
    tokenizer, loaders = prepare_data(loader_config, split_names=requested_splits[args.command])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DiscreteFlowModel(**architecture).to(device)
    if args.command == "train":
        train(model, loaders, tokenizer.mask_token_id, device, config, output)
        return

    model.load_state_dict(weights)
    seed = config["training"]["seed"]
    if args.command == "sweep":
        sweep(
            model, loaders["val"], tokenizer.mask_token_id, tokenizer.pad_token_id,
            device, seed + 10, model_dir, output,
        )
    else:
        settings = {"mask_rate": args.mask_rate, "temperature": args.temperature, "steps": args.steps}
        export_pool(
            model, loaders["train"], tokenizer.mask_token_id, tokenizer.pad_token_id, device, seed + 20,
            settings, model_dir, output,
        )


if __name__ == "__main__":
    main()
