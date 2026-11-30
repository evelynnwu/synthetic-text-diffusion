"""Train, evaluate, and generate pools with a BabyLM DFM."""

# The mask-to-data method follows Gat et al. (https://arxiv.org/abs/2407.15595).

import argparse
import hashlib
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from safetensors.torch import load, save_file
from torch import nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import set_seed

import dfm
from dfm.sampling import exact_mask, generate_batches
from gpt2LM.artifacts import staged_output, unused_directory, write_json, write_jsonl
from gpt2LM.data import DATASET_REVISION, DEFAULT_TOKENIZER_SHA256, REPO_ROOT, prepare_data
from gpt2LM.optim import GradientClipper, learning_rate_factor


DEV_MASK_RATE = 0.30
EARLY_STOPPING_PATIENCE = 3
TRAINING_CHECKPOINT = "checkpoint.pt"
VALIDATION_MASKING = "uniform_time_per_epoch"
LEARNING_RATES = (4.5e-4, 6e-4)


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
        time_features = self.time_embedding(time.to(self.time_embedding.weight.dtype))
        hidden = self.token_embedding(tokens) + positions + time_features.unsqueeze(1)
        # Bidirectional attention with vocabulary scores computed only where needed.
        hidden = self.norm(self.blocks(hidden))
        return F.linear(hidden[score_mask], self.token_embedding.weight)


def reconstruction(model, tokens, mask, time, mask_id):
    logits = model(tokens.masked_fill(mask, mask_id), time, mask)
    return F.cross_entropy(logits.float(), tokens[mask], reduction="sum")


def epoch_loss(
    model, loader, mask_id, device, generator, optimizer=None, *,
    scheduler=None, variable_masking=False, clipper=None, log_every_batches=0,
):
    training = optimizer is not None
    model.train(training)
    total_loss, total_masked = 0.0, 0
    with torch.set_grad_enabled(training):
        for batch, tokens in enumerate(loader, start=1):
            tokens = tokens.to(device)
            if training or variable_masking:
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
                log_batch = log_every_batches and (batch == 1 or batch % log_every_batches == 0)
                if clipper is not None:
                    norm = clipper.step(model.parameters())
                elif log_batch:
                    norm = nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
                if log_batch:
                    rate = optimizer.param_groups[0]["lr"]
                    print(
                        f"DFM batch {batch}: lr={rate:.6g} preclip_grad_norm={norm.item():.4f} "
                        f"loss={loss_value / count:.4f}",
                        flush=True,
                    )
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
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


def train(model, loaders, mask_id, device, config, output, *, resume=False):
    config_path = output / "config.json"
    summary_path = output / "summary.json"
    checkpoint_path = output / TRAINING_CHECKPOINT
    new_config = {**config, "training": {**config["training"], "validation_masking": VALIDATION_MASKING}}
    if not resume:
        with staged_output(output) as stage:
            write_json(stage / "config.json", new_config)
    elif not config_path.is_file():
        raise FileNotFoundError(f"No DFM run configuration at {config_path}.")

    with FileLock(output / ".train.lock", timeout=0):
        if summary_path.exists():
            raise FileExistsError(f"DFM training is already complete: {output}")
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        # Older checkpoints used a fixed validation probe for checkpoint selection.
        expected_config = new_config if "validation_masking" in saved_config["training"] else config
        if saved_config != expected_config:
            raise ValueError("To resume DFM training, use the original training settings.")
        if not checkpoint_path.is_file() and (output / "metrics.jsonl").exists():
            raise FileNotFoundError(f"Cannot resume without {checkpoint_path}.")

        summary = fit(model, loaders, mask_id, device, saved_config["training"], output)
        export = output / "best_model"
        if not export.exists():
            with staged_output(export) as stage:
                write_json(stage / "config.json", config["model"])
                save_file(model.state_dict(), stage / "model.safetensors")
        with replace_file(summary_path) as temporary:
            write_json(temporary, summary)
        checkpoint_path.unlink()


def fit(model, loaders, mask_id, device, training, output):
    seed = training["seed"]
    variable_validation = training.get("validation_masking") == VALIDATION_MASKING
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=0.01)
    schedule = training.get("lr_schedule", "constant")
    warmup = training.get("warmup_updates", 0)
    total_updates = training["max_epochs"] * len(loaders["train"])
    if warmup and warmup >= total_updates:
        raise ValueError("DFM warmup must end before the last planned optimizer update.")
    scheduler = None
    if schedule != "constant" or warmup:
        scheduler = LambdaLR(optimizer, learning_rate_factor(
            warmup, total_updates, schedule, training.get("min_lr_ratio", 0.1),
        ))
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
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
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
        clipper = None
        if max_grad_norm := training.get("max_grad_norm", 0):
            updates = scheduler.last_epoch if scheduler is not None else 0
            clipper = GradientClipper(max_grad_norm, device, max(0, warmup - updates))
        train_loss = epoch_loss(
            model, loaders["train"], mask_id, device, mask_rng, optimizer,
            scheduler=scheduler, clipper=clipper,
            log_every_batches=training.get("log_every_batches", 0),
        )
        dev_seed = seed + 3 + epoch if variable_validation else seed + 2
        dev_loss = epoch_loss(
            model, loaders["val"], mask_id, device, eval_rng.manual_seed(dev_seed),
            variable_masking=variable_validation,
        )
        clip_metrics = clipper.metrics() if clipper is not None else {}
        metrics.append({"epoch": epoch, "train_loss": train_loss, "masked_dev_loss": dev_loss, **clip_metrics})
        if dev_loss < best_dev:
            best_dev, best_epoch = dev_loss, epoch
            best_weights = {name: weight.detach().to("cpu", copy=True) for name, weight in model.state_dict().items()}
        with replace_file(checkpoint_path) as temporary:
            with temporary.open("wb") as file:
                torch.save({
                    "device": device.type,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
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
        if clip_metrics:
            print(f"Gradient clipping epoch {epoch} {json.dumps(clip_metrics)}", flush=True)

    model.load_state_dict(best_weights)
    test_loss = epoch_loss(model, loaders["test"], mask_id, device, eval_rng.manual_seed(seed + 3))
    return {
        "selected_epoch": best_epoch,
        "masked_dev_loss": best_dev,
        "masked_test_loss": test_loss,
    }


def train_run(config, device, output, *, resume=False):
    set_seed(config["training"]["seed"])
    tokenizer, loaders = prepare_data(config)
    model = DiscreteFlowModel(**config["model"]).to(device)
    train(model, loaders, tokenizer.mask_token_id, device, config, output, resume=resume)


def learning_rate_sweep(config, device, output, rates):
    output.mkdir(parents=True, exist_ok=False)
    training = config["training"]
    schedule = training.get("lr_schedule", "constant")
    runs = []
    best = None
    for rate in rates:
        run = output / f"lr{rate}"
        trial = {**config, "training": {**training, "learning_rate": rate}}
        print(f"\nLearning rate {rate:g}: {run}", flush=True)
        try:
            train_run(trial, device, run)
        except FloatingPointError as error:
            print(f"Stopped {rate:g}: {error}", flush=True)
            runs.append({"learning_rate": rate, "status": "nonfinite"})
        else:
            scores = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            runs.append({
                "learning_rate": rate, "status": "completed",
                "selected_epoch": scores["selected_epoch"], "masked_dev_loss": scores["masked_dev_loss"],
            })
        completed = (row for row in runs if row["status"] == "completed")
        best = min(completed, key=lambda row: (row["masked_dev_loss"], row["learning_rate"]), default=None)
        with replace_file(output / "summary.json") as temporary:
            write_json(temporary, {
                "validation_masking": VALIDATION_MASKING,
                "lr_schedule": schedule,
                "warmup_updates": training.get("warmup_updates", 0),
                "min_lr_ratio": training.get("min_lr_ratio", 0.1) if schedule == "cosine" else 1.0,
                "max_grad_norm": training.get("max_grad_norm", 0),
                "runs": runs,
                "best": best,
            })
    if best is None:
        raise RuntimeError("No DFM learning-rate trial completed.")
    print(f"Best DFM learning rate {best['learning_rate']:g}: dev loss {best['masked_dev_loss']:.4f}", flush=True)


def load_standard_model(device):
    model_dir = REPO_ROOT / dfm.STANDARD_DFM_MODEL
    export = model_dir / "best_model"
    weights_path = export / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Fetch the standard DFM weights with git lfs pull: {weights_path}")
    weights = weights_path.read_bytes()
    if hashlib.sha256(weights).hexdigest() != dfm.STANDARD_DFM_SHA256:
        raise ValueError(f"Standard DFM weights do not match the retained cosine checkpoint: {weights_path}")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if (config["data"]["dataset_revision"], config["data"]["tokenizer_sha256"]) != (
        DATASET_REVISION, DEFAULT_TOKENIZER_SHA256["tokenizer.json"]
    ):
        raise ValueError("DFM export uses a different corpus revision or tokenizer.")
    architecture = json.loads((export / "config.json").read_text(encoding="utf-8"))
    model = DiscreteFlowModel(**architecture)
    model.load_state_dict(load(weights))
    return model.to(device).eval(), config


def export_pool(model, training, tokenizer, device, seed, output):
    model.eval()
    train_loader = DataLoader(training.dataset, batch_size=training.batch_size)
    shape = (len(training.dataset), model.position_embedding.num_embeddings)
    with staged_output(output) as stage:
        pool = np.lib.format.open_memmap(stage / "dfm_train.npy", mode="w+", dtype=np.int32, shape=shape)
        offset, changed = 0, 0
        # DFM generation progress logging
        import time
        started = time.monotonic()
        last_report = started
        print(f"DFM generation: {shape[0]:,} blocks total", flush=True)
        try:
            for real, generated in generate_batches(model, train_loader, tokenizer, device, seed,
                                                    batch_size=train_loader.batch_size):
                end = offset + len(real)
                pool[offset:end] = generated.cpu().numpy()
                changed += real.ne(generated).sum().item()
                offset = end
                now = time.monotonic()
                if offset == len(real) or now - last_report >= 60 or offset == shape[0]:
                    elapsed = now - started
                    rate = offset / max(elapsed, 1e-9)
                    eta = (shape[0] - offset) / max(rate, 1e-9)
                    print(
                        f"DFM: {offset:,}/{shape[0]:,} blocks "
                        f"({100 * offset / shape[0]:.1f}%) | "
                        f"elapsed {elapsed / 60:.1f} min | "
                        f"{rate:.2f} blocks/s | ETA {eta / 60:.1f} min",
                        flush=True,
                    )
                    last_report = now
            pool.flush()
        finally:
            del pool
        write_json(stage / "config.json", {
            "base_model": dfm.STANDARD_DFM_MODEL,
            "split": "train",
            "batch_size": train_loader.batch_size,
            "sampling_precision": str(model.token_embedding.weight.dtype).removeprefix("torch."),
            **dfm.standard_pool_sampling(seed),
        })
        write_json(stage / "summary.json", {
            "blocks": shape[0],
            "train_changed_token_rate": changed / math.prod(shape),
        })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train and select a DFM checkpoint.")
    train_parser.add_argument("--learning-rate", type=float, default=4.5e-4)
    train_parser.add_argument("--resume", action="store_true", help="Resume with the original settings.")
    lr_parser = commands.add_parser("lr-sweep", help="Train DFM candidates and rank them by development loss.")
    lr_parser.add_argument("--rates", type=float, nargs="+", default=LEARNING_RATES)
    for command in (train_parser, lr_parser):
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--max-epochs", type=int, default=20)
        command.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
        command.add_argument("--warmup-updates", type=int, default=2000, help="Linear warmup length in optimizer updates.")
        command.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine floor as a fraction of peak LR.")
        command.add_argument("--max-grad-norm", type=float, default=3.0, help="Global gradient norm cap (0 disables).")
        command.add_argument("--log-every-batches", type=int, default=0, help="Sample training loss and gradient norms.")
    sweep_parser = commands.add_parser("sweep", help="Measure sequential word infill on saved development blocks.")
    sweep_parser.add_argument("--mask-rates", type=float, nargs="+", default=(dfm.SELECTED_SAMPLING["mask_rate"],))
    sweep_parser.add_argument("--blocks", type=int, default=64)
    sweep_parser.add_argument("--offset", type=int, default=40)
    sweep_parser.add_argument("--replicates", type=int, choices=(1, 2, 3), default=2)
    pool_parser = commands.add_parser("generate", help="Infill training blocks with the standard cosine DFM.")
    pool_parser.add_argument("--seed", type=int, required=True, help="Use the same seed as the LM training run.")
    for command in (train_parser, lr_parser, sweep_parser, pool_parser):
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=64 if command is sweep_parser else 32)
        command.add_argument("--require-cuda", action="store_true", help="Exit if PyTorch cannot see CUDA.")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.command == "generate" and not 0 <= args.seed < 2**32:
        parser.error("Generation seed must be in the range 0 to 2**32 - 1.")
    if args.command == "sweep" and (
        args.blocks < 1 or args.offset < 0 or any(not 0 < rate <= 1 for rate in args.mask_rates)
    ):
        parser.error("Use positive block counts, a nonnegative offset, and mask rates in (0, 1].")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        parser.error("CUDA is required, but PyTorch cannot see a CUDA device.")
    resume = args.command == "train" and args.resume
    output = args.output_dir.resolve() if resume else unused_directory(args.output_dir)
    if args.command in ("train", "lr-sweep"):
        rates = (args.learning_rate,) if args.command == "train" else args.rates
        if not 0 <= args.seed < 2**32 or args.max_epochs < 1 or any(not 0 < rate < math.inf for rate in rates):
            parser.error("Provide positive training settings and a seed in the range 0 to 2**32 - 1.")
        if len(set(rates)) != len(rates):
            parser.error("Provide distinct learning rates.")
        if args.warmup_updates < 0 or not 0 <= args.min_lr_ratio <= 1:
            parser.error("Warmup must be nonnegative and the minimum LR ratio must be between zero and one.")
        if args.log_every_batches < 0:
            parser.error("The logging interval must be nonnegative.")
        if not 0 <= args.max_grad_norm < math.inf:
            parser.error("The gradient norm cap must be finite and nonnegative.")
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
                "learning_rate": rates[0],
                "max_epochs": args.max_epochs,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            },
        }
        if args.lr_schedule != "constant" or args.warmup_updates:
            config["training"].update(lr_schedule=args.lr_schedule, warmup_updates=args.warmup_updates)
            if args.lr_schedule == "cosine":
                config["training"]["min_lr_ratio"] = args.min_lr_ratio
        if args.log_every_batches:
            config["training"]["log_every_batches"] = args.log_every_batches
        if args.max_grad_norm:
            config["training"]["max_grad_norm"] = args.max_grad_norm
        if args.command == "train":
            train_run(config, device, output, resume=resume)
        else:
            learning_rate_sweep(config, device, output, rates)
        return

    if args.command == "sweep":
        from dfm.research.word_joint_sweep import run_sweep

        run_sweep(args, device, output)
        return

    model, config = load_standard_model(device)
    if device.type == "cuda":
        model.half()
    loader_config = {**config, "training": {**config["training"], "batch_size": args.batch_size}}
    tokenizer, loaders = prepare_data(loader_config, split_names=("train",))
    export_pool(model, loaders["train"], tokenizer, device, args.seed, output)


if __name__ == "__main__":
    main()
