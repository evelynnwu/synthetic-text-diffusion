import json
import math
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


def learning_rate_factor(warmup_updates, total_updates, schedule, min_ratio):
  """Scale the peak learning rate: linear warmup, then constant or cosine decay to min_ratio."""
  if schedule not in ("constant", "cosine"):
    raise ValueError("lr_schedule must be 'constant' or 'cosine'.")

  def factor(update):
    if update < warmup_updates:
      return (update + 1) / warmup_updates
    if schedule == "constant":
      return 1.0
    progress = min(1.0, (update - warmup_updates) / max(1, total_updates - warmup_updates))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

  return factor


class Trainer:
  def __init__(self, model, train_loader, val_loader, config, output_dir, *, tokenizer=None):
    self.train_loader = train_loader
    self.val_loader = val_loader
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.model = model.to(self.device)

    training = config["training"]

    self.optimizer = AdamW(
      self.model.parameters(),
      lr=training["learning_rate"],
      weight_decay = training["weight_decay"],
    )
    self.gradient_accumulation_steps = training["gradient_accumulation_steps"]
    self.max_epochs = training["max_epochs"]
    # Optional schedule and clipping; omitting them keeps the original constant-rate recipe.
    self.max_grad_norm = training.get("max_grad_norm")
    self.bf16 = training.get("bf16", False)
    total_updates = self.max_epochs * math.ceil(len(train_loader) / self.gradient_accumulation_steps)
    self.scheduler = LambdaLR(self.optimizer, learning_rate_factor(
        training.get("warmup_updates", 0),
        total_updates,
        training.get("lr_schedule", "constant"),
        training.get("min_learning_rate", training["learning_rate"]) / training["learning_rate"],
    ))
    self.early_stopping_patience = training["early_stopping_patience"]
    self.replacement_rate = config.get("data", {}).get("random_replacement_rate", 0)
    if self.replacement_rate:
      special_ids = set(tokenizer.all_special_ids)
      self.replacement_ids = torch.tensor(
          [index for index in range(len(tokenizer)) if index not in special_ids],
          device=self.device,
      )
      self.replacement_rng = torch.Generator(device=self.device).manual_seed(training["seed"])

    self.best_val_loss = float("inf")
    self.epochs_without_improvement = 0
    self.global_step = 0

    self.output_dir = Path(output_dir)
    self.output_dir.mkdir(parents=True, exist_ok=True)

    config_path = self.output_dir / "config.json"
    run_config = {**config, "training": {**training, "optimizer": type(self.optimizer).__name__}}
    with open(config_path, "w") as file:
      json.dump(run_config, file, indent=2)

  def save_checkpoint(self, filename, epoch, val_loss):
    checkpoint = {
      "model": self.model.state_dict(),
      "epoch": epoch,
      "val_loss": val_loss,
    }
    path = self.output_dir / filename
    temporary_path = path.with_suffix(".tmp")

    try:
      torch.save(checkpoint, temporary_path)
      temporary_path.replace(path)
    finally:
      temporary_path.unlink(missing_ok=True)

  def _next_token_loss(self, batch):
    batch = batch.to(self.device)
    inputs = batch
    if self.replacement_rate and self.model.training:
      draws = torch.rand(batch.shape, device=self.device, generator=self.replacement_rng)
      choices = torch.randint(
          len(self.replacement_ids), batch.shape, device=self.device, generator=self.replacement_rng,
      )
      inputs = torch.where(draws < self.replacement_rate, self.replacement_ids[choices], batch)
    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
      loss = self.model(input_ids=inputs, labels=batch).loss
    # Each length-L sequence provides L-1 next-token targets.
    num_tokens = batch.shape[0] * (batch.shape[1] - 1)
    return loss, num_tokens

  def train_one_epoch(self):
    self.model.train()
    self.optimizer.zero_grad(set_to_none=True)

    accumulation_steps = self.gradient_accumulation_steps
    if accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive.")

    total_loss = 0.0
    total_tokens = 0
    accumulated_tokens = 0
    num_batches = len(self.train_loader)

    for batch_index, batch in enumerate(self.train_loader, start=1):
      loss, num_tokens = self._next_token_loss(batch)
      loss_value = loss.item()
      if not math.isfinite(loss_value):
        raise FloatingPointError(f"Non-finite training loss at batch {batch_index}.")

      # Accumulate summed gradients; normalize before the update.
      (loss * num_tokens).backward()
      accumulated_tokens += num_tokens

      total_loss += loss_value * num_tokens
      total_tokens += num_tokens

      update_now = (
          batch_index % accumulation_steps == 0
          or batch_index == num_batches
      )

      if update_now:
        # Convert summed gradients into an average per target token.
        for parameter in self.model.parameters():
          if parameter.grad is not None:
            parameter.grad.div_(accumulated_tokens)

        if self.max_grad_norm:
          torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

        self.global_step += 1
        accumulated_tokens = 0

    if total_tokens == 0:
      raise ValueError("Training loader contained no prediction targets.")

    return total_loss / total_tokens

  def evaluate(self, loader=None):
    loader = self.val_loader if loader is None else loader
    self.model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
      for batch in loader:
        loss, num_tokens = self._next_token_loss(batch)
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens

    if total_tokens == 0:
      raise ValueError("Evaluation loader contained no prediction targets.")
    if not math.isfinite(total_loss):
      raise FloatingPointError("Non-finite evaluation loss.")

    return total_loss / total_tokens

  def fit(self, best_checkpoint):
    for epoch in range(1, self.max_epochs + 1):
      started = time.perf_counter()
      train_loss = self.train_one_epoch()
      val_loss = self.evaluate()
      seconds = time.perf_counter() - started

      if val_loss < self.best_val_loss:
        self.best_val_loss = val_loss
        self.epochs_without_improvement = 0
        self.save_checkpoint(best_checkpoint, epoch, val_loss)
      else:
        self.epochs_without_improvement += 1

      metrics = {
        "epoch": epoch,
        "optimizer_updates": self.global_step,
        "train_loss": train_loss,
        "real_dev_loss": val_loss,
        "epoch_seconds": round(seconds, 1),
      }
      with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(metrics) + "\n")
      print(f"Epoch {epoch}: train loss {train_loss:.4f}, dev loss {val_loss:.4f} ({seconds:.0f}s)", flush=True)

      if self.epochs_without_improvement >= self.early_stopping_patience:
        print("Stopping: validation loss has stopped improving.")
        break
        



