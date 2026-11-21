import json
import math
from pathlib import Path

import torch
from torch.optim import AdamW


class Trainer:
  def __init__(self, model, train_loader, val_loader, config, output_dir, *, tokenizer=None):
    self.train_loader = train_loader
    self.val_loader = val_loader
    self.config = config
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
    self.start_epoch = 0

    self.output_dir = Path(output_dir)
    self.output_dir.mkdir(parents=True, exist_ok=True)

    config_path = self.output_dir / "config.json"
    with open(config_path, "w") as file:
      json.dump(self.config, file, indent=2)

  def save_checkpoint(self, filename, epoch, train_loss, val_loss):
    checkpoint = {
      "model": self.model.state_dict(),
      "model_config": self.model.config.to_dict(),
      "optimizer": self.optimizer.state_dict(),
      "config": self.config,
      "next_epoch": epoch + 1,
      "global_step": self.global_step,
      "train_loss": train_loss,
      "val_loss": val_loss,
      "best_val_loss": self.best_val_loss,
      "epochs_without_improvement": self.epochs_without_improvement,
    }
    path = self.output_dir / filename
    temporary_path = path.with_suffix(".tmp")

    try:
      torch.save(checkpoint, temporary_path)
      temporary_path.replace(path)
    finally:
      temporary_path.unlink(missing_ok=True)

  def load_checkpoint(self, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    self.model.load_state_dict(checkpoint["model"])
    self.optimizer.load_state_dict(checkpoint["optimizer"])

    self.start_epoch = checkpoint["next_epoch"]
    self.global_step = checkpoint["global_step"]
    self.best_val_loss = checkpoint["best_val_loss"]
    self.epochs_without_improvement = (checkpoint["epochs_without_improvement"])

    self.optimizer.zero_grad(set_to_none=True)
    self.model.train()

    print(
        f"Loaded {path}. "
        f"Resuming at epoch {self.start_epoch + 1}, "
        f"optimizer step {self.global_step}."
    )

  def _next_token_loss(self, batch):
    batch = batch.to(self.device)
    inputs = batch
    if self.replacement_rate and self.model.training:
      draws = torch.rand(batch.shape, device=self.device, generator=self.replacement_rng)
      choices = torch.randint(
          len(self.replacement_ids), batch.shape, device=self.device, generator=self.replacement_rng,
      )
      inputs = torch.where(draws < self.replacement_rate, self.replacement_ids[choices], batch)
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

        self.optimizer.step()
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
    for epoch in range(self.start_epoch, self.max_epochs):
      train_loss = self.train_one_epoch()
      val_loss = self.evaluate()

      if val_loss < self.best_val_loss:
        self.best_val_loss = val_loss
        self.epochs_without_improvement = 0
        self.save_checkpoint(best_checkpoint, epoch, train_loss, val_loss)
      else:
        self.epochs_without_improvement += 1

      metrics = {
        "epoch": epoch + 1,
        "optimizer_updates": self.global_step,
        "train_loss": train_loss,
        "real_dev_loss": val_loss,
      }
      with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(metrics) + "\n")
      print(f"Epoch {epoch + 1}: train loss {train_loss:.4f}, dev loss {val_loss:.4f}", flush=True)

      if self.epochs_without_improvement >= self.early_stopping_patience:
        print("Stopping: validation loss has stopped improving.")
        break
        



