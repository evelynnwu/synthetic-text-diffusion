import json
from pathlib import Path

from transformers import set_seed

from .data import prepare_data
from .model import build_model
from .trainer import Trainer


PACKAGE_DIR = Path(__file__).resolve().parent


def main():
  # 1. Read experiment settings.
  config_path = PACKAGE_DIR / "configs" / "model256.json"
  with config_path.open() as f:
    config = json.load(f)

  # 2. Load the tokenizer and prepared data.
  tokenizer, loaders = prepare_data(config)

  # 3. Construct the randomly initialized model.
  set_seed(config["training"]["seed"])
  model = build_model(config, tokenizer)

  # 4. Give this run its own output directory.
  width = config["model"]["n_embd"]
  seed = config["training"]["seed"]
  output_dir = PACKAGE_DIR / "results" / f"width{width}_seed{seed}"

  # 5. Start training.
  trainer = Trainer(
    model=model,
    train_loader=loaders["train"],
    val_loader=loaders["val"],
    config=config,
    output_dir=output_dir,
  )
  trainer.fit()


if __name__ == "__main__":
  main()