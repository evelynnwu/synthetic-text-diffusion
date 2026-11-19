import hashlib
import itertools
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = "BabyLM-community/BabyLM-2026-Strict-Small"
DEFAULT_TOKENIZER_PATH = "tokenizer/babylm_bpe_8k.json"
DEFAULT_CACHE_DIR = "data/gpt2"


def _repo_path(path):
  path = Path(path)
  return path if path.is_absolute() else REPO_ROOT / path


# A .json path loads a tokenizer from custom_tokenizer.py; anything else is a Hub name (e.g. "gpt2").
def load_tokenizer(path=DEFAULT_TOKENIZER_PATH):
  if not str(path).endswith(".json"):
    return AutoTokenizer.from_pretrained(path)
  return PreTrainedTokenizerFast(tokenizer_file=str(_repo_path(path)), pad_token="[PAD]", mask_token="[MASK]", eos_token="[EOS]",)

# Split raw lines into train/val/test before tokenization, so the tokenizer sees train only.
# Whole chunks of contiguous lines go to one split, so a passage doesn't leak across splits;
# chunks are drawn over the whole corpus, so every source shows up in every split.
def load_babylm_splits(val_fraction=0.05, test_fraction=0.05, chunk_lines=1000, seed=0,dataset_name=DATASET,):
  ds = load_dataset(dataset_name)["train"]
  lines = [line for line in ds["text"] if line.strip()]
  num_chunks = math.ceil(len(lines) / chunk_lines)
  num_val = max(1, int(num_chunks * val_fraction))
  num_test = max(1, int(num_chunks * test_fraction))
  if num_chunks <= num_val + num_test:
    raise ValueError("Not enough text chunks for nonempty train, val, and test splits.")
  
  rand = np.random.default_rng(seed).permutation(num_chunks)
  split_of = {c: "train" for c in rand[num_val + num_test:]}
  split_of.update({c: "val" for c in rand[:num_val]})
  split_of.update({c: "test" for c in rand[num_val:num_val + num_test]})
  splits = {"train": [], "val": [], "test": []}

  for c in range(num_chunks):
    splits[split_of[c]].extend(lines[c * chunk_lines:(c + 1) * chunk_lines])
  return splits

# Convert one text split into fixed-length token blocks,
# loading a matching cache when available and saving the blocks otherwise.
def load_babylm_blocks(tokenizer, lines, seq_len, cache_dir, split_name):
  digest = hashlib.sha256()
  digest.update(f"babylm-packing-v1:{seq_len}:{tokenizer.eos_token_id}".encode())
  digest.update(tokenizer.backend_tokenizer.to_str().encode("utf-8"))
  for line in lines:
    encoded = line.encode("utf-8")
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)
  cache_path = _repo_path(cache_dir) / f"{split_name}_{digest.hexdigest()}.npy"
  if cache_path.exists():
      return np.load(cache_path, mmap_mode="r", allow_pickle=False)

  # Tokenize in batches rather than building Python token lists for the full corpus.
  pieces = []
  for start in range(0, len(lines), 1024):
      ids = tokenizer(lines[start:start + 1024], add_special_tokens=False,
        truncation=False, padding=False,)["input_ids"]
      pieces.append(np.fromiter(
            itertools.chain.from_iterable(row + [tokenizer.eos_token_id] for row in ids),
            dtype=np.int32,))
  stream = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int32)
  num_blocks = len(stream) // seq_len
  if num_blocks == 0:
    raise ValueError(f"The {split_name} split has fewer than {seq_len} tokens.")
  blocks = stream[:num_blocks * seq_len].reshape(num_blocks, seq_len)
  cache_path.parent.mkdir(parents=True, exist_ok=True)
  # Atomic replacement prevents another run from reading a partially written cache.
  file = tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix=".npy", delete=False)
  temp_path = Path(file.name)
  try:
    with file:
      np.save(file, blocks, allow_pickle=False)
    try:
      temp_path.replace(cache_path)
    except PermissionError:
      # On Windows, a competing reader can hold the identical cache open.
      if not cache_path.exists():
        raise
  finally:
    temp_path.unlink(missing_ok=True)
  return np.load(cache_path, mmap_mode="r", allow_pickle=False)


class TokenBlockDataset(Dataset):
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        return torch.from_numpy(self.blocks[index].astype(np.int64))


def prepare_data(config, *, tokenizer=None):
    data_config = config["data"]
    seq_len = data_config["seq_len"]
    batch_size = config["training"]["batch_size"]
    if tokenizer is None:
        tokenizer = load_tokenizer(data_config.get("tokenizer_path", DEFAULT_TOKENIZER_PATH))
    
    splits = load_babylm_splits(
        dataset_name=data_config["dataset_name"],
        val_fraction=data_config["val_fraction"],
        test_fraction=data_config["test_fraction"],
        seed=data_config["split_seed"],
        chunk_lines=data_config.get("chunk_lines", 1000),
    )
    
    loaders = {}
    for name, lines in splits.items():
        blocks = load_babylm_blocks(
            tokenizer, lines, seq_len, data_config.get("cache_dir", DEFAULT_CACHE_DIR), name,
        )
        # Keep data order independent of random draws during model construction.
        generator = torch.Generator().manual_seed(config["training"]["seed"])
        loaders[name] = DataLoader(
            TokenBlockDataset(blocks), batch_size=batch_size,
            shuffle=(name == "train"), drop_last=False,
            num_workers=data_config.get("num_workers", 0), generator=generator,
        )
    return tokenizer, loaders
