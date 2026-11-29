import hashlib
import itertools
import tempfile
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = "BabyLM-community/BabyLM-2026-Strict-Small"
DATASET_REVISION = "c92ab16b4f08858304b0815706065b3354d8fc0a"
# Digest of the pinned corpus as ordered, length-prefixed nonblank UTF-8 lines.
DATASET_TEXT_SHA256 = "7a45bcca72307d23d621637a8b1205bc6646346b0cfb16bc0e48cac0ae824583"
DEFAULT_TOKENIZER_PATH = "tokenizer"
DEFAULT_TOKENIZER_SHA256 = {
    "tokenizer.json": "d23b5cdcd616c644982fc3eba7a0d76a5709c1abb4b773261c7bff8db970094a",
    "tokenizer_config.json": "e860fb4a155eb66443cc6badc3922602b9ef69eacea62e0c4c7b6fba64cbec00",
}
LEGACY_TOKENIZER_PATH = "tokenizer/babylm_bpe_8k.json"
DEFAULT_CACHE_DIR = "data/gpt2"


def _repo_path(path):
  path = Path(path)
  return path if path.is_absolute() else REPO_ROOT / path


def _verify_tokenizer_file(path, expected_sha256):
  source = path.read_bytes().replace(b"\r\n", b"\n")
  if hashlib.sha256(source).hexdigest() != expected_sha256:
    raise ValueError(f"The bundled BabyLM tokenizer has changed: {path}")


def load_tokenizer(path=DEFAULT_TOKENIZER_PATH):
  tokenizer_path = _repo_path(path)
  shared_tokenizer = _repo_path(DEFAULT_TOKENIZER_PATH)
  default_paths = (shared_tokenizer.resolve(), _repo_path(LEGACY_TOKENIZER_PATH).resolve())
  if tokenizer_path.resolve() in default_paths:
    for name, sha256 in DEFAULT_TOKENIZER_SHA256.items():
      _verify_tokenizer_file(shared_tokenizer / name, sha256)
    tokenizer_path = shared_tokenizer / "tokenizer.json"
  elif tokenizer_path.suffix != ".json":
    source = tokenizer_path if tokenizer_path.is_dir() else path
    return AutoTokenizer.from_pretrained(source)
  return PreTrainedTokenizerFast(
    tokenizer_file=str(tokenizer_path), pad_token="[PAD]", mask_token="[MASK]", eos_token="[EOS]",
  )


def _update_text_hash(digest, lines):
  for line in lines:
    encoded = line.encode("utf-8")
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)

class TextSplit:
  """Read selected contiguous chunks from the disk-backed text column on demand."""

  def __init__(self, dataset, ranges):
    self.dataset = dataset
    self.ranges = ranges

  def __iter__(self):
    for start, stop in self.ranges:
      for first in range(start, stop, 1024):
        yield from (line for line in self.dataset[first:min(first + 1024, stop)]["text"] if line.strip())


def load_babylm_splits(val_fraction=0.05, test_fraction=0.05, chunk_lines=1000, seed=0, dataset_name=DATASET):
  """Verify the corpus in chunks and assign contiguous nonblank lines to splits."""
  if chunk_lines < 1:
    raise ValueError("Text chunk size must be positive.")
  revision = DATASET_REVISION if dataset_name == DATASET else None
  dataset = load_dataset(dataset_name, revision=revision, keep_in_memory=False)["train"]
  bounds, line_count = [0], 0
  digest = hashlib.sha256() if revision is not None else None
  for start in range(0, len(dataset), 1024):
    for index, line in enumerate(dataset[start:start + 1024]["text"], start=start):
      if not line.strip():
        continue
      line_count += 1
      if digest is not None:
        _update_text_hash(digest, (line,))
      if line_count % chunk_lines == 0:
        bounds.append(index + 1)
  if line_count % chunk_lines:
    bounds.append(len(dataset))
  if revision is not None:
    # Hugging Face can fall back to another cached revision when offline.
    if digest.hexdigest() != DATASET_TEXT_SHA256:
      raise ValueError(
        f"Loaded BabyLM text or row order differs from pinned revision {revision}. "
        "Refresh the dataset cache and retry."
      )
  num_chunks = len(bounds) - 1
  num_val = max(1, int(num_chunks * val_fraction))
  num_test = max(1, int(num_chunks * test_fraction))
  if num_chunks <= num_val + num_test:
    raise ValueError("Not enough text chunks for nonempty train, val, and test splits.")
  
  rand = np.random.default_rng(seed).permutation(num_chunks)
  split_of = {c: "train" for c in rand[num_val + num_test:]}
  split_of.update({c: "val" for c in rand[:num_val]})
  split_of.update({c: "test" for c in rand[num_val:num_val + num_test]})
  ranges = {"train": [], "val": [], "test": []}
  for c in range(num_chunks):
    ranges[split_of[c]].append((bounds[c], bounds[c + 1]))
  return {name: TextSplit(dataset, selected) for name, selected in ranges.items()}

# Convert one text split into fixed-length token blocks,
# loading a matching cache when available and saving the blocks otherwise.
def load_babylm_blocks(tokenizer, lines, seq_len, cache_dir, split_name):
  digest = hashlib.sha256()
  digest.update(f"babylm-packing-v1:{seq_len}:{tokenizer.eos_token_id}".encode())
  digest.update(tokenizer.backend_tokenizer.to_str().encode("utf-8"))
  _update_text_hash(digest, lines)
  cache_path = _repo_path(cache_dir) / f"{split_name}_{digest.hexdigest()}.npy"
  if cache_path.exists():
      return np.load(cache_path, mmap_mode="r", allow_pickle=False)

  cache_path.parent.mkdir(parents=True, exist_ok=True)
  # Atomic replacement prevents another run from reading a partially written cache.
  file = tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix=".npy", delete=False)
  temp_path = Path(file.name)
  try:
    with file, tempfile.TemporaryFile(dir=cache_path.parent) as packed:
      # Spool tokens to disk until the complete block count is known.
      iterator = iter(lines)
      token_count = 0
      while batch := list(itertools.islice(iterator, 1024)):
        ids = tokenizer(batch, add_special_tokens=False, truncation=False, padding=False)["input_ids"]
        tokens = np.fromiter(itertools.chain.from_iterable(row + [tokenizer.eos_token_id] for row in ids),
                             dtype=np.int32)
        tokens.tofile(packed)
        token_count += len(tokens)
      num_blocks = token_count // seq_len
      if num_blocks == 0:
        raise ValueError(f"The {split_name} split has fewer than {seq_len} tokens.")
      np.lib.format.write_array_header_1_0(file, {
        "descr": np.lib.format.dtype_to_descr(np.dtype(np.int32)), "fortran_order": False,
        "shape": (num_blocks, seq_len),
      })
      remaining = num_blocks * seq_len * np.dtype(np.int32).itemsize
      packed.seek(0)
      while remaining:
        payload = packed.read(min(remaining, 1024 * 1024))
        if not payload:
          raise EOFError("The packed token stream ended before its recorded block count.")
        file.write(payload)
        remaining -= len(payload)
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


def prepare_data(config, *, tokenizer=None, split_names=("train", "val", "test")):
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
    for name in split_names:
        blocks = load_babylm_blocks(
            tokenizer, splits[name], seq_len, data_config.get("cache_dir", DEFAULT_CACHE_DIR), name,
        )
        # Keep data order independent of random draws during model construction.
        generator = torch.Generator().manual_seed(config["training"]["seed"])
        loaders[name] = DataLoader(
            TokenBlockDataset(blocks), batch_size=batch_size,
            shuffle=(name == "train"), drop_last=False,
            num_workers=data_config.get("num_workers", 0), generator=generator,
        )
    return tokenizer, loaders
