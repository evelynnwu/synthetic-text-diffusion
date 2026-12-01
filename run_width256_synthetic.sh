#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
source /opt/pytorch/bin/activate
export PYTHONUNBUFFERED=1

ARCHIVE22="$HOME/dfm_pool_seed22.tar.gz"
ARCHIVE11_33="$HOME/dfm_pools_seed11_33.tar.gz"

for archive in "$ARCHIVE22" "$ARCHIVE11_33"; do
  [[ -f "$archive" ]] || {
    echo "Missing archive: $archive"
    exit 1
  }
done

mkdir -p dfm/data results
export POOL_ROOT
POOL_ROOT="$(mktemp -d "$PWD/dfm/data/uploaded_pools_XXXXXX")"

export RUN_ROOT
RUN_ROOT="$(mktemp -d "$PWD/results/width256_synthetic_$(date +%Y%m%d_%H%M%S)_XXXXXX")"

exec > >(tee "$RUN_ROOT/training.log") 2>&1
echo "Extracting pools into: $POOL_ROOT"
echo "Saving results into: $RUN_ROOT"

mkdir -p "$POOL_ROOT/archive22" "$POOL_ROOT/archive11_33"
tar -xzf "$ARCHIVE22" -C "$POOL_ROOT/archive22"
tar -xzf "$ARCHIVE11_33" -C "$POOL_ROOT/archive11_33"

# Find and validate all three pools before training.
python - <<'PY'
import json
import os
import shutil
from pathlib import Path

import torch
from dfm import standard_pool_sampling
from gpt2LM.data import load_tokenizer, DEFAULT_TOKENIZER_PATH
from gpt2LM.mixed_data import dfm_pool_sampling, load_synthetic_blocks

assert torch.cuda.is_available(), "CUDA is unavailable."
assert torch.cuda.is_bf16_supported(), "BF16 is unavailable."
print("GPU:", torch.cuda.get_device_name(0))

root = Path(os.environ["POOL_ROOT"])
output = Path(os.environ["RUN_ROOT"])
tokenizer = load_tokenizer(DEFAULT_TOKENIZER_PATH)
pools = {}

for path in sorted(root.rglob("dfm_train.npy")):
    if "__MACOSX" in path.parts:
        continue

    config_path = path.with_name("config.json")
    assert config_path.is_file(), f"Missing metadata: {config_path}"
    config = json.loads(config_path.read_text())
    seed = config.get("seed")

    if seed not in (11, 22, 33):
        continue

    assert seed not in pools, f"Multiple pools found for seed {seed}."
    assert dfm_pool_sampling(path) == standard_pool_sampling(seed), (
        f"Recipe mismatch for seed {seed}: {path}. "
        "Use the code branch matching the pool recipe; do not alter metadata."
    )

    blocks = load_synthetic_blocks(
        path, 128, len(tokenizer),
        forbidden_ids=(tokenizer.mask_token_id, tokenizer.pad_token_id),
    )
    pools[seed] = path
    print(f"Verified seed {seed}: shape={blocks.shape}, path={path}")

    metadata = output / "pool_metadata" / f"seed{seed}"
    metadata.mkdir(parents=True)
    shutil.copy2(config_path, metadata / "config.json")
    summary = path.with_name("summary.json")
    if summary.is_file():
        shutil.copy2(summary, metadata / "summary.json")

assert set(pools) == {11, 22, 33}, (
    f"Expected seeds 11, 22, 33; found {sorted(pools)}. "
    "Check the archive contents."
)

with (output / "pools.tsv").open("w") as file:
    for seed in (11, 22, 33):
        file.write(f"{seed}\t{pools[seed]}\n")
PY

git rev-parse HEAD > "$RUN_ROOT/code_commit.txt"
python -m pip freeze > "$RUN_ROOT/environment.txt"

while IFS=$'\t' read -r seed pool; do
  sha256sum "$pool" \
    > "$RUN_ROOT/pool_metadata/seed${seed}/array_sha256.txt"

  for percent in 30 50 70; do
    echo "=== Width 256 | seed $seed | synthetic ${percent}% ==="

    python -m gpt2LM.train \
      --width 256 \
      --seed "$seed" \
      --synthetic "$pool" \
      --synthetic-percent "$percent" \
      --output-dir "$RUN_ROOT/width256_seed${seed}_synth${percent}"
  done
done < "$RUN_ROOT/pools.tsv"

echo "All nine pretraining runs completed."
echo "Results: $RUN_ROOT"
