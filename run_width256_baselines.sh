#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
source /opt/pytorch/bin/activate
export PYTHONUNBUFFERED=1

RUN_ROOT="results/width256_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_ROOT"
exec > >(tee "$RUN_ROOT/training.log") 2>&1

echo "Results: $RUN_ROOT"
git rev-parse HEAD > "$RUN_ROOT/code_commit.txt"

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is unavailable."
assert torch.cuda.is_bf16_supported(), "GPU does not support BF16."
print("GPU:", torch.cuda.get_device_name(0))
PY

for seed in 11 22 33; do
  echo "=== Real-only: width 256, seed $seed ==="
  python -m gpt2LM.train \
    --width 256 \
    --seed "$seed" \
    --output-dir "$RUN_ROOT/width256_seed${seed}_real"

  echo "=== Random replacement: width 256, seed $seed ==="
  python -m gpt2LM.train \
    --width 256 \
    --seed "$seed" \
    --random-replacement \
    --output-dir "$RUN_ROOT/width256_seed${seed}_random15"
done

echo "All six runs completed. Results: $RUN_ROOT"
