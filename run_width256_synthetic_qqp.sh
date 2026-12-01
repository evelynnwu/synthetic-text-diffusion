#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
source /opt/pytorch/bin/activate
export PYTHONUNBUFFERED=1

PRETRAIN_ROOT="gpt2LM/results/width256"

# Verify all nine completed exports before starting.
for seed in 11 22 33; do
  for percent in 30 50 70; do
    model="$PRETRAIN_ROOT/synth${percent}/seed${seed}/pretrain"

    for file in summary.json best_model/config.json best_model/model.safetensors; do
      [[ -f "$model/$file" ]] || {
        echo "Missing file: $model/$file"
        exit 1
      }
    done
  done
done

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is unavailable."
print("GPU:", torch.cuda.get_device_name(0))
PY

mkdir -p results
QQP_ROOT="$(mktemp -d "$PWD/results/qqp256_synthetic_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
exec > >(tee "$QQP_ROOT/training.log") 2>&1

echo "Pretraining source: $PRETRAIN_ROOT"
echo "QQP results: $QQP_ROOT"

printf '%s\n' "$PRETRAIN_ROOT" > "$QQP_ROOT/pretraining_source.txt"
git rev-parse HEAD > "$QQP_ROOT/code_commit.txt"
python -m pip freeze > "$QQP_ROOT/environment.txt"

for seed in 11 22 33; do
  for percent in 30 50 70; do
    name="width256_seed${seed}_synth${percent}"
    echo "=== QQP: $name ==="

    python -m gpt2LM.qqp \
      --model "$PRETRAIN_ROOT/synth${percent}/seed${seed}/pretrain" \
      --seed "$seed" \
      --output-dir "$QQP_ROOT/$name"
  done
done

echo "All nine QQP runs completed."
echo "Results: $QQP_ROOT"
