#!/usr/bin/env bash
# Rerun all 60 v2 QQP fine-tunes with epochs selected by development balanced accuracy.
# Safe to rerun: finished runs are skipped. Pass --only width512 to limit the batch.
set -euo pipefail

cd "$(dirname "$0")"
source /opt/pytorch/bin/activate
export PYTHONUNBUFFERED=1

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is unavailable."
print("GPU:", torch.cuda.get_device_name(0))
PY

mkdir -p gpt2LM/results_v2_reselect
LOG="gpt2LM/results_v2_reselect/training_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1

git rev-parse HEAD > gpt2LM/results_v2_reselect/code_commit.txt
python -m pip freeze > gpt2LM/results_v2_reselect/environment.txt

python -m gpt2LM.research.qqp_reselect run "$@"
python -m gpt2LM.research.qqp_reselect summarize
echo "Log: $LOG"
