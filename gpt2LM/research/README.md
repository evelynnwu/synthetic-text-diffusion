# GPT-2 pretraining sweeps

- [Original real-only learning-rate study](learning_rates/) contains the seed-11 grid for widths 256, 320, and 384, including the interrupted width-384 trial.
- [Follow-up learning-rate sweep](learning_rates_v2/) contains the higher-rate real-only trials and the random-replacement and synthetic mixing trials. Its run index links directly to the retained logs whenever a trial supplied a selected checkpoint.
- [Gradient-clipping retries](learning_rates_v2/clipping_rechecks.json) records the higher clipping threshold trials, their dev-loss comparisons, and the cancelled width-256 jobs.

[Selected pretraining results](../results_v2/) contains the per-seed configs, epoch metrics, checkpoint summaries, and the `model-weights-v2` asset manifest.

## Peak LR by width

![Completed seed-11 peak learning rates and proposed width-512 trials](width_lr_coverage.png)

The table gives the best completed peak LR by lowest seed-11 real-text development loss. Rates are in units of `1e-3`. The rankings use the standard clip norm of 1.0 and include completed early stops under the 20-epoch cap. Each measured width-512 v1 condition used the common peak of 1.1.

| Data | Width 256 | Width 320 | Width 384 | Width 512 v1 | Width 512 next |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real only | 3.92 | 3.5 | 1.5 | 1.1 | **0.8** |
| Random replacement (15%) | 3.92 | 2.5 | 1.5 | 1.1 | **1.4** |
| Synthetic 30% | 4.508 | 4.375 | 2.3805 | 1.1 | **1.75** |
| Synthetic 50% | 3.92 | 2.5 | 1.8 | 1.1 | **1.3** |
| Synthetic 70% | 3.92 | 2.5 | 2.737575 | Missing | **2.0** |

Regenerate the figure from the archived configs and summaries with `python gpt2LM/research/plot_lr_coverage.py`. The trial grids varied across widths and data conditions.

## Width-512 AWS run plan

Run five new candidates and the missing synthetic-70% baseline on seed 11. Keep the current selections at widths 256, 320, and 384 for this round. Each of those widths already has completed LR comparisons for all five data types. Width 512 has four single-rate baselines and the largest coverage gap.

| Seed-11 condition | v1 best dev loss at `1.1e-3` | Trial peak LR | Cosine floor | Why try it |
| --- | ---: | ---: | ---: | --- |
| `real` | 2.997566 | `8e-4` | `8e-5` | Check a slower schedule under the same budget. The baseline peaked at epoch 12 and stopped at 15. |
| `random15` | 3.008137 | `1.4e-3` | `1.4e-4` | Probe a modest increase. The baseline was still improving at epoch 20, and the two closest width-384 rates gave nearly identical losses. |
| `synth30` | 2.975008 | `1.75e-3` | `1.75e-4` | Test near the width-384 winning synthetic-to-real peak ratio of 1.59, applied to the width-512 shared peak. |
| `synth50` | 3.011578 | `1.3e-3` | `1.3e-4` | Test near the width-384 winning ratio of 1.20. |
| `synth70` | Missing | `2e-3` | `2e-4` | Test near the width-384 winning ratio of 1.83. Run its `1.1e-3` baseline first so this condition has a matched comparison. |

### Stage 1 · Seed 11

Use the project CloudShell profile in `us-east-2` and a single On-Demand SageMaker `ml.g6.2xlarge` (L4). Package the merged pretraining code, shared tokenizer, pinned BabyLM corpus cache, and released seed-11 DFM pool. Use run-specific S3 input, output, and checkpoint prefixes. Record the Git SHA, image and package versions, GPU, and pool checksum. Verify the seed-11 pool array against the released SHA-256 `b0a8a37bd53994b1c2da16b539dcd27de3e95f2870ced635d5c2e44e32566ee8` and include its `config.json` and `summary.json`. [SageMaker profile](../../EC2.md#sagemaker-training) · [Released DFM pools](https://github.com/evelynnwu/synthetic-text-diffusion/releases/tag/pools-width320)

Use the merged width-512 recipe with AdamW, effective batch 128, bfloat16, 500 warmup updates, cosine decay, global clip norm 1.0, a 20-epoch cap, and patience 3. Keep the pinned data split and the three mixture shares. At the archived width-512 rate of about 193 seconds per epoch, allow about **6.4 GPU-hours** for six full runs plus staging and export. Use an **8-hour** job limit and save each successful run to the S3-backed checkpoint directory as it completes so a retry can start with unfinished rows. [Width-512 recipe](../configs/model512.json)

Run this from the bundle root inside the training container. Set the SageMaker checkpoint local path to `/opt/ml/checkpoints`.

```bash
set -euo pipefail
stage=/opt/ml/model/width512-lr-seed11
completed=/opt/ml/checkpoints/width512-lr-seed11
pool=dfm/data/pool_cosine32_seed11/dfm_train.npy
mkdir -p "$stage" "$completed"

while read -r condition peak floor; do
  args=()
  case "$condition" in
    real) ;;
    random15) args=(--random-replacement) ;;
    synth30|synth50|synth70) args=(--synthetic "$pool" --synthetic-percent "${condition#synth}") ;;
    *) exit 2 ;;
  esac
  run="$condition-lr$peak"
  if [[ -f "$completed/$run.tar" ]]; then
    tar -xf "$completed/$run.tar" -C "$stage"
    continue
  fi
  python -u -m gpt2LM.train --width 512 --seed 11 \
    --learning-rate "$peak" --min-learning-rate "$floor" "${args[@]}" \
    --output-dir "$stage/$run"
  tar -cf "$completed/$run.tar.tmp" -C "$stage" "$run"
  mv "$completed/$run.tar.tmp" "$completed/$run.tar"
done <<'RUNS'
synth70 1.1e-3 1.1e-4
real 8e-4 8e-5
random15 1.4e-3 1.4e-4
synth30 1.75e-3 1.75e-4
synth50 1.3e-3 1.3e-4
synth70 2e-3 2e-4
RUNS
```

### Stage 2 · Replicate winners and publish

1. Verify each export against its config and epoch log. The selected epoch must match the minimum finite `real_dev_loss`, with the expected 18,960-update cap and matching pool for mixed runs. Compare full-precision dev loss with the matched seed-11 baseline. A strict improvement qualifies. Ties keep the baseline. Record the loss difference and post-warmup clipping for both recipes.
2. Run seeds 22 and 33 only at the winning candidate rates, using each seed's own DFM pool. When the baseline wins, reuse existing v1 exports for all available seeds. If the synthetic-70% candidate loses, run its common-rate baseline on seeds 22 and 33 because those exports are missing. Allow up to **10 more runs**, about **10.7 GPU-hours** plus staging and export at the archived pace.
3. Archive the seed-11 trials under `research/learning_rates_v2/width512` and link to retained exports. Put the three selected exports per condition under `results_v2/width512/<condition>/seed<seed>/pretrain`. Record both seed-11 scores, the selected rate, and source provenance in the v2 selection record. Publish selected weights as `model-weights-v2` assets and record SHA-256 and sizes in the v2 manifest. [V2 selection record](../results_v2/lr_selection.json) · [V2 weights manifest](../results_v2/weights_manifest.json)
4. Use the v1 release as the source for reused weights. Publish the new synthetic-70% common-rate baseline in v1 and add its digest and size to the v1 manifest. If the candidate wins, a full three-seed v1 backfill for synthetic 70% would take two further runs. [V1 release](https://github.com/evelynnwu/synthetic-text-diffusion/releases/tag/model-weights) · [V1 weights manifest](../../weights_manifest.json)
