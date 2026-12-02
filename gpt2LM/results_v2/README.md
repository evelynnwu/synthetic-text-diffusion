# GPT-2 v2 results

All 60 pretraining checkpoints are finalized across widths 256, 320, 384, and 512. Each width and data condition uses the peak LR selected by lowest dev loss on seed 11. Seeds 22 and 33 use that same LR, with a 20-epoch training cap and checkpoint selection by dev loss.

Each pretraining run folder includes its config, epoch metrics, and selected checkpoint summary. The [selection record](lr_selection.json) records the selected runs.

## Download checkpoints

The [v2 weights release](https://github.com/evelynnwu/synthetic-text-diffusion/releases/tag/model-weights-v2) contains 60 pretraining checkpoints and 60 QQP classifier checkpoints. From the repository root, use the [v2 manifest](weights_manifest.json) to download and verify a checkpoint.

```sh
python fetch_weights.py --manifest gpt2LM/results_v2/weights_manifest.json \
  gpt2LM/results_v2/width256/synth50/seed22/pretrain/best_model/model.safetensors

python fetch_weights.py --manifest gpt2LM/results_v2/weights_manifest.json \
  gpt2LM/results_v2/width256/synth50/seed22/qqp/best_model/model.safetensors
```

Pass `--all` with the v2 manifest to restore all 120 checkpoints.

## QQP fine-tuning

The [QQP results](qqp_results.json) cover 60 finalized pretraining checkpoints. The runs include 6 reused classifier exports and held-out results.

The grouped split uses 9,000 training pairs, 1,000 development pairs, and 20,215 held-out pairs. The width-and-condition learning rate is selected on seed 11 by minimum class-balanced development loss. Each fine-tuning run uses the pretraining seed and selects its own epoch by the same metric.

Width-320 DFM 30% uses a single rate of `5e-4` for all three seeds. On seed 11, this rate reached a class-balanced dev loss of 0.57312 at epoch 2 and was selected from the trials at or below the `5e-4` cap. [Seed-11 results](width320/synth30/seed11/qqp/summary.json) · [Selection study](../research/qqp_learning_rates/README.md#width-320-dfm-30-selection)

| Width | Condition | Selected learning rate | Seed-11 dev loss | Completed seeds | Held-out balanced accuracy (%) | Held-out F1 (%) |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 320 | real | `0.0005` | 0.53276 | 11, 22, 33 | 71.28 | 64.06 |
| 320 | random15 | `0.00045` | 0.56197 | 11, 22, 33 | 69.77 | 61.80 |
| 320 | synth30 | `0.0005` | 0.57312 | 11, 22, 33 | 63.46 | 42.49 |
| 320 | synth50 | `0.0005` | 0.57982 | 11, 22, 33 | 69.79 | 61.70 |
| 320 | synth70 | `0.0004` | 0.58035 | 11, 22, 33 | 69.91 | 62.62 |
| 256 | real | `0.00056` | 0.58157 | 11, 22, 33 | 68.24 | 61.12 |
| 256 | random15 | `0.00056` | 0.59474 | 11, 22, 33 | 68.72 | 61.08 |
| 256 | synth30 | `0.0005` | 0.59321 | 11, 22, 33 | 62.50 | 40.54 |
| 256 | synth50 | `0.00062` | 0.58685 | 11, 22, 33 | 68.79 | 60.40 |
| 256 | synth70 | `0.00056` | 0.61380 | 11, 22, 33 | 66.82 | 59.69 |
| 384 | real | `0.0003` | 0.56863 | 11, 22, 33 | 71.53 | 64.79 |
| 384 | random15 | `0.0003` | 0.55085 | 11, 22, 33 | 69.95 | 61.97 |
| 384 | synth30 | `0.00024` | 0.56552 | 11, 22, 33 | 72.97 | 66.33 |
| 384 | synth50 | `0.0003` | 0.57581 | 11, 22, 33 | 71.97 | 64.92 |
| 384 | synth70 | `0.0003` | 0.58998 | 11, 22, 33 | 70.30 | 62.59 |
| 512 | real | `0.00019` | 0.54345 | 11, 22, 33 | 69.42 | 60.55 |
| 512 | random15 | `0.00019` | 0.56129 | 11, 22, 33 | 72.73 | 66.73 |
| 512 | synth30 | `0.00022` | 0.53098 | 11, 22, 33 | 73.26 | 66.65 |
| 512 | synth50 | `0.00019` | 0.54089 | 11, 22, 33 | 70.18 | 61.84 |
| 512 | synth70 | `0.00019` | 0.53697 | 11, 22, 33 | 70.06 | 61.88 |

Each QQP directory includes its config, epoch metrics, summary, predictions, tokenizer, and pretraining provenance. The results index records the classifier weight paths and SHA-256 digests. [QQP learning-rate studies](../research/qqp_learning_rates/README.md)
