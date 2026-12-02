# GPT-2 learning-rate study

These runs compare real-only pretraining at widths 256, 320, and 384 with
seed 11. They use pinned BabyLM data, the shared tokenizer, and six-layer
models with a 20-epoch limit. The trials use AdamW with weight decay 0.01,
an effective batch of
128 sequences, 500 warmup updates, a floor at 10% of the peak, a global norm
cap of 1.0, and bfloat16 autocast.

## Results

Lower real-text development cross-entropy is better. Epochs are shown as
best observed epoch / epochs run. The interrupted trial has observations
but no selected checkpoint or test score.

| Width | Peak LR | Epochs | Best dev loss | Export |
| ---: | ---: | ---: | ---: | --- |
| 256 | `5e-4` | 20 / 20 | 3.08104 | |
| 256 | `8e-4` | 20 / 20 | 3.06469 | |
| 256 | `1.4e-3` | 20 / 20 | 3.05458 | |
| 256 | `2e-3` | 20 / 20 | **3.05254** | |
| 256 | `2.8e-3` | 20 / 20 | 3.05278 | [Rerun](../../results/width256/real/seed11/pretrain/) |
| 320 | `5e-4` | 20 / 20 | 3.03946 | |
| 320 | `8e-4` | 19 / 20 | 3.02914 | |
| 320 | `1.2e-3` | 20 / 20 | 3.01515 | |
| 320 | `1.8e-3` | 20 / 20 | 3.00782 | |
| 320 | `2.5e-3` | 20 / 20 | **3.00428** | [Retained](../../results/width320/real/seed11/pretrain/) |
| 384 | `5e-4` | 12 / 12 | 3.04025 | Interrupted |
| 384 | `1e-3` | 18 / 20 | 3.00346 | |
| 384 | `1.5e-3` | 17 / 20 | **3.00104** | [Retained](../../results/width384/real/seed11/pretrain/) |
| 384 | `2.1e-3` | — / 0 | — | [Skipped before training](conditional-decisions.json) |

The width-384 `2.1e-3` trial was conditional on the `1.5e-3` run continuing
to improve late in training. The parent run reached its best dev loss at
epoch 17, and the SageMaker sweep skipped the higher rate.
[Original sweep decision record](conditional-decisions.json)

The original width-256 `2.8e-3` trial's dev loss is 0.00024 above the `2e-3`
minimum from the same seed. The export comes from a later run of the same
recipe. The widths used different rate grids, so these results describe the
tried settings. Estimating a width scaling rule would require comparable grids
and more seeds.

Each trial directory sits directly under `learning_rates/` and preserves the
run config and all available epoch metrics.
Completed trials also include their original summaries. The five trials with
full clipping telemetry reported zero clipping after warmup. Earlier runs did
not record full clipping counts. [Run provenance](provenance.json)

## Reproduce the study

Use the repository root and a fresh output directory for each repeat.
These commands replay the completed cosine settings with the same training
budget and patience.

```sh
python -m gpt2LM.lr_sweep --width 256 --rates 5e-4 8e-4 1.4e-3 2e-3 2.8e-3
python -m gpt2LM.lr_sweep --width 320 --rates 5e-4 8e-4 1.2e-3 1.8e-3 2.5e-3
python -m gpt2LM.lr_sweep --width 384 --rates 1e-3 1.5e-3
```

To read the committed records with the same CLI, use `--summary-only` with a
width and `--output-root gpt2LM/research/learning_rates`.

Fetch the retained pretraining weights with
`python fetch_weights.py "gpt2LM/results/*/pretrain/best_model/model.safetensors"`.
Pass a retained run directory to `python -m gpt2LM.qqp --model` for
fine-tuning. The width configs use the retained recipes for new real-only,
mixed, and random-replacement runs.
