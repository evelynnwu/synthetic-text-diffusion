# DFM learning-rate study

These trials use the seed-42, width-384 bidirectional model with the pinned
BabyLM split and tokenizer. Training uses variable masking in every run.
The cosine trials use AdamW with weight decay 0.01, batch size 32, 2,000
warmup updates, a floor at 10% of the peak, and up to 20 epochs.

Cosine run checkpoints are selected on variable-mask dev loss, with fresh
masks each epoch and the same draws across candidates at that epoch.
The historical constant-rate checkpoint was selected on fixed-30% dev
loss. All completed checkpoints report held-out test loss at fixed 30%
masking.

## Results

[Training and checkpoint selection](../training_and_checkpoint_selection.png)
shows the archived training and development curves. Regenerate it from the
saved metrics with `python dfm/research/plot_training.py`.

| Peak LR | Schedule | Clip cap | Best epoch / epochs run | Variable-mask dev | Fixed-30% test |
| ---: | --- | ---: | ---: | ---: | ---: |
| `3e-4` | Constant | Off | 20 / 20 | 4.16848 (rescore) | **2.79109** |
| `4.5e-4` | Cosine | 3.0 | 19 / 20 | **4.15349** | 2.80314 |
| `6e-4` | Cosine | 3.0 | 19 / 20 | 4.15937 | 2.80582 |
| `9e-4` | Cosine | 1.0 | 3 / 6 | 6.16460 | 6.24290 |
| `1.3e-3` | Cosine | 1.0 | 5 / 6 | 6.23271 | Interrupted |

The historical checkpoint was rescored on the same variable-mask dev draw
used at epoch 19 of the two lower-peak cosine runs, with batch size 32 and CUDA
mask seed 64. Its original fixed-mask selection score was 2.64771. The two
lower cosine peaks changed both LR and clipping cap relative to the higher
peaks, so those comparisons evaluate the full recipes.

At `4.5e-4` and `6e-4`, respectively, 21 and 9 of 73,800 post-warmup
updates were clipped. The earlier trials sampled pre-clip norms in the
training log and have no full-update clipping counts. Each trial directory
contains the original config and epoch metrics. Completed trials also
include test summaries. [Run provenance](provenance.json)

The [`4.5e-4` export](../../results/) contains the selected epoch-19 weights
used for standard pool generation at 32% whole-word masking. Its metrics
include all 20 epochs. The [constant-rate checkpoint](runs/constant3e-4/) supports
replay of the historical token-infill calibration.

## Reproduce the lower-peak trials

```sh
python -m dfm lr-sweep --rates 4.5e-4 6e-4 --max-grad-norm 3 --output-dir dfm/data/lr_sweep --require-cuda
```

Fetch the retained research export with
`python fetch_weights.py dfm/results/best_model/model.safetensors`.
