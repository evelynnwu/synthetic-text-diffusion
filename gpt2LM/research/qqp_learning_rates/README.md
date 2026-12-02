# QQP fine-tuning learning-rate study

These runs tune the released seed-11 random-replacement and DFM checkpoints at widths 256, 320, and 384. Each trial uses the grouped QQP split with 9,000 training pairs and 1,000 development pairs. Training uses AdamW, weight decay 0.01, batch size 32, a constant learning rate, and a three-epoch cap. The official held-out set contains 20,215 pairs.

The first sweep tested the real-only reference rate and its 0.9× and 1.1× neighbors. The reference rates were `5.6e-4` at width 256, `5e-4` at width 320, and `3e-4` at width 384. Both the epoch and learning rate were selected by minimum class-balanced development loss, the mean of the two class-specific cross-entropies. The recorded epoch metrics were used to re-rank the first sweep, with four replays to export the selected epochs.

If a neighbor beat the reference rate, the extension repeated that neighbor's multiplier for one more logarithmic step. Equivalently, the unrounded rate is the neighbor squared divided by the reference rate. The rate was rounded outward to a multiple of `1e-5`. Development loss determined the final rate before held-out scoring, and a tie preserves the first-sweep selection.

## Results

Using balanced development loss changed 6 of 12 first-sweep rate choices compared with the earlier balanced-accuracy selection. The logarithmic extension improved development loss in 4 of the 10 conditions extended. The held-out scores below describe seed 11.

| Width | Pretraining condition | First winner / dev loss | Extension / dev loss | Final rate | Epoch | Held-out balanced accuracy (%) | Held-out F1 (%) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | Random replacement 15% | `5.04e-4` / 0.60752 | `4.5e-4` / 0.60319 | `4.5e-4` | 1 | 66.97 | 62.01 |
| 256 | DFM 30% | `6.16e-4` / 0.59727 | `6.8e-4` / 0.60039 | `6.16e-4` | 2 | 69.30 | 62.42 |
| 256 | DFM 50% | `5.04e-4` / 0.59631 | `4.5e-4` / 0.60312 | `5.04e-4` | 1 | 66.41 | 61.79 |
| 256 | DFM 70% | `5.04e-4` / 0.58691 | `4.5e-4` / 0.58702 | `5.04e-4` | 1 | 66.90 | 62.08 |
| 320 | Random replacement 15% | `4.5e-4` / 0.56197 | `4e-4` / 0.57609 | `4.5e-4` | 2 | 70.88 | 64.38 |
| 320 | DFM 30% | `4.5e-4` / 0.60097 | `4e-4` / 0.59577 | `4e-4` | 1 | 67.51 | 62.37 |
| 320 | DFM 50% | `5e-4` / 0.57982 | — | `5e-4` | 2 | 70.97 | 63.79 |
| 320 | DFM 70% | `4.5e-4` / 0.59477 | `4e-4` / 0.58035 | `4e-4` | 2 | 69.81 | 62.37 |
| 384 | Random replacement 15% | `3e-4` / 0.55085 | — | `3e-4` | 2 | 72.46 | 66.20 |
| 384 | DFM 30% | `2.7e-4` / 0.55634 | `2.4e-4` / 0.56464 | `2.7e-4` | 2 | 72.99 | 66.57 |
| 384 | DFM 50% | `2.7e-4` / 0.59118 | `2.4e-4` / 0.57837 | `2.4e-4` | 2 | 71.32 | 64.49 |
| 384 | DFM 70% | `3.3e-4` / 0.59864 | `3.7e-4` / 0.60098 | `3.3e-4` | 2 | 70.23 | 62.90 |

[Machine-readable results](results.json) include the 46 rate trials, all epoch metrics, checkpoint hashes, and held-out metrics for the first-sweep and final winners.

## Reproduce a trial

From the repository root, fetch the pretrained weights and use a fresh output directory. Set the checkpoint and learning rate to the desired entries in [results.json](results.json).

```sh
python fetch_weights.py gpt2LM/results/width320/random15/seed11/pretrain/best_model/model.safetensors
python -m gpt2LM.qqp --model gpt2LM/results/width320/random15/seed11/pretrain --seed 11 \
  --batch-size 32 --learning-rate 4e-4 --weight-decay 0.01 --lr-schedule constant \
  --warmup-updates 0 --max-epochs 3 --early-stopping-patience 2 --selection-metric balanced_loss \
  --dev-only --output-dir data/qqp-research-replay/width320-random15-4e-4
```

For held-out scoring of a locked rate, run the same recipe with a fresh output directory and omit `--dev-only`.

## Additional QQP studies

- [V2 adaptive sweeps](v2.json) cover 20 width-and-condition groups. They use class-balanced dev loss on seed 11 and retain the fixed grouped split. [Uncapped trial plot](v2_lr_trials.png)
- [Width-320 history](width320_history.json) consolidates 27 local historical trial logs and the earlier AWS search settings. [Partial AWS trial chart](width320_aws_sweep.png)
- [V2 held-out results](../../results_v2/qqp_results.json) report the selected classifiers.

The v2 search starts at `5e-4` for width 320. The real-only searches at widths 256 and 384 start from the inverse-width estimates `6.25e-4` and `4.2e-4`, respectively.
Their selected real-only rates anchor the other unswept conditions at those widths. All width-512 searches start at the extrapolated rate of `2.2e-4`. A verified match to a prior seed-11 sweep reuses its selected rate. New searches test a lower neighbor first and take a second logarithmic step if it improves dev loss. Otherwise they test the upper neighbor and take a second upper step when it improves.

## Width-320 DFM 30% selection

The final QQP fine-tuning rate is `5e-4` for seeds 11, 22, and 33. At that rate, seed 11 reached a minimum class-balanced dev loss of 0.57312 at epoch 2, the lowest among trials at or below the `5e-4` cap. The uncapped sweep winner was `6.1e-4` (dev loss 0.56275 at epoch 2). [V2 sweep record](v2.json)

The selected seed-11 checkpoint at `5e-4` achieved 69.58% balanced accuracy and 63.38% F1 on the held-out set. [Seed-11 results](../../results_v2/width320/synth30/seed11/qqp/summary.json)

## V2 fine-tuning plots

- [Held-out score heatmap](../finetuning_plots/heldout_scores.png) shows mean balanced accuracy and F1 across three seeds for each model width and pretraining data condition. Brackets show the observed seed range. Each metric has its own purple color scale.
- [Selected learning rates](../finetuning_plots/selected_learning_rates.png) shows the final seed-11 selections for all five conditions on log–log axes, including `5e-4` for width-320 DFM 30%.

Run `python gpt2LM/research/plot_finetuning.py` to regenerate both figures from the [v2 QQP results](../../results_v2/qqp_results.json).
