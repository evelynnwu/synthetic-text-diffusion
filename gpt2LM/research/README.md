# GPT-2 pretraining sweeps

- [Original real-only learning-rate study](learning_rates/) contains the seed-11 grid for widths 256, 320, and 384, including the interrupted width-384 trial.
- [Follow-up learning-rate sweep](learning_rates_v2/) contains the higher-rate real-only trials and the random-replacement and synthetic mixing trials. Its run index links directly to the retained logs whenever a trial supplied a selected checkpoint.
- [Gradient-clipping retries](learning_rates_v2/clipping_rechecks.json) records the higher clipping threshold trials, their dev-loss comparisons, and the cancelled width-256 jobs.

[Selected pretraining results](../results_v2/) contains the per-seed configs, epoch metrics, checkpoint summaries, and the `model-weights-v2` asset manifest.

The [QQP fine-tuning studies](qqp_learning_rates/) collect the archived learning-rate sweeps and link to the v2 held-out results.

## Selected pretraining runs

The dev-loss heatmap, loss curves, and selected learning rates use the v2 selection of 60 pretraining runs, with three seeds per width and data condition.

- [Minimum dev loss heatmap](pretraining_plots/minimum_dev_loss.png) averages each finalized seed’s lowest real-text dev loss and gives the observed seed range for each width and data condition.
- [Width 256 and 512 loss curves](pretraining_plots/loss_curves_width256_512.png) show mean training and real-text dev loss after epoch 10, with bands spanning observed seed minima and maxima. Each curve segment uses seeds with metrics for every epoch in that segment. The right-hand panels show the full late loss spikes for width-256 DFM 30%.
- [Selected learning rates](pretraining_plots/selected_learning_rates.png) shows all five conditions on log–log axes using the peak rates selected on seed 11. The same selected rate is used for the replication seeds.
- [Convergence speed heatmap](pretraining_plots/convergence_speed.png) uses the [original pretraining runs](../results/) with a common peak learning rate for each width. Each cell reports the median and observed seed range of the first epoch at which dev loss reaches 95% of the improvement from epoch 1 to the run’s lowest logged dev loss and stays within that threshold through its final logged epoch. The width-512 DFM 70% cell is blank because there is no archived run at the shared rate of `0.0011`.
- [Fixed-rate dev loss curves by seed](pretraining_plots/fixed_rate_dev_loss_by_seed.png) compare real-only, DFM 30%, and 15% random replacement at all four widths, with separate curves for seeds 11, 22, and 33. The insets enlarge epochs 11–20.

Run `python gpt2LM/research/plot_pretraining.py` to regenerate the figures. [V2 selection record](../results_v2/lr_selection.json)

## Peak LR by width

![Seed-11 peak learning rates against model width on log–log axes](width_lr_coverage.png)

The table gives the best completed peak LR by lowest seed-11 real-text development loss. Rates are in units of `1e-3`. The rankings use the standard clip norm of 1.0 and include completed early stops under the 20-epoch cap. Each measured width-512 v1 condition used the common peak of 1.1. The dashed lines fit `log(LR) = a + b × log(width)` to the winners at widths 256, 320, and 384 and extrapolate to width 512. Each dotted line passes through one sweep winner and shows the slope −1 projection from that point.

| Data | Width 256 | Width 320 | Width 384 | Width 512 v1 | Width 512 log–log fit | Width 512 trial | Width 512 selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real only | 3.92 | 3.5 | 1.5 | 1.1 | 0.90 | 0.75 | **1.10** |
| Random replacement (15%) | 3.92 | 2.5 | 1.5 | 1.1 | 0.78 | 0.80 | **1.10** |
| Synthetic 30% | 4.508 | 4.375 | 2.3805 | 1.1 | 1.73 | 1.80 | **1.80** |
| Synthetic 50% | 3.92 | 2.5 | 1.8 | 1.1 | 1.03 | 1.43 | **1.43** |
| Synthetic 70% | 3.92 | 2.5 | 2.737575 | Missing | 1.91 | 2.00 | **2.00** |

Regenerate the figure from the archived configs and summaries with `python gpt2LM/research/plot_lr_coverage.py`. The trial grids varied across widths and data conditions.

The width-384 real-only sweep considered `2.1e-3` and skipped it before training. [Sweep decision record](learning_rates/conditional-decisions.json)

## Width-512 AWS sweep

Seven On-Demand SageMaker jobs in `us-east-2` completed the seed-11 comparisons and the three-seed synthetic 70% run. The models used AdamW, an effective batch of 128, bfloat16, 500 warmup updates, cosine decay to one tenth of peak LR, gradient clipping at 1.0, and at most 20 epochs. Synthetic runs used the released pool for their seed.

| Data | v1 seed-11 dev loss at 0.0011 | Trial peak LR | Trial seed-11 dev loss | Selected source | Finalized seeds |
| --- | ---: | ---: | ---: | --- | --- |
| Real only | 2.997566 | 0.00075 | 3.003561 | v1 | 11, 22, 33 |
| Random replacement 15% | 3.008137 | 0.0008 | 3.009119 | v1 | 11, 22, 33 |
| Synthetic 30% | 2.975008 | 0.0018 | **2.971052** | AWS trial | 11, 22, 33 |
| Synthetic 50% | 3.011578 | 0.00143 | **3.009623** | AWS trial | 11, 22, 33 |
| Synthetic 70% | — | 0.002 | 3.081372 | AWS run at the tested rate | 11, 22, 33 |

![Width-512 real-text development loss across epochs, with each trial's peak LR](width512_lr_curves.png)

The selected synthetic 30% and 50% recipes completed on seeds 11, 22, and 33. The [run index](learning_rates_v2/runs.json) links to the five completed seed-11 trials and the [consolidated sweep record](pretraining_lr_sweeps.json) includes their full-precision losses and clipping counts. The [v2 selection](../results_v2/lr_selection.json) records each checkpoint and follow-up job.
