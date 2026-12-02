# GPT-2 v2 learning-rate sweeps

These follow-up trials use seed 11 and a 20-epoch cap. Each width and data condition starts from its retained baseline. Candidates are ranked by their lowest real-text dev loss. The search stops at the first tie or increase in loss.

[Run index](runs.json) covers 36 completed candidates across widths 256, 320, 384, and 512. It links to 13 selected runs in [results_v2](../../results_v2) and preserves the other 23 trial configs, epoch metrics, and summaries here. Baseline runs are linked in the index and the [original study](../learning_rates) records the earlier real-only grid.

[Gradient-clipping retries](clipping_rechecks.json) records the four seed-11 follow-ups with a maximum gradient norm of 10. Completed entries link to their configs, epoch metrics, and comparisons with the next lower learning rate.
