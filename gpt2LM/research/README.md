# GPT-2 pretraining sweeps

- [Original real-only learning-rate study](learning_rates/) contains the seed-11 grid for widths 256, 320, and 384, including the interrupted width-384 trial.
- [Follow-up learning-rate sweep](learning_rates_v2/) contains the higher-rate real-only trials and the random-replacement and synthetic mixing trials. Its run index links directly to the retained logs whenever a trial supplied a selected checkpoint.
- [Gradient-clipping retries](learning_rates_v2/clipping_rechecks.json) records the higher clipping threshold trials, their dev-loss comparisons, and the cancelled width-256 jobs.

[Selected pretraining results](../results_v2/) contains the per-seed configs, epoch metrics, checkpoint summaries, and the `model-weights-v2` asset manifest.
