# DFM research

## Training and checkpoint selection

The released model is the width-384, seed-42 cosine run with a peak learning rate of `4.5e-4`. Epoch 19 had the run’s lowest variable-mask dev loss, `4.15349`, and supplies the checkpoint for both infill methods below. [Training and checkpoint selection plot](training_and_checkpoint_selection.png) · [Learning-rate study and run logs](learning_rates/README.md)

## Temperature-1 infill calibration

The plot compares the fraction of BPE tokens changed with the masked perplexity ratio and marks the **1.20×** limit. Each ratio uses the original text from its own sweep as the reference. Both sweeps used 30% reconstruction probes. The word-joint check used 64 dev blocks and two sampling seeds. The valid-token sweep used 256 dev blocks and three seeds. [Comparison plot](temperature_1_infill_mask_rates.png) · [Consolidated measurements](infill_calibration.csv)

### Sequential word-joint infill

The archive contains five distinct requested mask rates for the released checkpoint at temperature 1.0. Repeated checks at 32% with the same evaluation settings produced the same result. The sweep commands in the generation guide show how to evaluate nearby rates such as 30% and 34%. The saved measurements cover the rates in the table. [32% check and provenance](word_joint_mask_sweep/temperature_1_sequential_cosine/standard_32_percent.json) · [37–42% sweep](word_joint_mask_sweep/temperature_1_sequential_cosine/sweep.csv) · [Sweep config](word_joint_mask_sweep/temperature_1_sequential_cosine/config.json)

| Requested mask rate | Changed dev tokens | Masked perplexity ratio | 95% bootstrap interval | Point estimate below 1.20× |
| ---: | ---: | ---: | ---: | :--- |
| 32% | 27.89% | 1.1828× | 1.1349–1.2339× | Yes |
| 37% | 32.64% | 1.2745× | 1.2091–1.3438× | No |
| 40% | 35.84% | 1.2764× | 1.2052–1.3569× | No |
| 41% | 36.29% | 1.3179× | 1.2377–1.4034× | No |
| 42% | 38.06% | 1.3320× | 1.2540–1.4179× | No |

The released training pools use 32% requested masking. They changed 27.08–27.09% of training tokens across seeds 11, 22, and 33. [Released pool configuration](../../results/width256_synthetic_20261130_195026_kJdTfT/pool_metadata/seed11/config.json) · [Three-seed pool metadata](../../results/width256_synthetic_20261130_195026_kJdTfT/pool_metadata/)

### Valid-token infill

The 32-step token sweep measured 12 rates between 25% and 50%. Among candidates with a perplexity point estimate below 1.20×, 35.16% masking came closest to the released word-infill pools’ token-change rate. It changed 23.07% of dev tokens at a perplexity ratio of 1.1979× (95% interval 1.1697–1.2263×). [Token sweep and selection record](valid_token_mask_sweep.json)

Run `python dfm/research/plot_infill_mask_rates.py` to rebuild the plot and CSV from the saved measurements.

## Earlier calibration experiments

The round-based word-joint sweeps, including the 32% confirmation that used 16 and 64 reveal rounds, are part of the earlier calibration archive. The exploratory sequential sweep summary uses its original 1.30× cap. The comparison above applies 1.20× to the saved point estimates. [Word-joint archive](word_joint_mask_sweep/) · [Round-based 32% confirmation](word_joint_mask_sweep/temperature_1_confirm/config.json)

The original fixed-30% token calibration used the historical constant-rate checkpoint. [Historical token calibration plot](selection.png) · [Calibration manifest](manifest.json)
