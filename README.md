# synthetic-text-diffusion


## Project model pretraining

Install `requirements.txt`, then run from the repository root.

```sh
python -m gpt2LM.train --width 320 --seed 11 --output-dir gpt2LM/results/width320_seed11_rerun
python -m gpt2LM.train --width 256 --seed 11 --synthetic data/dfm_train.npy --synthetic-percent 50
```

At each width (256, 320, 384) and seed (11, 22, 33), compare a real-only run
with 30%, 50%, and 70% infilled blocks. This gives 27 mixed runs and 9
real-only runs. Keep the DFM mask rate at 30% and use the same pool of 16-step
infills across doses. The three mixes target roughly 9%, 15%, and 21% of all
token positions. Record the fraction of token IDs that actually changed.

Pass `--synthetic-percent 30`, `50`, or `70` for the sweep. An explicit
percentage appears in the run name, for example `width256_seed11_synth50`.
The synthetic file is an integer NumPy array of shape `(N, 128)` in the
shared tokenizer's IDs. Match
initialization, the maximum training budget, optimizer updates per epoch,
learning rate, and real-dev checkpoint selection within each width and seed.
Fine-tune on the same project QQP splits and report each mix's paired
difference from real-only.

Runs write to `gpt2LM/results/` by default. Each run saves its per-epoch
losses in `metrics.jsonl`, the selected model's config and weights in
`best_model/`, and the selected checkpoint's real-text train,
development, and test losses in `summary.json`. Use a fresh `--output-dir`
for reruns. Use development loss for model selection.

The saved width-320 real-only runs for seeds 11, 22, and 33 contain training
records only. Rerun in a fresh output directory to produce a model export.

The completed width-256 real-only runs are under `gpt2LM/results/` as
`width256_seed11`, `width256_seed22`, and `width256_seed33`. Use the full
`best_model/` directory and the shared `tokenizer/` directory for fine-tuning.
The project loader requests the
pinned BabyLM corpus revision and verifies the ordered text as soon as it
loads, including when running offline. It also checks the bundled tokenizer
when opening it.
Share each run's `best_model/`, `config.json`, `metrics.jsonl`, and
`summary.json`, plus the shared `tokenizer/` directory once. Runs configured
with a custom tokenizer include its files in `best_model/`.
The exported weights use Git LFS. Run `git lfs pull` if a
clone contains only pointers. The runner uses a system temporary directory
for the working checkpoint and removes it after loading the selected model.

For project QQP fine-tuning, load the model with
`AutoModelForCausalLM.from_pretrained(model_dir)` and the shared tokenizer
with `gpt2LM.data.load_tokenizer()`. If the run includes a custom tokenizer,
load it with `AutoTokenizer.from_pretrained(model_dir)`. Register `[SEP]`
with `tokenizer.add_special_tokens({"sep_token": "[SEP]"})`, then call
`model.resize_token_embeddings(len(tokenizer))` before creating the optimizer.
This preserves existing token IDs. Save the updated tokenizer with the
fine-tuned model.

## Official BabyLM replication

The replication uses the full upstream BabyLM Strict-Small training corpus.
The project holds out its own development and test chunks from that corpus.
For QQP, the replication uses official validation for selection and scoring.
The project plan selects on a grouped split of the official training data
and reserves official validation for final testing.

Use the [BabyLM baselines](https://github.com/babylm-org/babylm-baselines/tree/127d0a55def41e878afcfbd7dd85eb6732c2abdf/strict-gpt2)
and [BabyLM evaluation](https://github.com/babylm-org/babylm-eval/tree/6f825c291e2c4c78ad33b1935fd64d45f52642dc/strict)
checkouts. Use the corresponding upstream Python environment for each
command. Pretraining requires a CUDA GPU with bfloat16 support. Record the
upstream checkout commits. Both commands pin their Hugging Face dataset
revisions by default and accept `--data-revision` for an explicit override.

```sh
python replicate_babylm.py pretrain ../babylm-baselines --output-dir results/replication-pretrain
python replicate_babylm.py qqp ../babylm-eval --model results/replication-pretrain/best_model --output-dir results/replication-qqp
```

The first command trains the official configuration from scratch and
exports the 100M-word model to `best_model/` with its run config, epoch
losses, and summary. Both launchers keep upstream work files under
`.upstream/<run-name>/` beside the delivery directory. To package a
completed pretraining run after an interruption, use
`python replicate_babylm.py export results/.upstream/replication-pretrain --output-dir results/replication-pretrain`.
The exporter reads the checkpoint, tokenizer, logs, and recorded dataset
revision from the upstream directory. The wrapper
defaults to pretraining seed 42 because the upstream default draws a seed
randomly. The second command uses the official QQP train and validation
files and checkpoint selection by F1. The launcher prints the reproduced
and published F1 scores on the same 0–100 scale.

The saved replication pretraining run is in `replication/pretrain/`, with
`config.json`, `metrics.jsonl`, and `summary.json`. Its `best_model/` export
contains the 100M-word model and the official tokenizer for QQP.
Resuming upstream training requires the original optimizer checkpoints, which
the upstream trainer saves under `experiments/BabyLM-2026-Strict-Small/checkpoints/`
in a full training run.

`config.json` records the resolved replication settings. Warmup and gradient
clipping are under `training`. Upstream naming, paths, logging, and SFT
defaults are under `upstream`. The exporter reads BabyLM's working
`logging/exp_cfg.yaml` to generate this record. Epoch losses are in
`metrics.jsonl`. In both layouts, `best_model/config.json` describes the
model architecture.

The saved QQP run is in `replication/qqp/`, with `config.json`, `summary.json`,
`predictions.json`, `results.txt`, and the upstream classifier state dict
`best.pt` at the run root. Load that checkpoint with the upstream evaluator.
