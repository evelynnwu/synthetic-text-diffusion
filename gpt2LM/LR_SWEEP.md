# Learning-rate pilot for width-320 GPT-2

## Why

All 15 width-320 runs (real-only, random replacement, DFM 30/50/70%, seeds 11/22/33) used a
constant learning rate of 3e-4 with no warmup, decay, or clipping. Every run was still improving at
epoch 20, so early stopping never triggered and no run reached the overfitting regime that DFM
augmentation is meant to help with. This pilot checks whether a higher peak rate with warmup and
cosine decay trains faster or better. Pick the rate on **real-only dev loss only**, then use it for
every condition.

## What runs

`python -m gpt2LM.lr_sweep` trains one **real-only** GPT-2 (width 320, seed 11, 20 epochs) for
each peak learning rate. It does not need the DFM or the synthetic pools.

| Setting | Value |
|---|---|
| Peak learning rates | 3e-4, 6e-4, 1e-3, 2e-3 |
| Warmup | 500 optimizer updates, linear from 0 |
| Decay | Cosine to 10% of the peak by the last update |
| Gradient clipping | Max norm 1.0 |
| Precision | bfloat16 autocast (`--no-bf16` for float32) |
| Everything else | Unchanged: AdamW, weight decay 0.01, batch 32 × 4, patience 3 |

The 3e-4 run isolates the effect of the schedule alone. It is compared with the existing
constant-3e-4 run in `gpt2LM/results/width320_seed11/`.

**Early stopping of losing runs.** From epoch 3 on, the script stops a run whose dev loss is more than
0.15 above the existing constant-3e-4 run at the same epoch, and moves on to the next rate. A
non-finite loss also stops a run. Stopped runs are kept and show `done False` in the summary.

**Time.** About 1.2 hours per run in float32; bf16 should be faster (step 2 measures it).
With two instances running two rates each, the sweep takes about 2.5 hours or less.

## 1. Set up the instance

Use an EC2 `g5.xlarge` with the Ubuntu Deep Learning OSS Nvidia Driver PyTorch AMI. See
`EC2_COLAB.md` for launching and connecting. On an instance that already has the repo, run only `git pull`.

```sh
source /opt/pytorch/bin/activate
git clone https://<GITHUB_TOKEN>@github.com/evelynnwu/synthetic-text-diffusion.git   # first time only
cd ~/synthetic-text-diffusion
git fetch
git switch dfm-word-boundaries
git pull
pip install -r requirements.txt
python -m unittest discover -s tests -v       # should end with OK
```

Model weights from Git LFS are not needed for this pilot.

## 2. Check bf16 speed (about 8 minutes)

```sh
python -m gpt2LM.train --width 320 --seed 11 --max-epochs 1 --output-dir /tmp/speed_fp32
python -m gpt2LM.train --width 320 --seed 11 --max-epochs 1 --bf16 --output-dir /tmp/speed_bf16
```

Compare the seconds on each `Epoch 1: … (…s)` line. The dev losses should be within about 0.01. If bf16
is not clearly faster, add `--no-bf16` to the sweep commands below.

## 3. Run the sweep

Run it inside `tmux` so it keeps going if SSH disconnects:

```sh
tmux new -s lr
```

Inside the session, start this instance's rates:

```sh
source /opt/pytorch/bin/activate && cd ~/synthetic-text-diffusion
python -m gpt2LM.lr_sweep --rates 3e-4 1e-3 2>&1 | tee lr_sweep_A.log     # instance A
# python -m gpt2LM.lr_sweep --rates 6e-4 2e-3 2>&1 | tee lr_sweep_B.log   # instance B
```

With only one instance, run `python -m gpt2LM.lr_sweep` to train all four rates in sequence.

Detach with **Ctrl-b, then d**. Reattach with `tmux attach -t lr`, or follow the log with
`tail -f lr_sweep_A.log`. `nvidia-smi` should show high GPU utilization.

Each run writes to `gpt2LM/results/lr_sweep/width320_seed11_lr<RATE>_cosine/`.

## 4. Collect and compare

Copy both instances' runs into one checkout, for example on a laptop:

```sh
rsync -avP --exclude='*.pt' -e "ssh -i ~/.ssh/<KEY>.pem" \
  ubuntu@<IP_A>:~/synthetic-text-diffusion/gpt2LM/results/lr_sweep/ ./gpt2LM/results/lr_sweep/
rsync -avP --exclude='*.pt' -e "ssh -i ~/.ssh/<KEY>.pem" \
  ubuntu@<IP_B>:~/synthetic-text-diffusion/gpt2LM/results/lr_sweep/ ./gpt2LM/results/lr_sweep/
python -m gpt2LM.lr_sweep --summary-only
```

Copy only `lr_sweep/`, not all of `gpt2LM/results/`. An instance's copy of the other runs may
hold LFS pointer files instead of weights.

The table sorts runs by best dev loss:

| Column | Meaning |
|---|---|
| `best_dev` | Lowest dev loss; select on this |
| `best_ep` | Epoch of the lowest dev loss |
| `gap` | Dev minus train loss at the last epoch; a growing gap means memorization |
| `s/epoch` | Seconds per epoch |
| `dev turned up?` | `yes` if dev loss rose after its best epoch, which is the overfitting signal |

## 5. Choose the rate

- Pick the rate with the lowest `best_dev`. If two rates are within about 0.005, choose the lower one.
- Use **dev loss only**. Do not look at test loss to choose.
- Note whether the winner's dev loss turned up before epoch 20.

Send back the summary table, the chosen rate, and the `metrics.jsonl` file of each run.

## 6. Afterwards

Rerunning the conditions with the chosen rate needs the same flags on every run. Always pass
`--output-dir`, because the automatic run name does not include the learning rate and would clash
with the existing 3e-4 runs:

```sh
python -m gpt2LM.train --width 320 --seed 11 --learning-rate 1e-3 --warmup-updates 500 \
  --lr-schedule cosine --min-learning-rate 1e-4 --max-grad-norm 1.0 --bf16 \
  --output-dir gpt2LM/results/width320_seed11_lr1e-3
```

Add `--synthetic dfm/data/pool_seed<S>/dfm_train.npy --synthetic-percent <P>` for DFM-mixed runs, or
`--random-replacement` for the random baseline. Keep `--bf16` the same for every run.

**Stop the instances** in the EC2 console when the runs finish (about $1/hour each).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Output directory already exists` | The run already exists. Delete or rename its folder to rerun. |
| `Skipping incomplete run` | A previous attempt stopped partway. Delete that folder to retry. |
| `Stopping <rate>: … exceeds baseline + margin` | Expected for a losing rate. Use `--stop-margin 0` to disable. |
| `No constant-rate baseline metrics found` | `gpt2LM/results/width320_seed11/metrics.jsonl` is missing. Run `git pull`. |
| `This GPU does not support bfloat16` | Run with `--no-bf16`. |
| Lost SSH connection | The job keeps running in `tmux`. Reconnect and run `tmux attach -t lr`. |
