# Running on AWS EC2

Run training over SSH on an AWS `g5.xlarge` (1× A10G, 24 GB). The
[project README](README.md) explains the training commands and replication setup.

EC2 runs include `gpt2LM` real-only pretraining and official BabyLM replication QQP
fine-tuning (**62.12 F1** vs. 61.67 published).

## SageMaker training

For new project training jobs, load
`~/sagemaker-synthetic-text-diffusion.json` in AWS CloudShell. It records the
execution role, Ohio region, training image, and project S3 prefixes.

| SageMaker setting | Project profile value |
| --- | --- |
| Region | `region` (`us-east-2`) |
| `RoleArn` | `role_arn` (`sagemaker-synthetic-text-diffusion`) |
| `TrainingJobName` | `job_prefix` (`synthetic-text-diffusion-`) followed by a unique run name |
| `TrainingImage` | `training_image` |
| Training bundle S3 URI | A run-specific path under `input_prefix` |
| `S3OutputPath` | A run-specific path under `result_prefix` |

Use this profile for new submissions. The role trusts SageMaker training jobs
with the project prefix in this account and region.

## One-time setup

### AWS console

- **Launch** with:

| Setting       | Value                                                                                                                                                  |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| AMI           | _Deep Learning OSS **Nvidia Driver** AMI GPU PyTorch 2.x (Ubuntu)_.                                                                                    |
| Instance type | `g5.xlarge`                                                                                                                                            |
| Key pair      | New, **ED25519**, **.pem** format. The examples use `synthetic-text-diffusion` as the key name.                                                           |
| Network       | Default VPC, **auto-assign public IP: enable**, security group allowing **SSH (22) from My IP**.                                                         |

- Optional: Billing → Budgets → a monthly cost alert (e.g. $50).

### Mac: the key

To use the .pem key: It's an SSH key, used only by `ssh -i`. Do this once:

```sh
mkdir -p ~/.ssh
mv ~/Downloads/synthetic-text-diffusion.pem ~/.ssh/
chmod 400 ~/.ssh/synthetic-text-diffusion.pem
```

OR REPLACE "synthetic-text-diffusion" with your key name

### Instance: first login

```sh
ssh -i ~/.ssh/synthetic-text-diffusion.pem ubuntu@<IP>
nvidia-smi                                   # should list NVIDIA A10G

source /opt/pytorch/bin/activate             # needed in every new shell; Ubuntu blocks pip outside a venv
python -c "import torch; print(torch.cuda.get_device_name(0))"
# The first `import torch` on a fresh disk can take a few minutes (EBS loads files on first read).
```

### Create/use a GITHUB_TOKEN (Personal Access Token with read access).

```sh

git clone https://<GITHUB_TOKEN>@github.com/evelynnwu/synthetic-text-diffusion.git
cd synthetic-text-diffusion
pip install -r requirements.txt
```

Only for the official QQP replication: the eval code pins packages that conflict with ours, so it
gets its own environment:

```sh
git clone https://github.com/babylm-org/babylm-eval ~/babylm-eval
git -C ~/babylm-eval checkout 6f825c291e2c4c78ad33b1935fd64d45f52642dc
pip install uv
uv venv --python 3.11 ~/envs/eval
uv pip install --python ~/envs/eval/bin/python -r ~/babylm-eval/strict/requirements.txt
```

(Replication _pretraining_ uses `babylm-baselines` at `127d0a55def41e878afcfbd7dd85eb6732c2abdf` in
its own `~/envs/baselines` the same way, and needs a bfloat16 GPU; the A10G qualifies.)

## Each session

1. **Start the instance** in the EC2 console and copy its **public IPv4 address**. It changes on
   every stop/start.
2. **Mac:** connect over SSH:

   ```sh
   ssh -i ~/.ssh/synthetic-text-diffusion.pem ubuntu@<IP>
   ```

3. **Instance:** open a `tmux` session for long-running jobs:

   ```sh
   tmux new -s training
   ```

4. **Inside `tmux`**, activate the environment and run the job commands below:

   ```sh
   source /opt/pytorch/bin/activate
   cd ~/synthetic-text-diffusion
   nvidia-smi --query-gpu=name,memory.total --format=csv
   ```

Detach with **Ctrl-b, then d**. The job keeps running when SSH disconnects.
Use `tmux ls` to list sessions and `tmux attach -t training` to reopen one.

## Copying data

Run these from a **Mac** terminal. To copy the retained replication pretraining
export, restore its weights locally and create `~/replication` on the instance.

```sh
# Mac to EC2
python fetch_weights.py replication/pretrain/best_model/model.safetensors
rsync -avP -e "ssh -i ~/.ssh/synthetic-text-diffusion.pem" \
  ./replication/pretrain/ ubuntu@<IP>:~/replication/pretrain/

# EC2 → Mac (rsync shows progress and resumes if interrupted)
rsync -avP -e "ssh -i ~/.ssh/synthetic-text-diffusion.pem" \
  ubuntu@<IP>:~/replication/qqp/ ./replication-qqp/
rsync -avP --exclude='best.pt' --exclude='best.tmp' \
  --exclude='checkpoint_epoch_*.pt' --exclude='checkpoint_epoch_*.tmp' \
  -e "ssh -i ~/.ssh/synthetic-text-diffusion.pem" \
  ubuntu@<IP>:~/synthetic-text-diffusion/gpt2LM/results/ ./gpt2-runs/
rsync -avP -e "ssh -i ~/.ssh/synthetic-text-diffusion.pem" \
  ubuntu@<IP>:~/synthetic-text-diffusion/data/gpt2_runs/ ./gpt2-example-runs/
```

## Commands

The project recipes for widths 256, 320, and 384 use bfloat16 autocast by
default. Use `--no-bf16` with `gpt2LM.train` on CUDA GPUs that lack support.
For the checkpoint download commands, install the GitHub CLI on the instance
and sign in with `gh auth login` using an account with repository access.

```sh
# Self-test (by folder; `-m unittest tests.test_training_pipelines` can pick up a
# different installed `tests` package)
python -m unittest discover -s tests -v

# Project pretraining and QQP (use the project environment)
python -m gpt2LM.train --width 256 --seed 11 --random-replacement \
  --output-dir data/gpt2_runs/width256/random15/seed11/pretrain
python fetch_weights.py dfm/results/best_model/model.safetensors
python -m dfm generate --seed 11 --output-dir dfm/data/pool_cosine32_seed11 --require-cuda
python -m gpt2LM.train --width 256 --seed 11 --synthetic dfm/data/pool_cosine32_seed11/dfm_train.npy --synthetic-percent 30
python fetch_weights.py gpt2LM/results/width256/real/seed11/pretrain/best_model/model.safetensors
python -m gpt2LM.qqp --model gpt2LM/results/width256/real/seed11/pretrain --seed 11 \
  --output-dir data/gpt2_runs/width256/real/seed11/qqp

# Official replication QQP (eval environment; ~15-45 min on the A10G)
~/envs/eval/bin/python replicate_babylm.py qqp ~/babylm-eval \
  --model ~/replication/pretrain/best_model --output-dir ~/replication/qqp
```

Outputs:

Project QQP automatically groups similar-length training inputs to reduce padding,
reshuffling each epoch and keeping every pair. No extra CLI flag is needed.
Development and test predictions retain input order. Check
`training.group_by_length: true` in each project's QQP `config.json` when comparing
conditions. For a rerun of an older recipe, use a fresh `--output-dir`.

- `gpt2LM` run folder contains `config.json`, `metrics.jsonl` with per-epoch losses,
  `best_model/` with the Hugging Face model, and `summary.json`. Use the repo's
  shared `tokenizer/` with those models for QQP.
- `~/replication/qqp/` contains the selected classifier in `best.pt`, run settings in
  `config.json`, predictions in `predictions.json`, and scores in `summary.json` and
  `results.txt`. Scores are on a 0–1 scale. The script prints F1 × 100. The pretrained
  `pretrain/best_model/` folder provides the Hugging Face model and tokenizer.

## End of session

1. Make sure nothing is running: `tmux ls`, `nvidia-smi`.
2. Copy results off (above).
3. **Stop** the instance (Instance state → Stop). Running ≈ $1/h; stopped = disk only
   (100 GB gp3 ≈ $8/month). Files, environments and the repo remain on disk.
4. **Terminate** only when the project is done (this deletes the disk).

After a restart, reconnect to the current IP, open a new `tmux` session, and activate the environment.
If the start fails with `InsufficientInstanceCapacity`, retry in a few minutes.

## Troubleshooting

| Symptom                                           | Fix                                                                                                                |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `nvidia-smi` not found; PyTorch sees no GPU       | Wrong AMI (Neuron). Use the _Nvidia Driver … GPU_ AMI.                                                             |
| `import torch` hangs on a new instance            | Usually first-read disk loading. Wait a few minutes; check with `top` in another window.                           |
| Keychain "Add Certificates" popup or error        | Cancel. The `.pem` is an SSH key.                                                                                  |
| `Identity file ... not accessible`                | Wrong path or name; ours is `~/.ssh/synthetic-text-diffusion.pem`.                                                 |
| `Permission denied (publickey)`                   | Use user `ubuntu`, and the key pair chosen at launch.                                                              |
| `Connection timed out`                            | Security group SSH rule isn't your current IP (changes between networks): edit inbound rule → My IP.               |
| `UNPROTECTED PRIVATE KEY FILE`                    | `chmod 400 ~/.ssh/synthetic-text-diffusion.pem`                                                                    |
| `No module named 'tests.test_training_pipelines'` | Use `python -m unittest discover -s tests`.                                                                        |
| `Output directory already exists`                 | Use a fresh directory for a new run. DFM generation resumes from a partial pool when given the same output path. |
| `tmux` shows an empty shell                       | Commands were pasted together with `tmux new`; type them inside the session.                                       |
