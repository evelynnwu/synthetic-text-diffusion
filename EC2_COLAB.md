# Running on EC2 (with the Colab GUI)

How we run training on an AWS `g5.xlarge` (1× A10G, 24 GB), optionally driving it from Colab's
notebook interface. See `train_colab.ipynb` for the training cells and `README.md` for what each
command does.

**What has run this way:** the official BabyLM replication (pretrained on Colab, QQP fine-tuned on
EC2: **F1 62.12** vs. 61.67 published) and `gpt2LM` real-only pretraining.

## One-time setup

### AWS console

- **Launch** with:

| Setting       | Value                                                                                                                                                  |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------- |
| AMI           | _Deep Learning OSS **Nvidia Driver** AMI GPU PyTorch 2.x (Ubuntu)_.                                                                                    |
| Instance type | `g5.xlarge`                                                                                                                                            |
| Key pair      | New, **ED25519**, **.pem** format                                                                                                                      | (I (Evelyn) named my key synthetic-text-diffusion) |
| Network       | Default VPC, **auto-assign public IP: enable**, security group allowing **SSH (22) from My IP**. Don't open 8888; Jupyter goes through the SSH tunnel. |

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
pip install -r requirements.txt jupyter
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
2. **Mac:** SSH in **with the tunnel**, and keep this window open while Colab is connected:

   ```sh
   ssh -i ~/.ssh/synthetic-text-diffusion.pem -L 8888:localhost:8888 ubuntu@<IP>
   ```

3. **Instance:** start Jupyter inside `tmux`. The AMI installed Jupyter Notebook 6.x, which uses the
   `NotebookApp` flags; newer Jupyter versions use `ServerApp` instead.

   ```sh
   source /opt/pytorch/bin/activate
   cd ~/synthetic-text-diffusion
   tmux new -s jupyter
   jupyter notebook --no-browser --port=8888 \
     --NotebookApp.allow_origin='https://colab.research.google.com' \
     --NotebookApp.port_retries=0
   ```

   Copy the first URL it prints, `http://localhost:8888/?token=…` (ignore the `127.0.0.1` and
   `file:///` ones), then detach: **Ctrl-b, then d**.

4. **Colab:** open the notebook → **Connect ▾** (top right) → **Connect to a local runtime** →
   paste the URL. Check that you're on EC2:

   ```python
   %cd ~/synthetic-text-diffusion
   !nvidia-smi --query-gpu=name,memory.total --format=csv
   ```

To reconnect later: `tmux attach -t jupyter` shows the URL again; reopen the tunnel and reconnect
Colab.

## Colab cells vs. `tmux`

Both run on the same EC2 GPU and disk; they're two ways of sending commands.

|                                          | Colab cell (`!python ...`)                         | `tmux` on the instance          |
| ---------------------------------------- | -------------------------------------------------- | ------------------------------- |
| Use for                                  | Self-test, results table, loss plots, quick checks | **Long jobs:** pretraining, QQP |
| If the laptop sleeps or the tunnel drops | Colab disconnects and you lose the live output     | Keeps running                   |

`tmux` basics:

```sh
tmux new -s qqp          # new session; then type the commands (see below)
# detach: Ctrl-b, then d   (then it's safe to close the terminal or the laptop)
tmux ls                  # list sessions
tmux attach -t qqp       # reopen one
```

Type the job's commands **after** `tmux new` opens the session. Lines pasted in the same block as
`tmux new` don't reach the new session, which just shows an empty shell.

You can close every terminal **except the tunnel** (while using Colab) and any terminal running a
job **outside** `tmux`.

## Drive

- **Hosted Colab runtime:** The optional Drive setup stores new runs under
  `MyDrive/synthetic-text-diffusion/results/` and `qqp/`, with one DFM pool per training seed under `dfm/data/`.
- **EC2 runtime:** there is no `google.colab`, so **skip every ☁️ Colab only cell** (Drive mount,
  Secrets, clone/install; you did those on the instance). Results stay on the instance's disk;
  move files with `scp`/`rsync`.

## Copying data

Run these from a **Mac** terminal, not an SSH session.

```sh
# Drive → EC2: download the replication/pretrain folder as a zip, then
scp -i ~/.ssh/synthetic-text-diffusion.pem ~/Downloads/pretrain-*.zip ubuntu@<IP>:~
# then on the instance:
mkdir -p ~/replication && unzip -o ~/pretrain-*.zip -d ~/replication && ls ~/replication/pretrain/best_model

# EC2 → Mac (rsync shows progress and resumes if interrupted)
rsync -avP -e "ssh -i ~/.ssh/synthetic-text-diffusion.pem" \
  ubuntu@<IP>:~/replication/qqp/ ./replication-qqp/
rsync -avP --exclude='best.pt' --exclude='best.tmp' \
  --exclude='checkpoint_epoch_*.pt' --exclude='checkpoint_epoch_*.tmp' \
  -e "ssh -i ~/.ssh/synthetic-text-diffusion.pem" \
  ubuntu@<IP>:~/synthetic-text-diffusion/gpt2LM/results/ ./gpt2-runs/
```

Then upload what you want to keep to `MyDrive/synthetic-text-diffusion/`.

## Commands

The project recipes for widths 256, 320, and 384 use bfloat16 autocast by
default. Use `--no-bf16` with `gpt2LM.train` on CUDA GPUs that lack support.

```sh
# Self-test (by folder; `-m unittest tests.test_training_pipelines` can pick up a
# different installed `tests` package)
python -m unittest discover -s tests -v

# Project pretraining and QQP (use the project environment)
python -m gpt2LM.train --width 256 --seed 11 --random-replacement
git lfs pull --include="dfm/results/best_model/model.safetensors"
python -m dfm generate --seed 11 --output-dir dfm/data/pool_cosine32_seed11 --require-cuda
python -m gpt2LM.train --width 256 --seed 11 --synthetic dfm/data/pool_cosine32_seed11/dfm_train.npy --synthetic-percent 30
git lfs pull --include="gpt2LM/results/width256_seed11/best_model/model.safetensors"
python -m gpt2LM.qqp --model gpt2LM/results/width256_seed11 --output-dir results/qqp/width256_seed11

# Official replication QQP (eval environment; ~15-45 min on the A10G)
~/envs/eval/bin/python replicate_babylm.py qqp ~/babylm-eval \
  --model ~/replication/pretrain/best_model --output-dir ~/replication/qqp
```

Outputs:

Project QQP automatically groups similar-length training inputs to reduce padding,
reshuffling each epoch and keeping every pair. No extra CLI flag is needed.
Development and test predictions retain input order. Check
`training.group_by_length: true` in each project's QQP `config.json` when comparing
conditions. For a rerun of an older recipe, use a fresh `--output-dir` (or a fresh
`qqp_dir` in the notebook). The notebook rejects older or incomplete cached runs.
Pretraining and the official replication recipe are unaffected.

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
   (100 GB gp3 ≈ $8/month). Files, environments and the repo are kept; `tmux` sessions and Jupyter
   are not.
4. **Terminate** only when the project is done (this deletes the disk).

After a restart: new IP, re-run `source /opt/pytorch/bin/activate`, restart Jupyter and the tunnel.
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
| Colab won't connect / loops on "Connecting"       | Tunnel window closed, or Jupyter started with the wrong flag style (`NotebookApp` for 6.x, `ServerApp` for newer). |
| `No module named 'tests.test_training_pipelines'` | Use `python -m unittest discover -s tests`.                                                                        |
| `Output directory already exists`                 | Runs can't resume; delete or rename that folder and rerun.                                                         |
| `tmux` shows an empty shell                       | Commands were pasted together with `tmux new`; type them inside the session.                                       |
