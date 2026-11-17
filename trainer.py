import itertools
import math
import numpy as np
import torch

from torch.utils import data
from pathlib import Path
from torch.optim import Adam
from torchvision import utils
from datasets import load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from tqdm import tqdm
import wandb


def cycle(dl):
    while True:
        for data in dl:
            yield data


def load_babylm_splits(val_fraction=0.05, test_fraction=0.05, chunk_lines=1000, seed=0):
    """
    Splits the raw BabyLM Strict-Small text into train / val / test *before* any
    tokenization, so a tokenizer can be trained on the train lines only.

    Lines are grouped into contiguous chunks of `chunk_lines` lines and whole
    chunks are assigned to a split, so a conversation or book passage does not
    leak across splits. Chunks are drawn at random over the whole corpus, so
    every source (CHILDES, Gutenberg, ...) shows up in every split.
    Returns {"train": [...], "val": [...], "test": [...]} lists of lines.
    """
    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")["train"]
    lines = [line for line in ds["text"] if line.strip()]

    num_chunks = math.ceil(len(lines) / chunk_lines)
    perm = np.random.default_rng(seed).permutation(num_chunks)
    num_val = max(1, int(num_chunks * val_fraction))
    num_test = max(1, int(num_chunks * test_fraction))
    split_of = {c: "train" for c in perm[num_val + num_test :]}
    split_of.update({c: "val" for c in perm[:num_val]})
    split_of.update({c: "test" for c in perm[num_val : num_val + num_test]})

    splits = {"train": [], "val": [], "test": []}
    for c in range(num_chunks):
        splits[split_of[c]].extend(lines[c * chunk_lines : (c + 1) * chunk_lines])
    return splits


def load_tokenizer(tokenizer_name):
    """
    A path ending in .json loads a tokenizer trained with custom_tokenizer.py;
    anything else is treated as a Hugging Face Hub name (e.g. "gpt2").
    """
    if tokenizer_name.endswith(".json"):
        return PreTrainedTokenizerFast(
            tokenizer_file=tokenizer_name,
            pad_token="[PAD]",
            mask_token="[MASK]",
            eos_token="[EOS]",
        )
    return AutoTokenizer.from_pretrained(tokenizer_name)


def load_babylm_blocks(tokenizer, lines, seq_len, cache_path):
    """
    Tokenizes `lines`, appends EOS after every line, concatenates everything
    into one token stream and packs it into (num_blocks, seq_len).
    The packed array is cached to disk so tokenization only runs once.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        return np.load(cache_path)

    ids = tokenizer(lines, add_special_tokens=False)["input_ids"]
    stream = np.fromiter(
        itertools.chain.from_iterable(x + [tokenizer.eos_token_id] for x in ids),
        dtype=np.int32,
    )
    num_blocks = len(stream) // seq_len
    blocks = stream[: num_blocks * seq_len].reshape(num_blocks, seq_len)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, blocks)
    return blocks


class Dataset(data.Dataset):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        return torch.from_numpy(self.blocks[index].astype(np.int64))


class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        *,
        dataloader_workers=16,
        seq_len=128,
        tokenizer_name="tokenizer/babylm_bpe_8k.json",
        val_fraction=0.05,
        test_fraction=0.05,
        num_samples=16,
        train_batch_size=32,
        train_lr=1e-3,
        train_num_steps=10000,
        gradient_accumulate_every=2,
        save_and_sample_every=1000,
        results_folder="./results",
        load_path=None,
        shuffle=True,
        device=None,
    ):
        super().__init__()
        self.model = diffusion_model

        self.save_and_sample_every = save_and_sample_every

        self.batch_size = train_batch_size
        self.seq_len = seq_len
        self.num_samples = num_samples
        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps = train_num_steps

        self.tokenizer = load_tokenizer(tokenizer_name)
        self.vocab_size = len(self.tokenizer)

        # split the raw text into train, val, and test, then tokenize + pack each split
        splits = load_babylm_splits(val_fraction, test_fraction)
        cache_prefix = f"./data/babylm_{Path(tokenizer_name).stem}_{seq_len}_v{val_fraction}_t{test_fraction}"
        blocks = {
            name: load_babylm_blocks(self.tokenizer, lines, seq_len, f"{cache_prefix}_{name}.npy")
            for name, lines in splits.items()
        }
        self.ds = Dataset(blocks["train"])
        self.val_ds = Dataset(blocks["val"])
        self.test_ds = Dataset(blocks["test"])
        print(
            f"train blocks: {len(self.ds)}, val blocks: {len(self.val_ds)}, "
            f"test blocks: {len(self.test_ds)}, "
            f"seq_len: {seq_len}, vocab_size: {self.vocab_size}"
        )

        self.val_dl = data.DataLoader(
            self.val_ds, batch_size=train_batch_size, shuffle=False
        )
        self.test_dl = data.DataLoader(
            self.test_ds, batch_size=train_batch_size, shuffle=False
        )
        self.dl = cycle(
            data.DataLoader(
                self.ds,
                batch_size=train_batch_size,
                shuffle=shuffle,
                pin_memory=True,
                num_workers=dataloader_workers,
                drop_last=True,
            )
        )

        self.opt = Adam(diffusion_model.parameters(), lr=train_lr)
        self.step = 0

        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok=True)

        self.device = (
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if load_path != None:
            self.load(load_path)

    def save(self, itrs=None):
        data = {
            "step": self.step,
            "model": self.model.state_dict(),
        }
        if itrs is None:
            torch.save(data, str(self.results_folder / f"model.pt"))
        else:
            torch.save(data, str(self.results_folder / f"model_{itrs}.pt"))

    def load(self, load_path):
        print("Loading : ", load_path)
        data = torch.load(load_path)

        self.step = data["step"]
        self.model.load_state_dict(data["model"])

    def train(self):
        start_step = self.step
        self.model.train()
        self.model.to(self.device)
        """
        Training loop
        
            1. Use wandb.log to log the loss of each step 
                This loss is the average of the loss over accumulation steps 
            2. Save the sampled images every self.save_and_sample_every steps
            3. Comopute the FID score
            4. Save the model every self.save_and_sample_every steps
        """
        milestone = 0
        for self.step in tqdm(range(start_step, self.train_num_steps), desc="steps"):
            u_loss = 0
            log_dir = {}

            for i in range(self.gradient_accumulate_every):
                # (B, seq_len) token ids; the model draws its own source noise / time
                x_0 = next(self.dl).to(self.device)
                loss = torch.mean(self.model(x_0))
                u_loss += loss.item()
                (loss / self.gradient_accumulate_every).backward()

            # use wandb to log the loss
            log_dir['loss'] = u_loss / self.gradient_accumulate_every

            self.opt.step()
            self.opt.zero_grad()

            if (self.step + 1) % self.save_and_sample_every == 0:
                milestone = self.step // self.save_and_sample_every
                log_dir['val_loss'] = self.evaluate()
                log_dir['samples'] = self.sample_text(milestone)
                self.save()

            wandb.log(log_dir)

        self.sample_text(milestone)
        self.save()
        print("training completed")

    @torch.no_grad()
    def evaluate(self, dl=None):
        """Mean loss over a held-out loader; defaults to the validation (dev) set."""
        dl = self.val_dl if dl is None else dl
        self.model.eval()
        losses = []
        for x_0 in dl:
            losses.append(torch.mean(self.model(x_0.to(self.device))).item())
        self.model.train()
        return sum(losses) / len(losses)

    @torch.no_grad()
    def sample_text(self, milestone):
        """
        Samples token ids from the model, decodes them, writes them to
        results_folder and returns a wandb.Table for logging.
        """
        self.model.eval()
        tokens = self.model.sample(self.num_samples)  # (num_samples, seq_len) token ids
        self.model.train()
        texts = self.tokenizer.batch_decode(tokens.cpu().tolist())
        with open(self.results_folder / f"samples_{milestone}.txt", "w") as f:
            f.write("\n\n==========\n\n".join(texts))
        return wandb.Table(columns=["text"], data=[[t] for t in texts])

    def visualize_diffusion(
        self,
    ):
        """
        Use trained model to visualize forward and backward diffusion process

        1. Sample the first batch of images from the dataloader
        2. Visualize the forward diffusion process at 0%, 25%, 50%, 75%, 99% of the total timesteps
        3. Use the last image from the forward diffusion process to visualize the backward diffusion
            process at 0%, 25%, 50%, 75%, 99% of the total timesteps
            you can use (percent * self.model.num_timesteps) to get the timesteps
        4. Save the images in wandb
        """
        self.model.eval()
        self.model.to(self.device)

        data_1 = next(self.dl)
        data_2 = torch.randn_like(data_1)

        data_1, data_2 = data_1.to(self.device), data_2.to(self.device)

        percent = [0.0, 0.25, 0.50, 0.75, 0.99]
        t_visualize = [int(i * self.model.num_timesteps) for i in percent]

        # visualize forward diffusion process
        img_forward = []
        for t in t_visualize:
            img = self.model.q_sample(
                data_1,
                torch.full(
                    (data_1.shape[0],), t, device=data_1.device, dtype=torch.long
                ),
                data_2,
            )
            img_forward.append((torch.clamp(img, -1, 1) + 1) / 2)

        # visualize backward diffusion process
        img_backward = []
        for t in range(t_visualize[-1], -1, -1):
            img = self.model.p_sample(
                img,
                torch.full((img.shape[0],), t, device=img.device, dtype=torch.long),
                t,
            )
            if t in t_visualize:
                img_vis = torch.clamp(img, -1, 1)
                img_vis = (img_vis + 1) / 2
                img_backward.append(img_vis)

        # Convert forward diffusion batches to grids
        forward_grids = [
            wandb.Image(
                utils.make_grid(batch, nrow=8, normalize=True, scale_each=True),
                caption=f"Forward diffusion t={t}"
            )
            for batch, t in zip(img_forward, t_visualize)
        ]

        # Convert backward diffusion batches to grids
        backward_grids = [
            wandb.Image(
                utils.make_grid(batch, nrow=8, normalize=True, scale_each=True),
                caption=f"Backward diffusion t={t}"
            )
            for batch, t in zip(img_backward, reversed(t_visualize))
        ]

        # save the images in wandb
        wandb.log({
            "forward_diffusion": forward_grids,
            "backward_diffusion": backward_grids
        })
        # ####################################################################
