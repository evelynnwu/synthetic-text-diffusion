import torch

from torch.utils import data
from pathlib import Path
from torch.optim import Adam
from torchvision import utils

from tqdm import tqdm
import wandb

from gpt2LM.data import (
    DEFAULT_CACHE_DIR,
    DEFAULT_TOKENIZER_PATH,
    TokenBlockDataset,
    load_babylm_blocks,
    load_babylm_splits,
    load_tokenizer,
)


def cycle(dl):
    while True:
        for data in dl:
            yield data


class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        *,
        dataloader_workers=16,
        seq_len=128,
        tokenizer_name=DEFAULT_TOKENIZER_PATH,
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
        blocks = {
            name: load_babylm_blocks(self.tokenizer, lines, seq_len, DEFAULT_CACHE_DIR, name)
            for name, lines in splits.items()
        }
        self.ds = TokenBlockDataset(blocks["train"])
        self.val_ds = TokenBlockDataset(blocks["val"])
        self.test_ds = TokenBlockDataset(blocks["test"])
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
