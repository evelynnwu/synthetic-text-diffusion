"""Epoch-based masked reconstruction training and resumable checkpointing."""
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from .flow import corrupt, masked_cross_entropy


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    try:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_save(path, state):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class Trainer:
    def __init__(self, model, loaders, config, output_dir, device='cpu'):
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('DFM supports CPU and CUDA devices')
        self.model = model.to(self.device)
        self.loaders, self.config = loaders, config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.training = config['training']
        self.mask_id = config['data']['mask_token_id']
        self.optimizer = torch.optim.AdamW(model.parameters(),
            lr=self.training['learning_rate'], weight_decay=self.training['weight_decay'])
        self.next_epoch = self.global_step = self.bad_epochs = 0
        self.best_loss, self.best_epoch = math.inf, 0
        self.history = []

    def train_one_epoch(self):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        accumulation = self.training['gradient_accumulation_steps']
        total_loss = total_count = group_count = 0
        loader = self.loaders['train']
        for index, clean in enumerate(loader):
            clean = clean.to(self.device)
            x, t, mask = corrupt(clean, self.mask_id)
            count = int(mask.sum().item())
            if count:
                loss, _ = masked_cross_entropy(self.model(x, t), clean, mask)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                total_loss += loss.item()
                total_count += count
                group_count += count
            if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                if group_count:
                    # Normalize over all masked targets in this accumulation group.
                    for parameter in self.model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(group_count)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                        self.training['gradient_clip_norm'], error_if_nonfinite=True)
                    self.optimizer.step()
                    self.global_step += 1
                self.optimizer.zero_grad(set_to_none=True)
                group_count = 0
        if not total_count:
            raise ValueError('No masked training targets in this epoch')
        return total_loss / total_count

    @torch.no_grad()
    def evaluate(self, split='val'):
        was_training = self.model.training
        self.model.eval()
        # Reset a private CPU RNG so dev masks stay fixed across epochs and devices.
        rng = torch.Generator().manual_seed(self.training['eval_seed'] + (split == 'test'))
        rate = self.training['eval_mask_rate']
        total_loss = total_count = 0
        try:
            for clean in self.loaders[split]:
                mask = (torch.rand(clean.shape, generator=rng) < rate).to(self.device)
                clean = clean.to(self.device)
                if not mask.any():
                    continue
                x = clean.masked_fill(mask, self.mask_id)
                t = torch.full((len(clean),), 1 - rate, device=self.device)
                loss, count = masked_cross_entropy(self.model(x, t), clean, mask)
                total_loss += loss.item()
                total_count += count
        finally:
            self.model.train(was_training)
        if not total_count or not math.isfinite(total_loss):
            raise ValueError('Evaluation needs finite loss and nonempty masked targets')
        return total_loss / total_count

    def state(self):
        numpy_state = np.random.get_state()
        return {
            'format_version': 1, 'config': self.config, 'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(), 'next_epoch': self.next_epoch,
            'global_step': self.global_step, 'best_loss': self.best_loss,
            'best_epoch': self.best_epoch, 'bad_epochs': self.bad_epochs,
            'history': self.history, 'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else [],
            'python_rng': random.getstate(),
            'numpy_rng': [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            'loader_rng': {name: loader.generator.get_state()
                           for name, loader in self.loaders.items() if loader.generator is not None},
        }

    def load_checkpoint(self, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        # The CLI permits only extending max_epochs on resume.
        old, new = json.loads(json.dumps(state['config'])), json.loads(json.dumps(self.config))
        old['training']['max_epochs'] = new['training']['max_epochs']
        if old != new:
            raise ValueError('Resume config differs from the saved experiment')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        for name in ['next_epoch', 'global_step', 'best_loss', 'best_epoch', 'bad_epochs', 'history']:
            setattr(self, name, state[name])
        torch.set_rng_state(state['torch_rng'])
        if self.device.type == 'cuda' and state['cuda_rng']:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['python_rng'])
        name, keys, pos, has_gauss, cached = state['numpy_rng']
        np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
        for name, rng in state['loader_rng'].items():
            self.loaders[name].generator.set_state(rng)
        # Recover a best checkpoint saved just before an interrupted last.pt write.
        best_path = self.output_dir / 'best.pt'
        if best_path.exists():
            best = torch.load(best_path, map_location='cpu', weights_only=True)
            if best['next_epoch'] > self.next_epoch:
                raise ValueError('best.pt is newer than this checkpoint; resume from best.pt')
        if not best_path.exists():
            raise ValueError('Resume requires the original run directory and best.pt')

    def write_metrics(self):
        path = self.output_dir / 'metrics.jsonl'
        temp = path.with_suffix('.tmp')
        temp.write_text(''.join(json.dumps(row) + '\n' for row in self.history))
        temp.replace(path)

    def fit(self):
        write_json(self.output_dir / 'config.json', self.config)
        self.write_metrics()
        for epoch in range(self.next_epoch, self.training['max_epochs']):
            if self.bad_epochs >= self.training['early_stopping_patience']:
                break
            train_loss = self.train_one_epoch()
            dev_loss = self.evaluate()
            improved = dev_loss < self.best_loss
            if improved:
                self.best_loss, self.best_epoch, self.bad_epochs = dev_loss, epoch + 1, 0
            else:
                self.bad_epochs += 1
            self.next_epoch = epoch + 1
            row = dict(epoch=self.next_epoch, train_loss=train_loss,
                       dev_loss=dev_loss, optimizer_updates=self.global_step)
            self.history.append(row)
            state = self.state()
            if improved:
                atomic_save(self.output_dir / 'best.pt', state)
            atomic_save(self.output_dir / 'last.pt', state)
            self.write_metrics()
            print(json.dumps(row), flush=True)
        best = torch.load(self.output_dir / 'best.pt', map_location='cpu', weights_only=True)
        self.model.load_state_dict(best['model'])
        summary = dict(selected_epoch=self.best_epoch, masked_dev_loss=self.best_loss,
                       masked_test_loss=self.evaluate('test'), epochs_completed=self.next_epoch,
                       optimizer_updates=self.global_step,
                       parameter_count=sum(p.numel() for p in self.model.parameters()),
                       smoke_test=self.config['data'].get('smoke_test', False))
        write_json(self.output_dir / 'summary.json', summary)
        return summary
