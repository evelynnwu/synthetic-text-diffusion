"""Run with python -m dfm.train --output-dir dfm/results/seed11."""
import argparse
import hashlib
import importlib.metadata
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from .data import prepare
from .model import DFMModel
from .trainer import Trainer

DEFAULT_CONFIG = Path(__file__).parent / 'configs' / 'babylm.json'


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate(config):
    t = config['training']
    for key in ('batch_size', 'gradient_accumulation_steps', 'max_epochs', 'early_stopping_patience'):
        if not isinstance(t[key], int) or t[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if not 0 < t['eval_mask_rate'] < 1 or t['learning_rate'] <= 0 or t['gradient_clip_norm'] <= 0:
        raise ValueError('Invalid masking rate, learning rate, or gradient clipping')
    if t['weight_decay'] < 0 or not 0 <= t['seed'] < 2**32:
        raise ValueError('Invalid weight decay or seed')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--resume', type=Path, help='Original run last.pt (or best.pt after an interrupted save)')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--max-epochs', type=int)
    parser.add_argument('--smoke-test', action='store_true', help='Tiny model and toy blocks; no corpus download')
    args = parser.parse_args(argv)
    if args.resume:
        if args.config or args.seed is not None or args.smoke_test:
            parser.error('Resume uses the saved config; only --max-epochs may change it')
        config = torch.load(args.resume, map_location='cpu', weights_only=True)['config']
        output = args.resume.resolve().parent
        if args.output_dir and args.output_dir.resolve() != output:
            parser.error('Resume must use the original output directory')
    else:
        if args.output_dir is None:
            parser.error('--output-dir is required for a new run')
        output = args.output_dir
        if output.exists():
            parser.error(f'Output directory already exists: {output}')
        config = json.loads((args.config or DEFAULT_CONFIG).read_text())
        if args.seed is not None:
            config['training']['seed'] = args.seed
        if args.smoke_test:
            config['model'].update(width=32, layers=1, heads=4, dropout=0.0)
            config['data']['smoke_test'] = True
            config['training'].update(batch_size=4, gradient_accumulation_steps=1, max_epochs=2)
        try:
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
            dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True))
        except (OSError, subprocess.CalledProcessError):
            commit, dirty = None, None
        config['provenance'] = {'git_commit': commit, 'git_dirty': dirty,
            'torch': str(torch.__version__), 'flow_matching': importlib.metadata.version('flow-matching'),
            'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted(Path(__file__).parent.glob('*.py'))}}
    if args.max_epochs is not None:
        config['training']['max_epochs'] = args.max_epochs
    validate(config)
    seed_all(config['training']['seed'])
    tokenizer, loaders = prepare(config)
    model = DFMModel(**config['model'])
    trainer = Trainer(model, loaders, config, output, args.device)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    else:
        tokenizer.save_pretrained(output / 'tokenizer')
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}; device: {args.device}', flush=True)
    trainer.fit()


if __name__ == '__main__':
    main()
