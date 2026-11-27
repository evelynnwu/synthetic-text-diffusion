"""Use the same tokenizer and corpus split/packing as the AR experiments."""
import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader

from gpt2LM.data import (DATASET, DATASET_REVISION, DATASET_TEXT_SHA256,
                        TokenBlockDataset, load_tokenizer, prepare_data)


def tokenizer_hash(tokenizer):
    return hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()


def prepare(config, *, split_names=('train', 'val', 'test')):
    data = config['data']
    tokenizer = load_tokenizer(data['tokenizer_path'])
    if len(tokenizer) != 8192 or tokenizer.mask_token_id is None:
        raise ValueError('DFM requires the shared 8192-entry tokenizer with [MASK]')
    if data.get('smoke_test', False):
        # Repeating toy sequences test learning without downloading BabyLM.
        rng = np.random.default_rng(0)
        loaders = {}
        for split, count in [('train', 16), ('val', 8), ('test', 8)]:
            patterns = rng.integers(4, 20, (count, 4), dtype=np.int32)
            if split not in split_names:
                continue
            blocks = np.tile(patterns, (1, (data['seq_len'] + 3) // 4))[:, :data['seq_len']]
            loaders[split] = DataLoader(TokenBlockDataset(blocks),
                batch_size=config['training']['batch_size'], shuffle=split == 'train',
                generator=torch.Generator().manual_seed(config['training']['seed']))
    else:
        if data['dataset_name'] != DATASET:
            raise ValueError('Use the shared pinned BabyLM corpus')
        _, loaders = prepare_data(config, tokenizer=tokenizer, split_names=split_names)
    # Scan the already loaded blocks in chunks; real clean text must not contain masks.
    for loader in loaders.values():
        blocks = loader.dataset.blocks
        for start in range(0, len(blocks), 8192):
            if np.any(blocks[start:start + 8192] == tokenizer.mask_token_id):
                raise ValueError('Clean corpus contains the reserved [MASK] token')
    config['model'].update(vocab_size=len(tokenizer), seq_len=data['seq_len'])
    config['data'].update(mask_token_id=tokenizer.mask_token_id,
                          tokenizer_sha256=tokenizer_hash(tokenizer),
                          dataset_revision=None if data.get('smoke_test') else DATASET_REVISION,
                          corpus_sha256=None if data.get('smoke_test') else DATASET_TEXT_SHA256)
    return tokenizer, loaders
