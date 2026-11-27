"""Export a train-only Meta DFM infill pool for one LM training seed."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import torch

from .data import prepare
from .model import DFMModel
from .sampling import infill
from .trainer import write_json


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def export_pool(model, blocks, tokenizer, config, output_dir, batch_size=16,
                max_blocks=None, checkpoint=None):
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    if batch_size < 1 or (max_blocks is not None and max_blocks < 1):
        raise ValueError('batch_size and max_blocks must be positive')
    count = min(len(blocks), max_blocks) if max_blocks else len(blocks)
    if count < 1:
        raise ValueError('Empty source pool')
    output.parent.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    settings = config['sampling']
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / 'pool'
        stage.mkdir()
        generated = masks = None
        try:
            generated = np.lib.format.open_memmap(stage / 'dfm_train.npy', mode='w+',
                dtype=np.int32, shape=(count, config['data']['seq_len']))
            masks = np.lib.format.open_memmap(stage / 'edit_masks.npy', mode='w+',
                dtype=np.bool_, shape=generated.shape)
            np.save(stage / 'source_indices.npy', np.arange(count, dtype=np.int64), allow_pickle=False)
            changed = masked = 0
            examples = []
            for start in range(0, count, batch_size):
                clean = torch.from_numpy(np.array(blocks[start:min(start + batch_size, count)],
                                                 dtype=np.int64)).to(device)
                if tokenizer.pad_token_id is not None and clean.eq(tokenizer.pad_token_id).any():
                    raise ValueError('Clean source cannot contain [PAD]')
                # Record batch size: changing it changes the per-batch RNG streams.
                result, edit_mask = infill(model, clean, tokenizer.mask_token_id,
                    mask_rate=settings['mask_rate'], steps=settings['steps'],
                    temperature=settings['temperature'], seed=settings['seed'] + start,
                    forbidden_ids=(tokenizer.pad_token_id,))
                values, edits = result.cpu().numpy(), edit_mask.cpu().numpy()
                generated[start:start + len(clean)] = values
                masks[start:start + len(clean)] = edits
                changed += int((result != clean).sum().item())
                masked += int(edit_mask.sum().item())
                for row in range(min(len(clean), 8 - len(examples))):
                    examples.append({'source_index': start + row,
                        'original': tokenizer.decode(clean[row].tolist()),
                        'infilled': tokenizer.decode(result[row].tolist())})
                print(f'Generated {start + len(clean)}/{count} blocks', flush=True)
            generated.flush()
            masks.flush()
        finally:
            del generated, masks
        write_json(stage / 'examples.json', examples)
        total = count * config['data']['seq_len']
        metadata = {'source_split': 'train', 'source_blocks': count,
            'smoke_test': config['data'].get('smoke_test', False),
            'config': config, 'sampling_batch_size': batch_size,
            'checkpoint': str(Path(checkpoint).resolve()) if checkpoint else None,
            'checkpoint_sha256': file_hash(checkpoint) if checkpoint else None,
            'masked_tokens': masked, 'changed_tokens': changed, 'total_tokens': total,
            'realized_mask_rate': masked / total, 'changed_fraction_all': changed / total,
            'changed_fraction_masked': changed / masked if masked else 0.0,
            'files_sha256': {name: file_hash(stage / name) for name in
                ('dfm_train.npy', 'edit_masks.npy', 'source_indices.npy')}}
        write_json(stage / 'metadata.json', metadata)
        # Publish the complete pool as a directory, never a partially written array.
        stage.rename(output)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-blocks', type=int, help='Export a prefix for integration checks')
    parser.add_argument('--seed', type=int, help='Match the LM training seed for a mixed-data run.')
    parser.add_argument('--temperature', type=float)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error(f'Output directory already exists: {args.output_dir}')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = state['config']
    expected_data = dict(config['data'])
    tokenizer, loaders = prepare(config, split_names=('train',))
    if config['data'] != expected_data:
        raise ValueError('Data/tokenizer provenance differs from the checkpoint')
    for key in ['seed', 'temperature']:
        if getattr(args, key) is not None:
            config['sampling'][key] = getattr(args, key)
    model = DFMModel(**config['model']).to(args.device)
    model.load_state_dict(state['model'])
    export_pool(model, loaders['train'].dataset.blocks, tokenizer, config,
                args.output_dir, args.batch_size, args.max_blocks, args.checkpoint)


if __name__ == '__main__':
    main()
