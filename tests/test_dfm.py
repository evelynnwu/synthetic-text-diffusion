import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from dfm.flow import corrupt, masked_cross_entropy
from dfm.generate import export_pool
from dfm.model import DFMModel
from dfm.sampling import infill
from dfm.train import seed_all
from dfm.trainer import Trainer, atomic_save
from gpt2LM.data import TokenBlockDataset, load_tokenizer
from gpt2LM.mixed_data import load_synthetic_blocks


def fixture(epochs=2):
    config = {
        'model': dict(vocab_size=24, seq_len=8, width=16, layers=1, heads=2, dropout=0.1),
        'data': dict(mask_token_id=1, seq_len=8),
        'training': dict(learning_rate=0.01, weight_decay=0.0, seed=11, batch_size=2,
            gradient_accumulation_steps=2, gradient_clip_norm=1.0, max_epochs=epochs,
            early_stopping_patience=3, eval_mask_rate=0.3, eval_seed=42),
        'sampling': dict(mask_rate=0.3, steps=16, temperature=1.0, seed=42),
    }
    blocks = np.tile(np.arange(4, 12, dtype=np.int32), (7, 1))
    loaders = {name: DataLoader(TokenBlockDataset(blocks), batch_size=2,
        shuffle=name == 'train', generator=torch.Generator().manual_seed(11))
        for name in ['train', 'val', 'test']}
    return config, loaders


class DFMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_linear_path_endpoints_rate_and_masked_loss(self):
        clean = torch.full((200, 128), 4)
        x, _, mask = corrupt(clean, 1, torch.zeros(200))
        self.assertTrue(mask.all())
        x, _, mask = corrupt(clean, 1, torch.ones(200))
        self.assertFalse(mask.any())
        _, _, mask = corrupt(clean, 1, torch.full((200,), 0.7))
        self.assertAlmostEqual(mask.float().mean().item(), 0.3, delta=0.02)
        logits = torch.randn(2, 3, 8, requires_grad=True)
        targets = torch.full((2, 3), 4)
        mask = torch.tensor([[True, False, False], [False, True, False]])
        loss, count = masked_cross_entropy(logits, targets, mask)
        loss.backward()
        self.assertEqual(count, 2)
        self.assertEqual(logits.grad[~mask].abs().sum().item(), 0)
        zero, count = masked_cross_entropy(logits, targets, torch.zeros_like(mask))
        self.assertEqual((zero.item(), count), (0, 0))

    def test_bidirectional_model_and_tiny_batch_learning(self):
        seed_all(0)
        config, _ = fixture()
        config['model']['dropout'] = 0.0
        model = DFMModel(**config['model'])
        x = torch.tensor([[1, 4, 5, 6, 7, 8, 9, 10]])
        t = torch.tensor([0.7])
        before = model(x, t)
        changed = x.clone()
        changed[0, -1] = 11
        self.assertFalse(torch.allclose(before[:, 0], model(changed, t)[:, 0]))
        self.assertFalse(torch.allclose(before, model(x, torch.tensor([0.2]))))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
        target = x.clone()
        target[0, 0] = 12
        losses = []
        for _ in range(40):
            loss, _ = masked_cross_entropy(model(x, t), target, x == 1)
            losses.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertLess(losses[-1], losses[0] * 0.1)

    def test_solver_preserves_context_every_step_and_rng(self):
        config, _ = fixture()
        model = DFMModel(**config['model'])
        clean = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]])
        mask = torch.tensor([[True, False, True, False, True, False, False, True]])
        before_rng = torch.get_rng_state()
        trajectory, _ = infill(model, clean, 1, edit_mask=mask, return_intermediates=True)
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertTrue(model.training)
        self.assertEqual(trajectory.shape, (17, 1, 8))
        for i in range(17):
            self.assertTrue(torch.equal(trajectory[i][~mask], clean[~mask]))
            if i:
                visible = trajectory[i - 1] != 1
                self.assertTrue(torch.equal(trajectory[i][visible], trajectory[i - 1][visible]))
        self.assertFalse((trajectory[-1] == 1).any())
        again, _ = infill(model, clean, 1, edit_mask=mask)
        self.assertTrue(torch.equal(again, trajectory[-1]))
        unchanged, _ = infill(model, clean, 1, edit_mask=torch.zeros_like(mask))
        self.assertTrue(torch.equal(unchanged, clean))

    def test_dev_evaluation_is_fixed_and_does_not_consume_training_rng(self):
        config, loaders = fixture()
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(DFMModel(**config['model']), loaders, config, directory)
            rng = torch.get_rng_state()
            first = trainer.evaluate()
            self.assertEqual(first, trainer.evaluate())
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(trainer.model.training)

    def test_empty_mask_batch_does_not_update_parameters(self):
        config, loaders = fixture()
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(DFMModel(**config['model']), loaders, config, directory)
            before = {key: value.clone() for key, value in trainer.model.state_dict().items()}
            def no_masks(clean, mask_id):
                return clean, torch.ones(len(clean)), torch.zeros_like(clean, dtype=torch.bool)
            with patch('dfm.trainer.corrupt', side_effect=no_masks):
                with self.assertRaisesRegex(ValueError, 'No masked training targets'):
                    trainer.train_one_epoch()
            self.assertEqual(trainer.global_step, 0)
            for key, value in trainer.model.state_dict().items():
                self.assertTrue(torch.equal(value, before[key]))

    def test_resume_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed_all(19)
            config, loaders = fixture(2)
            uninterrupted = Trainer(DFMModel(**config['model']), loaders, config, root / 'full')
            uninterrupted.fit()
            full = torch.load(root / 'full/last.pt', weights_only=True)
            seed_all(19)
            config, loaders = fixture(1)
            short = Trainer(DFMModel(**config['model']), loaders, config, root / 'resume')
            short.fit()
            config, loaders = fixture(2)
            resumed = Trainer(DFMModel(**config['model']), loaders, config, root / 'resume')
            resumed.load_checkpoint(root / 'resume/last.pt')
            resumed.fit()
            actual = torch.load(root / 'resume/last.pt', weights_only=True)
            self.assertEqual(full['history'], actual['history'])
            for name in full['model']:
                self.assertTrue(torch.equal(full['model'][name], actual['model'][name]), name)

    def test_early_stopping_and_atomic_checkpoint_failure(self):
        config, loaders = fixture(10)
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(DFMModel(**config['model']), loaders, config, directory)
            with patch.object(trainer, 'train_one_epoch', return_value=1.0), \
                 patch.object(trainer, 'evaluate', side_effect=[2.0, 1.0, 2.0, 2.0, 2.0, 1.5]):
                summary = trainer.fit()
            self.assertEqual(summary['selected_epoch'], 2)
            self.assertEqual(summary['epochs_completed'], 5)
            path = Path(directory) / 'best.pt'
            original = path.read_bytes()
            def fail_save(state, temporary):
                temporary.write_bytes(b'incomplete')
                raise OSError('interrupted')
            with patch('dfm.trainer.torch.save', side_effect=fail_save):
                with self.assertRaises(OSError):
                    atomic_save(path, {})
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(path.with_suffix('.tmp').exists())

    def test_export_is_compatible_with_mixed_data_loader(self):
        tokenizer = load_tokenizer()
        config, _ = fixture()
        config['data'].update(seq_len=128, smoke_test=True)
        config['model'].update(vocab_size=len(tokenizer), seq_len=128, dropout=0)
        blocks = np.tile(np.arange(4, 132, dtype=np.int32), (3, 1))
        model = DFMModel(**config['model'])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'pool'
            metadata = export_pool(model, blocks, tokenizer, config, output, batch_size=2)
            synthetic = load_synthetic_blocks(output / 'dfm_train.npy', 128, len(tokenizer))
            masks = np.load(output / 'edit_masks.npy')
            self.assertTrue(np.array_equal(synthetic[~masks], blocks[~masks]))
            self.assertEqual(metadata['changed_tokens'], int((synthetic != blocks).sum()))
            self.assertEqual(metadata['masked_tokens'], int(masks.sum()))
            self.assertTrue(np.array_equal(np.load(output / 'source_indices.npy'), np.arange(3)))
            self.assertFalse(np.any(synthetic == tokenizer.mask_token_id))
            with self.assertRaises(FileExistsError):
                export_pool(model, blocks, tokenizer, config, output)


if __name__ == '__main__':
    unittest.main()
