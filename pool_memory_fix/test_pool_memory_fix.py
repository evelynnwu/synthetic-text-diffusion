"""Run from the repository root: python -m unittest pool_memory_fix.test_pool_memory_fix -v"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dfm import baseline as dfm_baseline, standard_pool_sampling
from dfm.joint_sampling import PrefixDistribution
from dfm.sampling import generate_batches as original_batches
from gpt2LM.data import load_tokenizer
from gpt2LM.mixed_data import dfm_pool_sampling
from pool_memory_fix.export import export_pool
from pool_memory_fix.sampler import CompactPrefixDistribution, draw_joint_spans

TEXT = (
    "Grandmother unbelievably kept the extraordinary marmalade beside the windowsill. [EOS] "
    "Meanwhile, Bartholomew's tremendously mischievous kittens investigated everything. [EOS] "
)


class PoolMemoryFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer()
        ids = cls.tokenizer(TEXT, add_special_tokens=False)["input_ids"]
        cls.tokens = torch.tensor((ids * (5 * 128 // len(ids) + 1))[:5 * 128]).reshape(5, 128)

    def model(self):
        torch.manual_seed(0)
        return dfm_baseline.DiscreteFlowModel(len(self.tokenizer), 128, width=8, layers=1, heads=2).eval()

    def test_compact_distribution_draws_like_the_original(self):
        generator = np.random.default_rng(1)
        token_ids = np.sort(generator.choice(500, 60, replace=False))
        probabilities = (generator.dirichlet(np.ones(80))[:60]).astype(np.float32)
        original, compact = PrefixDistribution(token_ids, probabilities), CompactPrefixDistribution(token_ids, probabilities)
        first, second = np.random.default_rng(2), np.random.default_rng(2)
        for step in range(200):
            if step % 7 == 0:
                token, mass = token_ids[step % 60], generator.random()
                self.assertEqual(original.restrict(token, mass), compact.restrict(token, mass))
            unconditional = step % 2 == 0
            self.assertEqual(original.sample(first, unconditional=unconditional),
                             compact.sample(second, unconditional=unconditional))
        self.assertTrue(np.array_equal(original.weights, compact.weights))

    def test_uncapped_pool_matches_the_current_sampler(self):
        model, device = self.model(), torch.device("cpu")
        loader = torch.utils.data.DataLoader(self.tokens, batch_size=2)
        expected = torch.cat([filled for _, filled in original_batches(
            model, loader, self.tokenizer, device, 11, batch_size=2)])
        with tempfile.TemporaryDirectory() as directory:
            output = export_pool(model, self.tokens, self.tokenizer, device, 11, Path(directory) / "pool",
                                 batch_size=2, cache_cap=10**9, log_every=10**6)
            pool = np.load(output / "dfm_train.npy")
            summary = json.loads((output / "summary.json").read_text())
        self.assertTrue(np.array_equal(pool, expected.numpy()))
        self.assertGreater(summary["peak_cached_prefixes"], 0)
        self.assertEqual(summary["capped_rounds"], 0)

    def test_resumed_pool_is_identical_and_accepted_for_training(self):
        model, device = self.model(), torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = dict(batch_size=2, cache_cap=50, checkpoint_every=1, log_every=10**6)
            whole = export_pool(model, self.tokens, self.tokenizer, device, 11, root / "whole", **settings)
            self.assertIsNone(export_pool(model, self.tokens, self.tokenizer, device, 11, root / "resumed",
                                          max_batches=1, **settings))
            self.assertTrue((root / "resumed.partial" / "checkpoint.pt").is_file())
            resumed = export_pool(model, self.tokens, self.tokenizer, device, 11, root / "resumed", **settings)
            self.assertTrue(np.array_equal(np.load(whole / "dfm_train.npy"), np.load(resumed / "dfm_train.npy")))
            self.assertFalse((root / "resumed.partial").exists())
            self.assertEqual(json.loads((resumed / "config.json").read_text())["resumes"], 1)
            self.assertEqual(dfm_pool_sampling(resumed / "dfm_train.npy"), standard_pool_sampling(11))
            with self.assertRaises(ValueError):
                export_pool(model, self.tokens, self.tokenizer, device, 11, root / "changed", max_batches=1,
                            **settings)
                export_pool(model, self.tokens, self.tokenizer, device, 11, root / "changed",
                            **{**settings, "cache_cap": 7})

    def test_capped_sampler_keeps_the_exact_word_distribution(self):
        # Same fixture as tests/test_dfm_word_infill.py: P(first token is 0 | valid word) = 0.06 / 0.16.
        classes = torch.tensor([0, 0, 1, 1, -1, -1])

        def predict(tokens, _time, update):
            rows, positions = update.nonzero(as_tuple=True)
            logits = torch.full((len(rows), len(classes)), -torch.inf)
            logits[positions == 0, :2] = 0
            second = positions == 1
            legal_second = torch.where(tokens[rows[second], 0] == 0, 0.1, 0.5)
            logits[second, 2], logits[second, 0] = legal_second.log(), (1 - legal_second).log()
            third = positions == 2
            legal_third = torch.where(tokens[rows[third], 0] == 0, 0.6, 0.2)
            logits[third, 3], logits[third, 0] = legal_third.log(), (1 - legal_third).log()
            return logits

        source = torch.tensor([[0, 2, 3, 5]] * 768)
        mask = torch.tensor([[True, True, True, False]]).expand_as(source)
        for cap in (0, 1):
            stats = {}
            generated = draw_joint_spans(
                predict, source, mask, [[(0, 3)]] * len(source), temperature=1, mask_id=4, pad_id=5,
                classes=classes, batch_size=32, generator=torch.Generator().manual_seed(42),
                cache_cap=cap, stats=stats,
            )
            self.assertGreater(stats["capped_rounds"], 0)
            self.assertAlmostEqual(float(generated[:, 0].eq(0).float().mean()), 0.06 / 0.16, delta=0.055)
            self.assertTrue(torch.equal(generated[:, 1:], source[:, 1:]))


if __name__ == "__main__":
    unittest.main()
