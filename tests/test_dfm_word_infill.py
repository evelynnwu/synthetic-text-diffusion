import unittest
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from dfm.baseline import DiscreteFlowModel
from dfm.joint_sampling import CUDAScoreBatches, draw_joint_spans
from dfm.sampling import vocabulary, word_groups, word_schedule
from gpt2LM.data import load_tokenizer


class WordInfillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer()
        cls.token_bytes, cls.classes = vocabulary(cls.tokenizer)

    def test_whole_words_respect_decoded_separators(self):
        ids = self.tokenizer(
            'unbelievably\nbeta\talpha.[EOS]And "hello"', add_special_tokens=False,
        )["input_ids"]
        find_words = partial(word_groups, token_bytes=self.token_bytes, classes=self.classes.tolist())
        groups = list(find_words(ids))
        self.assertEqual(
            [b"".join(self.token_bytes[ids[i]] for i in indices).strip() for indices in groups],
            [b"unbelievably", b"beta", b"alpha", b"And", b"hello"],
        )
        self.assertTrue(any(len(indices) > 1 for indices in groups))

        tokens = torch.tensor([ids] * 8)
        mask, _ = word_schedule(tokens, 0.32, torch.Generator().manual_seed(42), find_words)
        self.assertFalse(mask[self.classes[tokens] < 0].any())
        for indices in groups:
            self.assertTrue(torch.equal(mask[:, indices], mask[:, indices[:1]].expand(-1, len(indices))))
        self.assertTrue((mask.sum(dim=1) >= round(len(ids) * 0.32)).all())

    @torch.inference_mode()
    def test_single_position_scoring_matches_mask_scoring(self):
        model = DiscreteFlowModel(vocab_size=16, seq_len=4, width=16, layers=1, heads=2).eval()
        tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
        time = torch.tensor([[0.25], [0.5], [0.75]])
        positions = torch.tensor([3, 0, 2])
        mask = torch.zeros_like(tokens, dtype=torch.bool).scatter_(1, positions[:, None], True)
        torch.testing.assert_close(model.score_positions(tokens, time, positions), model(tokens, time, mask),
                                   rtol=0, atol=0)

    def test_sequential_joint_infill_commits_each_word_before_the_next(self):
        mask_id, pad_id = 3, 4
        classes = torch.tensor([0, 0, 0, -1, -1])

        def predict(tokens, time, update):
            self.assertTrue((update.sum(dim=1) == 1).all())
            torch.testing.assert_close(time[:, 0], tokens.ne(mask_id).float().mean(dim=1))
            rows, positions = update.nonzero(as_tuple=True)
            other_start = torch.where(positions < 2, 2, 0)
            other_positions = other_start[:, None] + torch.arange(2)
            visible = tokens[rows[:, None], other_positions].ne(mask_id).sum(dim=1)
            self.assertTrue((visible.ne(1)).all())
            logits = torch.full((len(rows), len(classes)), -torch.inf)
            logits[torch.arange(len(rows)), 1 + visible.eq(2).long()] = 0
            return logits

        source = torch.tensor([[0, 0, 0, 0, pad_id]] * 65)
        mask = torch.tensor([[True, True, True, True, False]] * 64 + [[False] * 5])
        schedule = [[(0, 2), (2, 2)]] * 64 + [[]]
        generated = draw_joint_spans(
            predict, source, mask, schedule, temperature=1, mask_id=mask_id, pad_id=pad_id,
            classes=classes, batch_size=32, generator=torch.Generator().manual_seed(42),
        )
        self.assertEqual(set(map(tuple, generated[:-1].tolist())), {(1, 1, 2, 2, pad_id), (2, 2, 1, 1, pad_id)})
        self.assertTrue(torch.equal(generated[-1], source[-1]))

    def test_later_boundary_mass_does_not_reweight_the_first_piece(self):
        classes = torch.tensor([0, 0, 1, 1, -1, -1])

        def predict(tokens, _time, update):
            rows, positions = update.nonzero(as_tuple=True)
            logits = torch.full((len(rows), len(classes)), -torch.inf)
            first = positions == 0
            logits[first, :2] = 0
            second = positions == 1
            legal_second = torch.where(tokens[rows[second], 0] == 0, 0.1, 0.5)
            logits[second, 2] = legal_second.log()
            logits[second, 0] = (1 - legal_second).log()
            third = positions == 2
            legal_third = torch.where(tokens[rows[third], 0] == 0, 0.6, 0.2)
            logits[third, 3] = legal_third.log()
            logits[third, 0] = (1 - legal_third).log()
            return logits

        source = torch.tensor([[0, 2, 3, 5]] * 768)
        mask = torch.tensor([[True, True, True, False]]).expand_as(source)
        generated = draw_joint_spans(
            predict, source, mask, [[(0, 3)]] * len(source), temperature=1, mask_id=4, pad_id=5,
            classes=classes, batch_size=32, generator=torch.Generator().manual_seed(42),
        )
        self.assertAlmostEqual(float(generated[:, 0].eq(0).float().mean()), 0.5, delta=0.055)
        self.assertTrue(torch.equal(generated[:, 1:], source[:, 1:]))

    def test_bounded_infill_draws_once_per_piece_even_with_tiny_legal_mass(self):
        classes = torch.tensor([0, 1, -1, -1])
        mask_id, pad_id = 2, 3

        def predict(tokens, time, update):
            torch.testing.assert_close(time[:, 0], tokens.ne(mask_id).float().mean(dim=1))
            rows, positions = update.nonzero(as_tuple=True)
            logits = torch.full((len(rows), 4), -torch.inf)
            logits[torch.arange(len(rows)), positions % 2] = -1000
            logits[torch.arange(len(rows)), 1 - positions % 2] = 0
            return logits

        tokens = torch.tensor([[0, 1, 0, 1], [0, 1, 0, pad_id], [0, 1, 0, 1]])
        mask = torch.tensor([[True] * 4, [True, True, True, False], [False] * 4])
        stats = {}
        result = draw_joint_spans(
            predict, tokens, mask, [[(0, 3), (3, 1)], [(0, 1), (1, 2)], []],
            temperature=1, mask_id=mask_id, pad_id=pad_id, classes=classes, batch_size=3,
            generator=torch.Generator().manual_seed(11), stats=stats,
        )
        self.assertTrue(torch.equal(tokens, result))
        self.assertEqual(stats, {"scored_rows": 7, "scoring_calls": 4})

    def test_cuda_memory_backoff_reuses_the_draws_and_keeps_the_smaller_batch(self):
        attempts = []

        def score(tokens, _counts, _positions, _boundary, uniforms):
            attempts.append(len(tokens))
            if len(tokens) > 2:
                raise torch.OutOfMemoryError("Injected CUDA memory pressure")
            return (tokens[:, 0] + (uniforms * 10).long()).numpy()

        device = torch.device("cuda")
        stats = {}
        scorer = CUDAScoreBatches(score, 8, device, stats)
        inputs = (torch.arange(8)[:, None], *([torch.zeros(8)] * 3), torch.arange(8) / 10)
        with patch("torch.cuda.empty_cache"), patch("torch.cuda.synchronize"):
            np.testing.assert_array_equal(scorer(*inputs), np.arange(8) * 2)
            self.assertEqual(attempts, [8, 4, 2, 2, 2, 2])
            attempts.clear()
            resumed = CUDAScoreBatches(score, 8, device, stats.copy())
            np.testing.assert_array_equal(resumed(*inputs), np.arange(8) * 2)
        self.assertEqual(stats["cuda_scoring_rows"], 2)
        self.assertEqual(attempts, [2, 2, 2, 2])
