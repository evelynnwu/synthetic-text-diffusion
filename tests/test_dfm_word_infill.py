import unittest
from functools import partial

import torch

from dfm.joint_sampling import draw_joint_spans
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
            classes=classes, batch_size=32, generator=torch.Generator().manual_seed(42), cache_cap=10_000, stats={},
        )
        self.assertEqual(set(map(tuple, generated[:-1].tolist())), {(1, 1, 2, 2, pad_id), (2, 2, 1, 1, pad_id)})
        self.assertTrue(torch.equal(generated[-1], source[-1]))

    def test_cached_joint_boundary_condition_multiplies_all_suffix_masses(self):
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
        for cap in (0, 1, 10_000):
            with self.subTest(cache_cap=cap):
                stats = {}
                generated = draw_joint_spans(
                    predict, source, mask, [[(0, 3)]] * len(source), temperature=1, mask_id=4, pad_id=5,
                    classes=classes, batch_size=32, generator=torch.Generator().manual_seed(42),
                    cache_cap=cap, stats=stats,
                )
                self.assertLessEqual(stats["peak_cached"], cap)
                self.assertEqual(bool(stats["capped_rounds"]), cap < 10_000)
                self.assertAlmostEqual(float(generated[:, 0].eq(0).float().mean()), 0.06 / 0.16, delta=0.055)
                self.assertTrue(torch.equal(generated[:, 1:], source[:, 1:]))
