import unittest
from contextlib import redirect_stderr
from functools import partial
from io import StringIO
from unittest.mock import patch

import torch

from dfm import baseline
from dfm.research.word_infill import comparison_schemes, mask_groups, vocabulary, word_groups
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
        mask = mask_groups(tokens, 0.30, torch.Generator().manual_seed(42), groups=find_words)
        self.assertFalse(mask[self.classes[tokens] < 0].any())
        for indices in groups:
            self.assertTrue(torch.equal(mask[:, indices], mask[:, indices[:1]].expand(-1, len(indices))))
        self.assertTrue((mask.sum(dim=1) >= round(len(ids) * 0.30)).all())

    def test_infill_protects_separators_and_handles_uneven_masks(self):
        tokenizer = self.tokenizer
        space_word, word, period = tokenizer.convert_tokens_to_ids(["Ġthe", "a", "."])
        tokens = torch.tensor([[space_word, word, period, tokenizer.eos_token_id]] * 3)
        mask = torch.tensor([[False] * 4, [True, False, False, False], [True, True, False, False]])

        def prefer_separators(_tokens, _time, update):
            logits = torch.full((update.sum().item(), len(tokenizer)), -torch.inf)
            logits[:, tokenizer.eos_token_id] = 10
            logits[:, period] = 9
            logits[:, space_word] = 0
            logits[:, word] = 1
            return logits

        schemes = comparison_schemes(prefer_separators, tokenizer, torch.device("cpu"))
        boundary_sampler = schemes["boundary_sampling"][1]
        generated = boundary_sampler(tokens, mask, generator=torch.Generator().manual_seed(11))
        self.assertTrue(torch.equal(generated[~mask], tokens[~mask]))
        self.assertTrue(torch.equal(self.classes[generated], self.classes[tokens]))
        self.assertTrue(torch.equal(generated, tokens))

        lexical_sampler = schemes["eligible_tokens"][1]
        generated = lexical_sampler(tokens, mask, generator=torch.Generator().manual_seed(11))
        self.assertTrue(torch.equal(generated[~mask], tokens[~mask]))
        self.assertTrue((self.classes[generated[mask]] >= 0).all())

    def test_training_cli_rejects_whole_word_masking(self):
        stderr = StringIO()
        with (
            patch("sys.argv", ["dfm", "train", "--whole-words", "--output-dir", "unused"]),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as blocked,
        ):
            baseline.main()
        self.assertEqual(blocked.exception.code, 2)
        self.assertIn("unrecognized arguments: --whole-words", stderr.getvalue())
