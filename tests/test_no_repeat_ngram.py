import unittest
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decoding.beam_search import beam_search_decode
from decoding.greedy import greedy_decode
from decoding.no_repeat_ngram import (
    suppress_repeated_ngrams,
    validate_no_repeat_ngram_size
)


class RepeatingTokenizer:
    eos_token_id = 1

    def encode(self, prompt, return_tensors):
        return torch.tensor([[0, 2, 3]])

    def decode(self, token_ids, skip_special_tokens):
        return " ".join(str(token_id) for token_id in token_ids.tolist())


class RepeatingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.marker = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids):
        logits = torch.full((1, input_ids.shape[-1], 5), -10.0)
        logits[..., 1] = 0.0
        logits[..., 2] = 10.0
        logits[..., 3] = 9.0
        logits[..., 4] = 8.0
        return type("Output", (), {"logits": logits})()


class TestNoRepeatNgram(unittest.TestCase):
    def test_suppresses_tokens_that_repeat_an_existing_trigram(self):
        input_ids = torch.tensor([[10, 20, 30, 40, 10, 20]])
        logits = torch.zeros((1, 50))

        filtered = suppress_repeated_ngrams(input_ids, logits, 3)

        self.assertEqual(filtered[0, 30].item(), float("-inf"))
        self.assertEqual(filtered[0, 31].item(), 0.0)
        self.assertEqual(logits[0, 30].item(), 0.0)

    def test_ngram_size_one_blocks_any_token_already_seen(self):
        input_ids = torch.tensor([[1, 2, 1]])
        logits = torch.zeros((1, 4))

        filtered = suppress_repeated_ngrams(input_ids, logits, 1)

        self.assertEqual(filtered[0, 1].item(), float("-inf"))
        self.assertEqual(filtered[0, 2].item(), float("-inf"))
        self.assertEqual(filtered[0, 3].item(), 0.0)

    def test_invalid_ngram_size_is_rejected(self):
        for value in (-1, 1.5, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_no_repeat_ngram_size(value)

    def test_greedy_and_beam_apply_the_ngram_constraint(self):
        for decode_function, parameters in (
            (greedy_decode, {}),
            (beam_search_decode, {"beam_width": 1})
        ):
            with self.subTest(decoder=decode_function.__name__):
                unconstrained = decode_function(
                    RepeatingModel(),
                    RepeatingTokenizer(),
                    "prompt",
                    max_new_tokens=6,
                    min_new_tokens=6,
                    **parameters
                )
                constrained = decode_function(
                    RepeatingModel(),
                    RepeatingTokenizer(),
                    "prompt",
                    max_new_tokens=6,
                    min_new_tokens=6,
                    no_repeat_ngram_size=3,
                    **parameters
                )

                self.assertNotEqual(constrained, unconstrained)
                self.assertIn("3", constrained)


if __name__ == "__main__":
    unittest.main()
