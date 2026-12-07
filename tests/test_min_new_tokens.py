import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decoding.beam_search import beam_search_decode
from decoding.combined import combined_decode
from decoding.greedy import greedy_decode
from decoding.temperature import temperature_decode
from decoding.top_k import top_k_decode
from decoding.top_p import top_p_decode
from evaluate_results_min20_3seeds import summarize_results


class FakeTokenizer:
    eos_token_id = 1

    def encode(self, prompt, return_tensors):
        return torch.tensor([[0]])

    def decode(self, token_ids, skip_special_tokens):
        return " ".join(
            str(token_id)
            for token_id in token_ids.tolist()
            if token_id != self.eos_token_id
        )


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.marker = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids):
        logits = torch.full(
            (1, input_ids.shape[-1], 4),
            float("-inf"),
            device=input_ids.device
        )
        logits[..., 1] = 1000
        logits[..., 2] = 0
        return SimpleNamespace(logits=logits)


class TestMinimumGeneratedTokens(unittest.TestCase):
    def test_decoders_suppress_eos_until_minimum_length(self):
        cases = [
            (greedy_decode, {}),
            (beam_search_decode, {"beam_width": 1}),
            (temperature_decode, {}),
            (top_k_decode, {"top_k": 1}),
            (top_p_decode, {"top_p": 0.9}),
            (combined_decode, {"top_k": 1})
        ]

        for decode_function, parameters in cases:
            with self.subTest(decoder=decode_function.__name__):
                result = decode_function(
                    FakeModel(),
                    FakeTokenizer(),
                    "prompt",
                    max_new_tokens=5,
                    min_new_tokens=2,
                    **parameters
                )

                self.assertEqual(result, "2 2")

    def test_minimum_cannot_exceed_maximum(self):
        with self.assertRaises(ValueError):
            greedy_decode(
                FakeModel(),
                FakeTokenizer(),
                "prompt",
                max_new_tokens=1,
                min_new_tokens=2
            )

    def test_summary_reports_mean_and_std_across_seed_means(self):
        results = [
            {"method": "Top-k", "seed": 1, "distinct_1": 0.0},
            {"method": "Top-k", "seed": 1, "distinct_1": 1.0},
            {"method": "Top-k", "seed": 2, "distinct_1": 1.0},
            {"method": "Top-k", "seed": 2, "distinct_1": 1.0},
            {"method": "Top-k", "seed": 3, "distinct_1": 1.5},
            {"method": "Top-k", "seed": 3, "distinct_1": 2.5}
        ]

        row = summarize_results(results)[0]

        self.assertEqual(row["samples"], 6)
        self.assertEqual(row["seeds"], 3)
        self.assertAlmostEqual(row["distinct_1_mean"], 7 / 6)
        self.assertAlmostEqual(row["distinct_1_std"], (7 / 12) ** 0.5)

    def test_summary_counts_unique_prompts_for_greedy_and_beam(self):
        results = [
            {"method": method, "prompt_id": prompt_id, "seed": seed}
            for method in ("Greedy", "Beam Search")
            for prompt_id in (1, 2)
            for seed in (42, 123, 2026)
        ]

        rows = summarize_results(results)

        self.assertEqual(
            {row["method"]: row["samples"] for row in rows},
            {"Greedy": 2, "Beam Search": 2}
        )


if __name__ == "__main__":
    unittest.main()
