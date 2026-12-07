import time
import torch

from models.model_loader import load_model

from decoding.greedy import greedy_decode
from decoding.beam_search import beam_search_decode
from decoding.temperature import temperature_decode
from decoding.top_k import top_k_decode
from decoding.top_p import top_p_decode
from evaluation.repetition import repetition_rate


# TẢI MODEL
model, tokenizer = load_model()

prompt = "Artificial intelligence is"
max_tokens = 50
min_tokens = 20

# HÀM ĐO THỜI GIAN
def run_strategy(name, decode_function, compare_repetition=False, **kwargs):
    print(f"\n{name} -")
    kwargs = dict(kwargs)
    kwargs.setdefault("min_new_tokens", min_tokens)

    before_rate = None
    if compare_repetition:
        before_text = decode_function(
            model, tokenizer, prompt,
            max_new_tokens=max_tokens,
            **kwargs
        )
        before_rate = repetition_rate(before_text, n=3)
        kwargs["no_repeat_ngram_size"] = 3

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    generated_text = decode_function(
        model, tokenizer, prompt,
        max_new_tokens=max_tokens,
        **kwargs
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    latency = time.perf_counter() - start_time

    print("Generated text:")
    print(generated_text)
    print(f"Latency: {latency:.4f} seconds")

    if compare_repetition:
        print(f"Repetition rate before: {before_rate:.2f}%")
        print(
            "Repetition rate after (no_repeat_ngram_size=3): "
            f"{repetition_rate(generated_text, n=3):.2f}%"
        )

    return latency


# CHẠY 5 PHƯƠNG PHÁP
results = {}

results["Greedy"] = run_strategy(
    "GREEDY",
    greedy_decode,
    compare_repetition=True
)

results["Beam Search"] = run_strategy(
    "BEAM SEARCH",
    beam_search_decode,
    compare_repetition=True,
    beam_width=5
)

results["Temperature"] = run_strategy(
    "TEMPERATURE",
    temperature_decode,
    temperature=0.8
)

results["Top-k"] = run_strategy(
    "TOP-K",
    top_k_decode,
    top_k=50
)

results["Top-p"] = run_strategy(
    "TOP-P",
    top_p_decode,
    top_p=0.9
)

# # TỔNG HỢP THỜI GIAN
# print("\n" + "=" * 45)
# print("TỔNG HỢP THỜI GIAN SINH VĂN BẢN")
# print("=" * 45)

# for name, elapsed in results.items():
#     print(f"{name:<15}: {elapsed:.4f} seconds")

# print("=" * 45)