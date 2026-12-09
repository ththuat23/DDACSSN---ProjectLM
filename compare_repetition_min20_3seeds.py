import csv
import json
from pathlib import Path

from decoding.beam_search import beam_search_decode
from decoding.greedy import greedy_decode
from evaluation.repetition import repetition_rate
from models.model_loader import load_model
from run_experiments_min20_3seeds import (
    MAX_NEW_TOKENS,
    MIN_NEW_TOKENS,
    PROMPT_FILE,
    PROMPT_LIMIT,
    load_prompts,
    select_prompts
)


BASE_DIR = Path(__file__).resolve().parent
BASELINE_FILE = BASE_DIR / "results" / "evaluation_details_min20_3seeds.json"
OUTPUT_FILE = BASE_DIR / "results" / "repetition_comparison_min20_3seeds.csv"
DETAIL_FILE = BASE_DIR / "results" / "repetition_comparison_details_min20_3seeds.json"
NO_REPEAT_NGRAM_SIZE = 3


def load_baseline_rates():
    if not BASELINE_FILE.exists():
        raise FileNotFoundError(f"Không tìm thấy {BASELINE_FILE.name}")

    with open(BASELINE_FILE, "r", encoding="utf-8") as file:
        results = json.load(file)

    rates_by_method = {"Greedy": {}, "Beam Search": {}}
    for item in results:
        method = item.get("method")
        if method not in rates_by_method:
            continue
        prompt_rates = rates_by_method[method].setdefault(
            item["prompt_id"], []
        )
        prompt_rates.append(item["repetition_rate"])

    return rates_by_method


def average(values):
    if not values:
        raise ValueError("Không có repetition rate để tổng hợp")
    return sum(values) / len(values)


def main():
    prompts = select_prompts(
        load_prompts(PROMPT_FILE),
        PROMPT_LIMIT
    )
    baseline_rates = load_baseline_rates()

    model, tokenizer = load_model("gpt2")
    decoders = [
        (
            "Greedy",
            greedy_decode,
            {"min_new_tokens": MIN_NEW_TOKENS}
        ),
        (
            "Beam Search",
            beam_search_decode,
            {
                "beam_width": 5,
                "length_penalty": 0.6,
                "min_new_tokens": MIN_NEW_TOKENS
            }
        )
    ]

    comparison = []
    generated_details = []
    for method, decode_function, parameters in decoders:
        method_baseline = baseline_rates[method]
        selected_ids = {item["id"] for item in prompts}
        if selected_ids != set(method_baseline):
            raise ValueError(
                f"Prompt IDs trong baseline của {method} không khớp "
                "với bộ prompt được chọn"
            )

        before_by_prompt = {
            prompt_id: average(rates)
            for prompt_id, rates in method_baseline.items()
        }
        after_rates = []

        for index, item in enumerate(prompts, start=1):
            print(f"{method}: generating prompt {index}/{len(prompts)}")
            generated_text = decode_function(
                model,
                tokenizer,
                item["prompt"],
                max_new_tokens=MAX_NEW_TOKENS,
                no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
                **parameters
            )
            after_rate = repetition_rate(generated_text, n=3)
            after_rates.append(after_rate)
            generated_details.append({
                "method": method,
                "prompt_id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "generated_text": generated_text,
                "repetition_rate_after_percent": after_rate
            })
            print("Generated text (no_repeat_ngram_size=3):")
            print(generated_text)
            print(f"Repetition rate after: {after_rate:.2f}%")

        before_mean = average(list(before_by_prompt.values()))
        after_mean = average(after_rates)
        comparison.append({
            "method": method,
            "samples_before": len(before_by_prompt),
            "samples_after": len(after_rates),
            "repetition_rate_before_mean_percent": before_mean,
            "repetition_rate_after_mean_percent": after_mean,
            "repetition_rate_decrease_percentage_points": before_mean - after_mean
        })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=comparison[0].keys())
        writer.writeheader()
        writer.writerows(comparison)

    with open(DETAIL_FILE, "w", encoding="utf-8") as file:
        json.dump(
            generated_details,
            file,
            ensure_ascii=False,
            indent=2
        )

    for row in comparison:
        print(
            f"{row['method']}: {row['repetition_rate_before_mean_percent']:.2f}% "
            f"-> {row['repetition_rate_after_mean_percent']:.2f}% "
            f"(decrease "
            f"{row['repetition_rate_decrease_percentage_points']:.2f} pp)"
        )
    print("Saved:", OUTPUT_FILE)
    print("Generated texts saved:", DETAIL_FILE)


if __name__ == "__main__":
    main()