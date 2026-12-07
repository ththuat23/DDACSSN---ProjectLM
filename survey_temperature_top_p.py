import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from decoding.combined import combined_decode
from evaluation.distinct_n import distinct_n
from evaluation.perplexity import calculate_perplexity
from models.model_loader import load_medium_model, load_model
from run_experiments_min20_3seeds import (
    MAX_NEW_TOKENS,
    MIN_NEW_TOKENS,
    PROMPT_FILE,
    SEEDS,
    load_prompts,
    select_prompts,
    set_seed,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RAW_FILE = RESULTS_DIR / "temperature_top_p_survey_20prompts.json"
SUMMARY_FILE = RESULTS_DIR / "temperature_top_p_survey_20prompts.csv"
PLOT_FILE = RESULTS_DIR / "temperature_top_p_survey_20prompts_distinct2_vs_perplexity.png"

TEMPERATURES = [0.7, 1.0, 1.3]
TOP_P_VALUES = [0.8, 0.9, 0.95]
PROMPT_COUNT = 20
PROMPTS_PER_CATEGORY = 5
PROMPT_SELECTION_SEED = 42


def save_raw_results(config, prompts, results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RAW_FILE, "w", encoding="utf-8") as file:
        json.dump(
            {
                "config": config,
                "prompts": prompts,
                "results": results
            },
            file,
            ensure_ascii=False,
            indent=2
        )


def load_or_start_results(config, prompts):
    if not RAW_FILE.exists():
        return []

    with open(RAW_FILE, "r", encoding="utf-8") as file:
        saved = json.load(file)

    if saved.get("config") != config or saved.get("prompts") != prompts:
        raise ValueError(
            f"{RAW_FILE} có cấu hình khác. Đổi tên hoặc xóa file trước "
            "khi bắt đầu khảo sát mới."
        )

    results = saved.get("results")
    if not isinstance(results, list):
        raise ValueError(f"Dữ liệu results trong {RAW_FILE} không hợp lệ")

    return results


def summarize_results(results):
    groups = {}

    for result in results:
        key = (result["temperature"], result["top_p"])
        groups.setdefault(key, []).append(result)

    summary = []
    for (temperature, top_p), samples in sorted(groups.items()):
        valid_distinct_2_scores = [
            item["distinct_2"]
            for item in samples
            if item["generated_text"].strip()
            and item["distinct_2"] is not None
        ]
        valid_perplexities = [
            item["perplexity"]
            for item in samples
            if item["generated_text"].strip()
            and item["perplexity"] is not None
        ]
        summary.append({
            "temperature": temperature,
            "top_p": top_p,
            "samples": len(samples),
            "valid_distinct_2_samples": len(valid_distinct_2_scores),
            "valid_perplexity_samples": len(valid_perplexities),
            "distinct_2": (
                sum(valid_distinct_2_scores) / len(valid_distinct_2_scores)
                if valid_distinct_2_scores
                else None
            ),
            "perplexity": (
                sum(valid_perplexities) / len(valid_perplexities)
                if valid_perplexities
                else None
            )
        })

    return summary


def save_summary(summary):
    with open(
        SUMMARY_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "temperature",
                "top_p",
                "samples",
                "valid_distinct_2_samples",
                "valid_perplexity_samples",
                "distinct_2",
                "perplexity"
            ]
        )
        writer.writeheader()
        writer.writerows(summary)


def plot_results(summary):
    colors = {
        0.7: "#1f77b4",
        1.0: "#ff7f0e",
        1.3: "#2ca02c"
    }
    markers = {
        0.8: "o",
        0.9: "s",
        0.95: "^"
    }

    fig, ax = plt.subplots(figsize=(10, 7))

    for item in summary:
        if item["perplexity"] is None or item["distinct_2"] is None:
            continue

        ax.scatter(
            item["perplexity"],
            item["distinct_2"],
            color=colors[item["temperature"]],
            marker=markers[item["top_p"]],
            s=90,
            label=(
                f"T={item['temperature']}, top-p={item['top_p']}"
            )
        )

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(
        unique.values(),
        unique.keys(),
        title="Configuration",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )
    ax.set_xlabel("Mean perplexity (GPT-2 Medium)")
    ax.set_ylabel("Mean Distinct-2")
    ax.set_title(
        "Temperature + Top-p: Distinct-2 vs Perplexity\n"
        "20 prompts (5/category) × 3 seeds"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_FILE, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    prompts = select_prompts(
        load_prompts(PROMPT_FILE),
        PROMPT_COUNT,
        seed=PROMPT_SELECTION_SEED
    )

    category_counts = {}
    for item in prompts:
        category = item["category"]
        category_counts[category] = category_counts.get(category, 0) + 1
    if (
        len(prompts) != PROMPT_COUNT
        or len(category_counts) != 4
        or any(
            count != PROMPTS_PER_CATEGORY
            for count in category_counts.values()
        )
    ):
        raise ValueError(
            "Khảo sát cần chọn 20 prompt, gồm 5 prompt từ mỗi category."
        )

    config = {
        "temperatures": TEMPERATURES,
        "top_p_values": TOP_P_VALUES,
        "seeds": SEEDS,
        "prompt_count": PROMPT_COUNT,
        "prompt_selection_seed": PROMPT_SELECTION_SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "min_new_tokens": MIN_NEW_TOKENS
    }
    results = load_or_start_results(config, prompts)
    completed = {
        (
            item["prompt_id"],
            item["temperature"],
            item["top_p"],
            item["seed"]
        )
        for item in results
    }

    total = (
        len(prompts)
        * len(SEEDS)
        * len(TEMPERATURES)
        * len(TOP_P_VALUES)
    )
    print(f"Survey samples: {total}; already completed: {len(completed)}")
    print("Loading GPT-2 for generation...")
    model, tokenizer = load_model("gpt2")
    print("Loading GPT-2 Medium for perplexity...")
    eval_model, eval_tokenizer = load_medium_model()

    current = len(completed)
    for temperature in TEMPERATURES:
        for top_p in TOP_P_VALUES:
            for prompt_item in prompts:
                for seed in SEEDS:
                    key = (
                        prompt_item["id"],
                        temperature,
                        top_p,
                        seed
                    )
                    if key in completed:
                        continue

                    current += 1
                    set_seed(seed)
                    print(
                        f"\n[{current}/{total}] "
                        f"Temperature={temperature}, top-p={top_p}, "
                        f"prompt_id={prompt_item['id']}, seed={seed}"
                    )

                    generated_text = combined_decode(
                        model,
                        tokenizer,
                        prompt_item["prompt"],
                        max_new_tokens=MAX_NEW_TOKENS,
                        min_new_tokens=MIN_NEW_TOKENS,
                        temperature=temperature,
                        top_p=top_p,
                        use_cache=True
                    )

                    if generated_text.strip():
                        distinct_2_score = distinct_n(
                            generated_text,
                            n=2
                        )
                        perplexity = calculate_perplexity(
                            eval_model,
                            eval_tokenizer,
                            prompt_item["prompt"],
                            generated_text
                        )
                    else:
                        print("Warning: Văn bản sinh ra đang rỗng")
                        distinct_2_score = None
                        perplexity = None

                    result = {
                        "prompt_id": prompt_item["id"],
                        "category": prompt_item["category"],
                        "prompt": prompt_item["prompt"],
                        "temperature": temperature,
                        "top_p": top_p,
                        "seed": seed,
                        "generated_text": generated_text,
                        "distinct_2": distinct_2_score,
                        "perplexity": perplexity
                    }
                    results.append(result)
                    completed.add(key)
                    save_raw_results(config, prompts, results)
                    distinct_2_display = (
                        f"{distinct_2_score:.4f}"
                        if distinct_2_score is not None
                        else "N/A (empty text)"
                    )
                    perplexity_display = (
                        f"{perplexity:.4f}"
                        if perplexity is not None
                        else "N/A (empty text)"
                    )
                    print(
                        f"Distinct-2: {distinct_2_display} | "
                        f"Perplexity: {perplexity_display}"
                    )

    if len(completed) != total or len(results) != total:
        raise ValueError(
            f"Chưa đủ mẫu khảo sát: cần {total}, có {len(results)}."
        )

    summary = summarize_results(results)
    if len(summary) != len(TEMPERATURES) * len(TOP_P_VALUES):
        raise ValueError(
            "Chưa đủ kết quả để tổng hợp toàn bộ cấu hình khảo sát."
        )
    if any(item["samples"] != len(prompts) * len(SEEDS) for item in summary):
        raise ValueError(
            "Mỗi cấu hình phải có cùng số prompt và seed."
        )

    save_summary(summary)
    plot_results(summary)
    print("\nSurvey completed.")
    print("Raw data:", RAW_FILE)
    print("Summary:", SUMMARY_FILE)
    print("Plot:", PLOT_FILE)


if __name__ == "__main__":
    main()
