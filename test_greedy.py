from models.model_loader import load_model
from decoding.greedy import greedy_decode
from evaluation.repetition import repetition_rate

# Tải GPT-2
model, tokenizer = load_model()

# Prompt thử nghiệm
prompt = "Artificial intelligence is"

# Sinh văn bản bằng Greedy
result = greedy_decode(
    model,
    tokenizer,
    prompt,
    max_new_tokens=50,
    min_new_tokens=20
)

result_no_repeat = greedy_decode(
    model,
    tokenizer,
    prompt,
    max_new_tokens=50,
    min_new_tokens=20,
    no_repeat_ngram_size=3
)

print("Prompt:", prompt)
print("Generated text (before):", result)
print("Generated text (no_repeat_ngram_size=3):", result_no_repeat)
print(
    "Repetition rate before: "
    f"{repetition_rate(result, n=3):.2f}%"
)
print(
    "Repetition rate after: "
    f"{repetition_rate(result_no_repeat, n=3):.2f}%"
)
