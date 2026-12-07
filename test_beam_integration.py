from models.model_loader import load_model
from decoding.beam_search import beam_search_decode
from evaluation.repetition import repetition_rate


def test_beam_with_gpt2():

    # Tải GPT-2 Small
    model, tokenizer = load_model()

    prompt = "Artificial intelligence is"

    result_before = beam_search_decode(
        model,
        tokenizer,
        prompt,
        max_new_tokens=30,
        beam_width=5,
        length_penalty=0.6,
        min_new_tokens=20
    )

    result = beam_search_decode(
        model,
        tokenizer,
        prompt,
        max_new_tokens=30,
        beam_width=5,
        length_penalty=0.6,
        min_new_tokens=20,
        no_repeat_ngram_size=3
    )

    print("\nPrompt:", prompt)
    print("Generated text (before):", result_before)
    print("Generated text (no_repeat_ngram_size=3):", result)
    print(
        "Repetition rate before: "
        f"{repetition_rate(result_before, n=3):.2f}%"
    )
    print(
        "Repetition rate after: "
        f"{repetition_rate(result, n=3):.2f}%"
    )

    assert isinstance(result_before, str)
    assert len(result_before.strip()) > 0
    assert isinstance(result, str)
    assert len(result.strip()) > 0