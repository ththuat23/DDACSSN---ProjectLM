def validate_no_repeat_ngram_size(no_repeat_ngram_size):
    if (
        not isinstance(no_repeat_ngram_size, int)
        or isinstance(no_repeat_ngram_size, bool)
        or no_repeat_ngram_size < 0
    ):
        raise ValueError("no_repeat_ngram_size phải là số nguyên không âm")


def suppress_repeated_ngrams(input_ids, logits, no_repeat_ngram_size):
    validate_no_repeat_ngram_size(no_repeat_ngram_size)

    if no_repeat_ngram_size == 0:
        return logits

    tokens = input_ids[0].tolist()
    if len(tokens) < no_repeat_ngram_size:
        return logits

    prefix = tuple(tokens[-(no_repeat_ngram_size - 1):]) if no_repeat_ngram_size > 1 else ()
    banned_tokens = {
        tokens[index + no_repeat_ngram_size - 1]
        for index in range(len(tokens) - no_repeat_ngram_size + 1)
        if tuple(tokens[index:index + no_repeat_ngram_size - 1]) == prefix
    }

    if not banned_tokens:
        return logits

    logits = logits.clone()
    logits[:, list(banned_tokens)] = float("-inf")
    return logits
