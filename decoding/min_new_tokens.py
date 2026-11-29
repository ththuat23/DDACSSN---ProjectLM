def validate_min_new_tokens(min_new_tokens, max_new_tokens):
    if (
        not isinstance(min_new_tokens, int)
        or isinstance(min_new_tokens, bool)
        or min_new_tokens < 0
        or min_new_tokens > max_new_tokens
    ):
        raise ValueError(
            "min_new_tokens phải là số nguyên trong khoảng "
            "0 đến max_new_tokens"
        )


def suppress_early_eos(
    logits,
    eos_token_id,
    generated_length,
    min_new_tokens
):
    if (
        eos_token_id is None
        or generated_length >= min_new_tokens
    ):
        return logits

    logits = logits.clone()
    logits[:, eos_token_id] = float("-inf")
    return logits
