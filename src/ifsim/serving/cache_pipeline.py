"""Cache read, prefetch and recompute choice."""


def choose(
    hit_tokens, prompt_tokens, read_ms, prefetch_ms, recompute_ms, budget_ms=None
):
    if hit_tokens < 0 or prompt_tokens < 1:
        raise ValueError("invalid cache input")
    reuse = min(hit_tokens, prompt_tokens) / prompt_tokens
    options = {"read": read_ms + prefetch_ms, "recompute": recompute_ms}
    choice = min(options, key=options.get)
    if budget_ms is not None and options[choice] > budget_ms:
        choice = "over_budget"
    return dict(
        hit_rate=reuse,
        options=options,
        choice=choice,
        ttft_delta_ms=options.get(choice, 0),
        source="theoretical_cache_pipeline",
    )
