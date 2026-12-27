"""Synchronous, equal-length prompt streams and a cohort of ongoing decoders."""
from dataclasses import dataclass

from ifsim.hardware.core import dimensions

DEFAULT_MAX_NUM_BATCHED_TOKENS = 16384


class Incompatible(ValueError):
    """A valid topology or token budget that cannot serve this batch."""


@dataclass(frozen=True)
class Round:
    history: int
    query: int
    decode_batch: int
    decode_history: int
    logits_rows: int


def schedule(batch, prompt, logits, context, *, prefill_chunk_size=None, cached_tokens=0,
             decode_batch=0, decode_history=0, max_num_batched_tokens=DEFAULT_MAX_NUM_BATCHED_TOKENS,
             decode_steps=None):
    for name, value in (("cached_tokens", cached_tokens), ("decode_batch", decode_batch),
                        ("decode_history", decode_history)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if cached_tokens >= prompt or cached_tokens+logits > prompt:
        raise ValueError("cached_tokens must leave all requested logits positions uncached")
    if not decode_batch and decode_history:
        raise ValueError("decode_history requires decode_batch")
    size = prompt
    if prefill_chunk_size is not None:
        dimensions(prefill_chunk_size=prefill_chunk_size)
        size = min(size, prefill_chunk_size)
    if decode_steps is not None:
        dimensions(decode_steps=decode_steps)
        if not decode_batch:
            raise ValueError("decode_steps requires decode_batch")
    if max_num_batched_tokens is not None:
        dimensions(max_num_batched_tokens=max_num_batched_tokens)
        if max_num_batched_tokens < decode_batch+batch:
            raise Incompatible("budget must allow one token for each foreground and decode request")
    history = cached_tokens
    i = 0
    while history < prompt:
        active = decode_batch if decode_steps is None or i < decode_steps else 0
        if active and decode_history+i+1 > context:
            raise Incompatible("background decode exceeds context during prefill")
        q = min(size, prompt-history)
        if max_num_batched_tokens is not None:
            q = min(q, (max_num_batched_tokens-active)//batch)
        keep = max(0, history+q-max(history, prompt-logits))
        yield Round(history, q, active, decode_history+i if active else 0, batch*keep+active)
        history += q
        i += 1
