"""Opt-in approximate prefix reuse between periodic full Dream refreshes.

Every newly appended mask row must be recomputed at every layer before attention
uses its KV. Recent known-prefix rows and the new generation phase are refreshed
together; older rows retain their prior bidirectional representations. This is
not exact full-context inference.
"""
import mlx.core as mx
import numpy as np


def grow_cache(cache, length):
    if not cache or any(value is None for value in cache):
        raise ValueError('prefix reuse requires a materialized cache')
    old_length = cache[0][0].shape[2]
    if length < old_length:
        raise ValueError('shrinking context requires a full refresh')
    result = []
    for key, value in cache:
        if key.shape != value.shape or key.ndim != 4 or key.shape[2] != old_length:
            raise ValueError('inconsistent layer KV geometry')
        if length == old_length:
            result.append((key, value))
        else:
            shape = (*key.shape[:2], length-old_length, key.shape[3])
            result.append((mx.concatenate([key, mx.zeros(shape, dtype=key.dtype)], axis=2),
                           mx.concatenate([value, mx.zeros(shape, dtype=value.dtype)], axis=2)))
    return result, old_length


def anchor_rows(prompt_length, phase_start, phase_width, recent, context_end, old_length, queries):
    """Sorted sparse rows covering recent prefix, current phase and ALL new KV."""
    queries = np.asarray(queries, dtype=np.int32)
    if (min(prompt_length, phase_width, recent, old_length) < 1 or phase_start < 0
            or context_end < old_length or queries.size == 0
            or np.any(queries < 0) or np.any(queries >= context_end)):
        raise ValueError('invalid sparse prefix-anchor geometry')
    start = max(0, prompt_length+phase_start-recent)
    end = min(context_end, prompt_length+phase_start+phase_width)
    if start >= end:
        raise ValueError('current phase must intersect retained context')
    return np.unique(np.concatenate([np.arange(start, end, dtype=np.int32), queries,
                                     np.arange(old_length, context_end, dtype=np.int32)]))
