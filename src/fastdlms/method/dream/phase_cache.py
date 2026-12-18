"""Phase-local pending-query and one-update-after-commit cache policy.

This is an explicit approximation to dense phase updates, not logit-equivalent
caching. Preserve every pending Dream prediction row, each newly revealed input
row, and the phase's final input row. The preceding prompt/phase anchor row is
never pulled into the cached span. Full refreshes remain the caller's job.
"""
import numpy as np


def pending_phase_rows(tokens, start, end, previous_commits, mask=151666):
    if not 0 <= start < end <= len(tokens):
        raise ValueError('invalid phase bounds')
    values = np.asarray(tokens)
    if values[start] == mask:
        raise ValueError('phase must have its leading token anchored before sparse updates')
    previous = np.asarray(previous_commits)
    if previous.size and (not np.issubdtype(previous.dtype, np.integer)
                          or np.any(previous < start) or np.any(previous >= end)):
        raise ValueError('previous commitments must be integer positions within this phase')
    pending = np.flatnonzero(values[start:end] == mask) + start
    if not pending.size:
        return np.empty(0, dtype=np.int32)
    queries = pending - 1
    return np.unique(np.concatenate((queries, previous.astype(np.int32), [end - 1]))).astype(np.int32)
