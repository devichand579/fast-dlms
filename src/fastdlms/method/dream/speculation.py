"""Tentative two-state bodies, reused only after exact input/geometry checks.

No draft tokens are committed. Dense active KV is overwritten at every layer;
an external-cache epoch guards the frozen-context assumption. Batched arithmetic
can still round differently, so real-model quality/parity gates remain required.
"""
from collections import Counter
import numpy as np
from fastdlms.method.dream.batching import DensePrefixRequest, PrefixBatchEvaluator


def cache_geometry(cache):
    result = []
    for pair in cache:
        if pair is None or len(pair) != 2:
            raise ValueError('Initialized KV required for dense speculation')
        k, v = pair
        if k.shape != v.shape or k.dtype != v.dtype or k.ndim != 4 or k.shape[0] != 1:
            raise ValueError('Invalid dense speculative KV geometry')
        result.append((tuple(k.shape), str(k.dtype)))
    if not result:
        raise ValueError('Empty KV cache')
    return tuple(result)


class DenseStepSpeculator:
    def __init__(self, evaluator=None):
        # The ordinary head evaluation drains the shared two-state graph and
        # current cache. Avoid an extra body/head synchronization per attempt.
        self.evaluator = evaluator if evaluator is not None else PrefixBatchEvaluator(2, defer_eval=True)
        self.pending = None
        self.attempts = 0
        self.hits = 0
        self.discard_reasons = Counter()

    def take(self, tokens, queries, phase, offset, width, context_end, cache_epoch, cache, allowed):
        pending, self.pending = self.pending, None
        if pending is None:
            return None
        reason = None
        if not allowed:
            reason = 'not_dense_greedy_continuation'
        elif not np.array_equal(tokens, pending['tokens']):
            reason = 'canvas_mismatch'
        elif tuple(queries) != pending['queries']:
            reason = 'query_mismatch'
        elif (phase, offset, width, context_end, cache_epoch) != pending['state']:
            reason = 'phase_or_context_epoch_mismatch'
        elif cache_geometry(cache) != pending['cache_geometry']:
            reason = 'cache_geometry_mismatch'
        if reason is not None:
            self.discard_reasons[reason] += 1
            return None
        self.hits += 1
        return pending['features'], pending['cache']

    def evaluate(self, model, ids, rows, cache, offset, prompt_length,
                 phase, context_end, cache_epoch, plan):
        if self.pending is not None or not plan['eligible']:
            raise ValueError('A new speculative batch needs an eligible plan and no pending body')
        start = offset-prompt_length
        future_tokens = np.asarray(plan['predicted_tokens'], dtype=np.int32)
        future_ids = future_tokens[start:start+len(ids)].tolist()
        future_queries = (np.asarray(plan['next_targets'])+prompt_length-1).tolist()
        future_rows = [q-offset for q in future_queries]
        if (start < 0 or len(future_ids) != len(ids) or not future_rows or
                min(future_rows) < 0 or max(future_rows) >= len(ids)):
            raise ValueError('Tentative next state must remain within the same dense phase')
        geometry = cache_geometry(cache)
        future_cache = list(cache)
        requests = [DensePrefixRequest(model, list(ids), list(rows), cache, offset),
                    DensePrefixRequest(model, future_ids, future_rows, future_cache, offset)]
        values = self.evaluator(requests)
        if len(values) != 2:
            raise RuntimeError('Two-state evaluation requires two independent feature results')
        self.attempts += 1
        self.pending = dict(tokens=future_tokens.copy(), queries=tuple(future_queries),
                            state=(phase, offset, len(ids), context_end, cache_epoch),
                            cache_geometry=geometry, features=values[1], cache=future_cache)
        return values[0]

    def report(self):
        reasons = dict(self.discard_reasons)
        if self.pending is not None:
            reasons['not_reused_before_termination'] = reasons.get('not_reused_before_termination',0)+1
        discarded = self.attempts-self.hits
        if sum(reasons.values()) != discarded:
            raise RuntimeError('Every unused tentative body must be accounted for')
        return dict(attempts=self.attempts, reused_bodies=self.hits,
                    discarded_tentative_bodies=discarded, discard_reasons=reasons,
                    qualification='No draft committed. Every two-state body and discard is inside elapsed generation time. Reuse requires exact canvas, queries, phase, context, external-cache epoch and KV geometry.')
