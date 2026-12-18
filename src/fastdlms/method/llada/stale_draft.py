"""Observe whether the preceding step's logits predict the next reveal exactly.

No draft is committed and no model work is skipped. A deep-copied router sees
only previous-step statistics. The observation is completed after the canonical
step, so its match label cannot leak into drafting. This diagnoses whether
batching two consecutive cached denoising states could be worthwhile.
"""
import copy
from collections import Counter
import numpy as np
from fastdlms.method.llada.schedulers import MASK

EOS = (126081, 126348)


class StaleDraftObserver:
    def __init__(self):
        self.previous = None
        self.entries = []

    def remember(self, phase, targets, token, confidence, entropy, proxy_confidence, proxy_entropy):
        self.previous = dict(phase=phase, targets=np.array(targets, copy=True),
                             values=[np.array(v, copy=True) for v in
                                     (token, confidence, entropy, proxy_confidence, proxy_entropy)])

    def prepare(self, policy, request, tokens, phase, phase_width, dense_available):
        no = lambda reason: dict(eligible=False, reason=reason)
        if not dense_available:
            return no('not_greedy_dense_router')
        if self.previous is None or self.previous['phase'] != phase:
            return no('no_previous_same_phase_statistics')
        targets = np.asarray(request['targets'])
        prior_targets = self.previous['targets']
        indices = np.searchsorted(prior_targets, targets)
        if np.any(indices >= len(prior_targets)) or not np.array_equal(prior_targets[indices], targets):
            return no('previous_statistics_do_not_cover_targets')
        token, confidence, entropy, pc, pe = [v[indices] for v in self.previous['values']]
        draft_policy = copy.deepcopy(policy)
        chosen = draft_policy.choose(confidence, entropy, request, proxy_confidence=pc, proxy_entropy=pe)
        retained = draft_policy.retain(confidence[chosen]) & (token[chosen] != MASK)
        chosen = chosen[retained]
        if not len(chosen) or np.any(np.isin(token[chosen], EOS)):
            return no('draft_has_no_progress_or_new_eos')
        values = np.array(tokens, copy=True)
        values[targets[chosen]] = token[chosen]
        for value in values:
            if value == MASK:
                break
            if value in EOS:
                return no('draft_completes_visible_answer')
        next_request = draft_policy.request(values)
        if next_request is None or next_request['start']//phase_width != phase:
            return no('draft_leaves_dense_phase')
        return dict(eligible=True, reason='covered_dense_phase', predicted_tokens=values,
                    predicted_new_tokens=len(chosen), next_targets=np.array(next_request['targets'], copy=True))

    def complete(self, plan, actual_tokens, phase, step, dense_available):
        entry = dict(step=step, phase=phase, dense_available=dense_available,
                     eligible=plan['eligible'], reason=plan['reason'], matched=False)
        if plan['eligible']:
            entry.update(matched=bool(np.array_equal(plan['predicted_tokens'], actual_tokens)),
                         predicted_new_tokens=plan['predicted_new_tokens'])
        self.entries.append(entry)
        return entry

    def report(self):
        attempts = hits = 0
        skip = False
        for index, entry in enumerate(self.entries):
            if skip:
                skip = False
                continue
            if not entry['eligible']:
                continue
            attempts += 1
            if (entry['matched'] and index+1 < len(self.entries) and
                    self.entries[index+1]['dense_available'] and
                    self.entries[index+1]['phase'] == entry['phase']):
                hits += 1
                skip = True
        eligible = [e for e in self.entries if e['eligible']]
        return dict(eligible_steps=len(eligible), exact_matches=sum(e['matched'] for e in eligible),
                    dense_steps=sum(e['dense_available'] for e in self.entries),
                    simulated_attempts=attempts, simulated_hits=hits,
                    simulated_hit_fraction=hits/attempts if attempts else 0.,
                    reasons=dict(Counter(e['reason'] for e in self.entries)), entries=list(self.entries),
                    qualification='Observational only. Previous logits and copied router; no skipped calls, token changes or speedup. Simulation omits a new attempt on a hypothetically reused step.')
