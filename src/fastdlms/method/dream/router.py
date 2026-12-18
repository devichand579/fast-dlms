"""Opt-in shared-logit step routing over the four paper reveal policies.

This is an adaptation, not a paper-faithful fifth scheduler. Proposal policies
retain their own state; only the selected policy advances. The common model
query covers all pending positions in the first unfinished anchored phase.
Proxy and confidence limits are heuristics, not correctness certificates.
"""
import copy
from dataclasses import replace
import math
import numpy as np
from fastdlms.method.dream.schedulers import MASK, NAMES, PaperPolicy


class StepRouter:
    def __init__(self, opts, initial_policy, proxy_fn):
        self.opts = opts
        self.proxy_fn = proxy_fn
        self.calls = initial_policy.calls
        self.policies = {name: (copy.copy(initial_policy) if name == opts.strategy else
                                PaperPolicy(replace(opts, strategy=name))) for name in NAMES}
        self.proposals = []
        self.last_choice = None

    def request(self, tokens):
        if self.calls >= self.opts.steps:
            return None
        values = np.asarray(tokens)
        if len(values) != self.opts.n:
            raise ValueError('Router canvas length differs from its generation budget')
        pending = np.flatnonzero(values == MASK)
        if not len(pending):
            return None
        start = int(pending[0]) // self.opts.refresh_span * self.opts.refresh_span
        end = min(start+self.opts.refresh_span,self.opts.n)
        targets = pending[pending < end]
        self.proposals = []
        # Request on copies: rejected proposals must not silently consume BD
        # quotas, DUS dilation slots or a policy's scheduled-call budget.
        for name in NAMES:
            after = copy.copy(self.policies[name])
            request = after.request(values)
            if request is None:
                continue
            indices = np.searchsorted(targets, request['targets'])
            if np.any(indices >= len(targets)) or not np.array_equal(targets[indices], request['targets']):
                continue
            self.proposals.append((name, after, request, indices))
        self.calls += 1
        self.last_choice = None
        return dict(targets=targets, start=start, quota=len(targets),
                    resolved=end-start-len(targets), width=end-start)

    def choose(self, confidence, entropy, request, proxy_confidence=None, proxy_entropy=None):
        confidence = np.asarray(confidence)
        entropy = np.asarray(entropy)
        proxy_confidence = confidence if proxy_confidence is None else np.asarray(proxy_confidence)
        proxy_entropy = entropy if proxy_entropy is None else np.asarray(proxy_entropy)
        size = len(request['targets'])
        if any(v.shape != (size,) or not np.all(np.isfinite(v)) for v in (confidence,entropy,proxy_confidence,proxy_entropy)):
            raise ValueError('Finite statistics required for each queried router position')
        if np.any((confidence < 0)|(confidence > 1)) or np.any((proxy_confidence < 0)|(proxy_confidence > 1)) or np.any(entropy < 0) or np.any(proxy_entropy < 0):
            raise ValueError('Invalid probability or entropy')
        scored = []
        for name, after, proposal, indices in self.proposals:
            quotas = [proposal['quota']]
            if name=='topk_c' and self.opts.router_topk_max>self.opts.topk:
                limit=min(self.opts.router_topk_max,len(indices))
                quota=self.opts.topk*2
                while quota<limit:
                    quotas.append(quota);quota*=2
                if limit>self.opts.topk:quotas.append(limit)
            if name=='topk_c' and self.opts.router_confidence_quota:
                # Add the exact confident-set size, including non-power-of-two
                # counts. The existing base M/J gate still decides eligibility.
                confident=min(self.opts.router_topk_max,
                              int(np.count_nonzero(confidence[indices]>=self.opts.router_confidence_floor)))
                if confident and confident not in {min(q,len(indices)) for q in quotas}:
                    quotas.append(confident)
            for quota in quotas:
                local = after.choose(confidence[indices],entropy[indices],dict(proposal,quota=quota))
                selected = indices[local]
                retained = after.retain(confidence[selected])
                m,j = self.proxy_fn(proxy_confidence[selected],proxy_entropy[selected])
                mean_proxy = (m+j)/len(selected) if len(selected) else math.inf
                minimum = float(np.min(confidence[selected])) if len(selected) else 0.
                eligible = bool(len(selected) and np.all(retained) and
                                minimum >= self.opts.router_confidence_floor and
                                mean_proxy <= self.opts.router_proxy_cap)
                scored.append(dict(name=name, after=after, selected=selected, eligible=eligible,
                                   mean_proxy=mean_proxy, minimum_confidence=minimum,
                                   prediction_proxy=m, selection_proxy=j))
        available = [v for v in scored if v['eligible']]
        if available:
            winner = min(available,key=lambda v:(-len(v['selected']),v['mean_proxy'],NAMES.index(v['name'])))
        else:
            winner = next((v for v in scored if v['name']=='eb' and len(v['selected'])),None)
            if winner is None:
                raise RuntimeError('Router cannot make the required EB fallback progress')
            # Temperature-sharpened EB may propose many tokens while its base
            # proxy fails the cap. Fallback promises progress, not an uncapped
            # bulk reveal that bypasses the router's own quality heuristic.
            winner = dict(winner,selected=winner['selected'][:1])
        self.policies = dict(self.policies)
        self.policies[winner['name']] = winner['after']
        self.last_choice = dict(scheduler=winner['name'], fallback=not bool(available),
                                chosen_commits=len(winner['selected']),
                                proposals=[dict(scheduler=v['name'], commits=len(v['selected']),
                                                eligible=v['eligible'],mean_proxy=v['mean_proxy'],
                                                minimum_confidence=v['minimum_confidence']) for v in scored])
        return winner['selected']

    def retain(self, confidence):
        # The candidate's own retain policy was checked before eligibility;
        # EB fallback has no remasking. The caller still rejects mask tokens.
        return np.ones(len(confidence),dtype=bool)
