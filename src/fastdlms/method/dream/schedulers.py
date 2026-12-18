"""Reveal policies from proxy_dlms_acl.pdf appendix D.1, independent of MLX.

An optional local window for EB/Top-k-C is explicitly an adaptation. Defaults
use their paper-global window. DUS may end with masks after its final remasking;
the caller must mark that output incomplete rather than silently deleting them.
"""
from dataclasses import dataclass
import math
import numpy as np

MASK = 151666
NAMES = ('eb', 'topk_c', 'bd', 'dus')


def phase_entropy_budget(start, end, resolved, width):
    """Optional EB adaptation: conservative warmup, then cosine relaxation.

    Use actual resolved fraction, not an assumed number of denoising passes.
    A new local window starts over, and a short final window uses its real size.
    The 15% warmup and cosine shape are inspired by CAI-dLLM's confidence
    threshold schedule; changing an entropy budget is a distinct experiment.
    """
    if end is None:
        return start
    fraction = min(1., max(0., resolved / width))
    u = max(0., (fraction - .15) / .85)
    return start + (end - start) * .5 * (1. - math.cos(math.pi * u))


@dataclass
class PaperOptions:
    n: int = 1024
    steps: int = 512
    temperature: float = .7
    strategy: str = 'eb'
    gamma: float = .1
    topk: int = 2
    bd_block: int = 32
    dus_block: int = 16
    dus_remask: float = .1
    local_window: int = 0
    cache_mode: str = 'full'
    refresh_span: int = 64
    recent: int = 64
    lookahead: int = 0
    dus_repair: bool = False
    greedy_after_steps: int = 0
    gamma_end: float | None = None
    prediction_confidence: str = 'argmax'
    phase_rows: str = 'dense'
    refresh_window: int = 0
    refresh_max_mean_commits: float = 1.25
    router_after_steps: int = 0
    router_proxy_cap: float = .25
    router_confidence_floor: float = .85
    router_topk_max: int = 2
    router_confidence_quota: bool = False
    tempered_reveals: bool = False
    greedy_after_selection: bool = False
    structural_guard: str = 'off'
    top_p: float = 1.
    prefix_cache_phases: int = 1
    record_commit_confidence: bool = False
    observe_stale_draft: bool = False
    speculative_dense_steps: int = 1

    def validate(self):
        if self.speculative_dense_steps not in (1,2):
            raise ValueError('Dense speculative step count must be1 or2')
        if self.speculative_dense_steps == 2 and (not self.router_after_steps or not self.greedy_after_selection or
                self.cache_mode != 'anchored' or self.phase_rows != 'dense' or self.refresh_window or self.top_p != 1.):
            raise ValueError('Two-state speculation requires a dense anchored greedy router with no low-yield refresh or nucleus adaptation')
        if self.observe_stale_draft and (not self.router_after_steps or not self.greedy_after_selection or
                                         self.cache_mode != 'anchored' or self.phase_rows != 'dense'):
            raise ValueError('Stale-draft observation requires a dense anchored greedy router after selection')
        if not isinstance(self.prefix_cache_phases, int) or self.prefix_cache_phases < 1:
            raise ValueError('prefix-cache full-refresh interval must be a positive phase count')
        if self.prefix_cache_phases > 1 and (self.cache_mode != 'anchored' or self.phase_rows != 'dense'
                                            or not self.lookahead or not isinstance(self.recent, int)
                                            or self.recent < self.refresh_span):
            raise ValueError('prefix reuse requires dense anchored phases, a rolling horizon and at least one full phase of recent prefix rows')
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError('top-p must be finite and in (0, 1]')
        if self.top_p < 1 and not self.tempered_reveals:
            raise ValueError('nucleus sampling requires separate tempered reveal statistics')
        if self.strategy not in NAMES:
            raise ValueError('expected EB, Top-k-C, BD or DUS')
        if min(self.n, self.steps, self.topk, self.refresh_span) < 1:
            raise ValueError('positive generation, step, top-k and refresh budgets required')
        if self.bd_block != 32 or self.dus_block != 16:
            raise ValueError('paper definitions use BD blocks32 and DUS blocks16')
        if self.temperature < 0 or self.gamma < 0 or self.recent < 0 or self.local_window < 0:
            raise ValueError('negative policy parameter')
        if self.greedy_after_steps < 0:
            raise ValueError('greedy continuation boundary must be nonnegative')
        if self.greedy_after_steps and self.greedy_after_selection:
            raise ValueError('Choose a step boundary or the actual selection boundary for greedy continuation')
        if self.structural_guard not in ('off','quotes','closers'):
            raise ValueError('Unknown structural-token guard')
        if self.structural_guard!='off' and not self.dus_repair:
            raise ValueError('Structural DUS deferral requires paid hole repair')
        if self.gamma_end is not None and (not math.isfinite(self.gamma_end) or self.gamma_end < self.gamma):
            raise ValueError('adaptive entropy end budget must be finite and at least gamma')
        if self.prediction_confidence not in ('argmax', 'proposed'):
            raise ValueError('prediction confidence must be argmax or proposed')
        if self.phase_rows not in ('dense', 'pending'):
            raise ValueError('phase rows must be dense or pending')
        if self.phase_rows == 'pending' and self.cache_mode != 'anchored':
            raise ValueError('pending phase rows require anchored caching')
        if not isinstance(self.refresh_window, int) or self.refresh_window < 0 or not math.isfinite(self.refresh_max_mean_commits) or self.refresh_max_mean_commits < 0:
            raise ValueError('invalid low-yield refresh budget')
        if self.refresh_window and self.cache_mode != 'anchored':
            raise ValueError('low-yield refresh requires anchored caching')
        if not isinstance(self.router_after_steps,int) or self.router_after_steps < 0:
            raise ValueError('Router boundary must be a nonnegative integer')
        if self.router_confidence_quota and not self.router_after_steps:
            raise ValueError('confidence-count quota requires enabled step routing')
        if not math.isfinite(self.router_proxy_cap) or self.router_proxy_cap < 0 or not 0 <= self.router_confidence_floor <= 1:
            raise ValueError('Invalid step-router score/confidence limits')
        if not isinstance(self.router_topk_max,int) or self.router_topk_max < 1 or (self.router_after_steps and self.router_topk_max < self.topk):
            raise ValueError('Router top-k maximum must be a positive integer at least its base quota')
        if self.router_after_steps and (self.cache_mode!='anchored' or self.local_window!=self.refresh_span):
            raise ValueError('Step routing requires anchored caching and a matching local window')
        if self.router_after_steps and self.dus_repair:
            raise ValueError('Step router handles holes through EB fallback; separate greedy DUS repair cannot be combined with it')
        if self.tempered_reveals and (not math.isfinite(self.temperature) or self.temperature<=0):
            raise ValueError('Tempered reveal statistics require positive finite sampling temperature')
        if not 0 <= self.dus_remask <= 1 or self.cache_mode not in ('full', 'recent', 'anchored'):
            raise ValueError('invalid remasking threshold or cache policy')
        if self.cache_mode == 'anchored':
            if self.refresh_span % 32:
                raise ValueError('anchored phases must align with BD32 and DUS16 blocks')
            if self.strategy in ('eb', 'topk_c') and self.local_window != self.refresh_span:
                raise ValueError('anchored EB/Top-k-C require a local window equal to the refresh span')
        if self.lookahead:
            if self.cache_mode != 'anchored' or self.lookahead < self.refresh_span:
                raise ValueError('rolling context requires anchored caching and at least one phase of lookahead')
        if self.strategy == 'bd' and self.steps < (self.n + 31) // 32:
            raise ValueError('BD needs at least one scheduled step per block')


class PaperPolicy:
    def __init__(self, opts):
        opts.validate()
        self.opts = opts
        self.calls = 0
        self.block = 0
        self.slot = 0
        self.window_start = 0

    def request(self, tokens):
        """Return target indices and reveal quota; skip scheduled empty slots."""
        o = self.opts
        tokens = np.asarray(tokens)
        if len(tokens) != o.n:
            raise ValueError('canvas length differs from policy budget')
        if o.strategy in ('eb', 'topk_c'):
            if self.calls >= o.steps:
                return None
            width = o.local_window or o.n
            while self.window_start < o.n:
                end = min(self.window_start + width, o.n)
                pending = np.flatnonzero(tokens[self.window_start:end] == MASK) + self.window_start
                if pending.size:
                    self.calls += 1
                    return dict(targets=pending, quota=o.topk, start=self.window_start,
                                resolved=end - self.window_start - len(pending),
                                width=end - self.window_start)
                self.window_start = end
            return None
        width = o.bd_block if o.strategy == 'bd' else o.dus_block
        blocks = (o.n + width - 1) // width
        while self.block < blocks:
            start, end = self.block * width, min((self.block + 1) * width, o.n)
            if o.strategy == 'bd':
                slots = o.steps // blocks + int(self.block < o.steps % blocks)
                if self.slot >= slots:
                    self.block, self.slot = self.block + 1, 0
                    continue
                quota = (end - start) // slots + int(self.slot < (end - start) % slots)
                positions = np.arange(start, end)
            else:
                if self.slot == 4:
                    pending = np.flatnonzero(tokens[start:end] == MASK) + start
                    if o.dus_repair and pending.size:
                        self.calls += 1
                        return dict(targets=pending, quota=len(pending), start=start, repair=True)
                    self.block, self.slot = self.block + 1, 0
                    continue
                stride = (8, 4, 2, 1)[self.slot]
                positions = np.arange(start, end, stride)
                quota = len(positions)
            self.slot += 1
            positions = positions[tokens[positions] == MASK]
            if not quota or not len(positions):
                continue
            self.calls += 1
            return dict(targets=positions, quota=quota, start=start)
        return None

    def choose(self, confidence, entropy, request):
        o = self.opts
        if o.strategy == 'dus' and not request.get('repair'):
            return np.arange(len(confidence))
        order = np.argsort(-np.asarray(confidence), kind='stable')
        if o.strategy in ('topk_c', 'bd'):
            return order[:request['quota']]
        budget = phase_entropy_budget(o.gamma, o.gamma_end if o.strategy == 'eb' else None,
                                      request.get('resolved', 0), request.get('width', o.n))
        selected = []
        total = maximum = 0.
        for idx in order:
            total += float(entropy[idx])
            maximum = max(maximum, float(entropy[idx]))
            if selected and total - maximum > budget:
                break
            selected.append(idx)
        return np.asarray(selected, dtype=np.int32)

    def retain(self, confidence):
        if self.opts.strategy == 'dus':
            return np.asarray(confidence) >= self.opts.dus_remask
        return np.ones(len(confidence), dtype=bool)
