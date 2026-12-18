"""Deterministic low-yield cache refresh controller, independent of MLX.

Developed from development-only denoising traces. This requests a full-context
pass after sustained low-yield cached updates; it does not verify correctness or
prove a speedup. The required forward pass and commits must be paid normally.
"""
from collections import deque
from dataclasses import dataclass, field
import math


@dataclass
class StagnationRefresh:
    window: int = 16
    max_mean_commits: float = 1.25
    phase: int | None = None
    recent: deque = field(default_factory=deque)
    cached_since_refresh: int = 0
    refresh_requests: int = 0

    def __post_init__(self):
        if not isinstance(self.window, int) or self.window < 1 or not math.isfinite(self.max_mean_commits) or self.max_mean_commits < 0:
            raise ValueError('positive window and finite nonnegative commit threshold required')

    def should_refresh(self, phase):
        # A new phase already requires its own normal full-context pass. Do not
        # count it as an extra request or reuse progress from the previous phase.
        if phase != self.phase or len(self.recent) < self.window:
            return False
        return sum(self.recent) <= self.window * self.max_mean_commits

    def observe(self, phase, full, new_commits, requested=False):
        if new_commits < 0 or int(new_commits) != new_commits:
            raise ValueError('new commitments must be a nonnegative integer')
        if requested and not full:
            raise ValueError('a requested refresh must evaluate the full context')
        if phase != self.phase and not full:
            raise ValueError('a new phase must start with a full-context evaluation')
        if requested and not self.should_refresh(phase):
            raise ValueError('refresh recorded without a preceding low-yield trigger')
        if full:
            self.phase = phase
            self.recent.clear()
            self.cached_since_refresh = 0
            self.refresh_requests += int(requested)
        else:
            self.recent.append(int(new_commits))
            if len(self.recent) > self.window:
                self.recent.popleft()
            self.cached_since_refresh += 1

    def report(self):
        return dict(window=self.window, max_mean_commits=self.max_mean_commits,
                    phase=self.phase, cached_since_refresh=self.cached_since_refresh,
                    recent_commits=list(self.recent), refresh_requests=self.refresh_requests)
