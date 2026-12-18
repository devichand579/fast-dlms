#!/usr/bin/env python3
"""Live candidate pruning, normalized proxy scores and complete work accounting."""
from dataclasses import asdict, dataclass, field, replace
import time

import mlx.core as mx
import numpy as np


@mx.compile
def sampled_statistics(logits, temperature, key):
    logits = logits.astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    token = mx.random.categorical(logits / temperature, axis=-1, key=key)
    probability = mx.exp(logp)
    selected = mx.take_along_axis(probability, token[:, None], axis=-1)[:, 0]
    return token, selected, -mx.sum(probability * logp, axis=-1), mx.max(probability, axis=-1)


@dataclass
class Progress:
    seed: int
    steps: int = 0
    committed: int = 0
    resolved_prefix: int = 0
    selected_for_completion: bool = False
    full_passes: int = 0
    cached_passes: int = 0
    prefix_passes: int = 0
    stagnation_refreshes: int = 0
    body_seconds: float = 0.
    head_seconds: float = 0.
    prediction_proxy: float = 0.
    selection_proxy: float = 0.
    active_seconds: float = 0.
    trace: list = field(default_factory=list)
    result: object = None

    def prefix_report(self, n):
        fraction = self.committed / n
        invalid = self.result is not None and not self.result.get('generation_valid', True)
        return {'seed': self.seed, 'prefix_steps': self.steps,
                'prefix_committed': self.committed, 'commit_fraction': fraction,
                'prefix_resolved_tokens': self.resolved_prefix,
                'prediction_proxy': self.prediction_proxy, 'selection_proxy': self.selection_proxy,
                'score': ((self.prediction_proxy + self.selection_proxy) / fraction
                          if fraction and not invalid else float('inf')),
                'generation_valid': None if self.result is None else not invalid,
                'prefix_active_seconds': self.active_seconds,
                'prefix_stagnation_refreshes': self.stagnation_refreshes}


def joint_candidate_pool(opts, strategies, samples_per_scheduler, seed):
    """Cartesian product of schedulers and seeds, paired across schedulers."""
    if not strategies or len(set(strategies)) != len(strategies) or samples_per_scheduler < 1:
        raise ValueError('distinct schedulers and positive samples-per-scheduler required')
    if samples_per_scheduler > 1 and opts.temperature == 0:
        raise ValueError('multiple samples per scheduler require stochastic generation')
    options, seeds = [], []
    for strategy in strategies:
        option = replace(opts, strategy=strategy)
        option.validate()
        for j in range(samples_per_scheduler):
            options.append(option)
            seeds.append(seed + j)
    return options, seeds


def generate_selected(model, prompt, opts, candidates=2, prefix_steps=32, seed=42,
                      trajectory_fn=None, selection_rule='proxy', candidate_options=None,
                      candidate_seeds=None, selection_stages=None, selection_budget_unit='steps',
                      prefix_batch_evaluator=None):
    """Resume and prune live trajectories, charging every candidate's work.

    The optional resolved_prefix unit requires a monotone trajectory that
    maintains Progress.resolved_prefix as visible tokens before its first mask
    or EOS. Budgets are minimums; parallel reveals can overshoot. The default
    steps unit retains the paper's equal-forward-pass control.
    """
    opts.validate()
    if candidates < 1 or prefix_steps < 1:
        raise ValueError('positive candidate count and prefix step count required')
    options = list(candidate_options) if candidate_options is not None else [opts] * candidates
    if len(options) != candidates:
        raise ValueError('one configuration per candidate is required')
    seeds = list(candidate_seeds) if candidate_seeds is not None else [seed + i for i in range(candidates)]
    if len(seeds) != candidates:
        raise ValueError('one seed per candidate is required')
    for option in options:
        option.validate()
        if option.n != opts.n:
            raise ValueError('candidate generation budgets must match')
    for i, option in enumerate(options):
        if option.temperature == 0 and any(other == option for other in options[:i]):
            raise ValueError('deterministic candidates must use distinct generation policies')
        if any(other == option and seeds[j] == seeds[i] for j, other in enumerate(options[:i])):
            raise ValueError('identical scheduler/seed pairs would duplicate a trajectory')
    if selection_rule not in ('proxy', 'random', 'first'):
        raise ValueError('unknown trajectory selection rule')
    if selection_budget_unit not in ('steps','resolved_prefix'):
        raise ValueError('Selection budget unit must be steps or resolved_prefix')
    stages = list(selection_stages) if selection_stages is not None else [(prefix_steps, 1)]
    previous_step, previous_keep = 0, candidates
    for step_budget, keep in stages:
        if not isinstance(step_budget,int) or not isinstance(keep,int):
            raise ValueError('Selection budgets and survivor counts must be integers')
        if step_budget <= previous_step or not 1 <= keep <= previous_keep:
            raise ValueError('selection stages need increasing step budgets and nonincreasing positive survivors')
        if selection_budget_unit=='resolved_prefix' and step_budget>opts.n:
            raise ValueError('Resolved-prefix budget exceeds generation canvas')
        previous_step, previous_keep = step_budget, keep
    if not stages or stages[-1][1] != 1:
        raise ValueError('the final selection stage must keep exactly one candidate')
    started = time.perf_counter()
    states = [Progress(s) for s in seeds]
    iterators = [trajectory_fn(model, prompt, option, state) for option, state in zip(options, states)]
    done = [False] * candidates
    active = list(range(candidates))
    reports = [None] * candidates
    stage_reports = []
    routing_rng = np.random.default_rng(seed)

    def advance(i):
        t0 = time.perf_counter()
        try:
            next(iterators[i])
        except StopIteration:
            done[i] = True
            if states[i].result is None:
                raise RuntimeError('candidate stopped without a result')
        finally:
            states[i].active_seconds += time.perf_counter() - t0

    def advance_together(indices):
        requests = []
        waiting = []
        def pull(i, value=None, sending=False):
            t0 = time.perf_counter()
            try:
                yielded = iterators[i].send(value) if sending else next(iterators[i])
                return yielded
            except StopIteration:
                done[i] = True
                if states[i].result is None:
                    raise RuntimeError('candidate stopped without a result')
                return None
            finally:
                states[i].active_seconds += time.perf_counter()-t0
        for i in indices:
            yielded = pull(i)
            if yielded is not None and yielded is not states[i]:
                requests.append(yielded); waiting.append(i)
        if requests:
            started_batch = time.perf_counter()
            values = prefix_batch_evaluator(requests)
            elapsed_batch = time.perf_counter()-started_batch
            if len(values) != len(requests):
                raise RuntimeError('Batch evaluator must return one feature result per request')
            for i, value in zip(waiting, values):
                # Attribution only. Overall elapsed time includes every query,
                # concatenation, scatter, head and discarded trajectory.
                states[i].active_seconds += elapsed_batch/len(waiting)
                yielded = pull(i, value, sending=True)
                if yielded is not None and yielded is not states[i]:
                    raise RuntimeError('A trajectory may request only one dense body per step')

    try:
        for step_budget, keep in stages:
            if prefix_batch_evaluator is not None:
                while True:
                    pending = [i for i in active if not done[i] and
                               (states[i].steps if selection_budget_unit=='steps' else
                                states[i].resolved_prefix) < step_budget]
                    if not pending:
                        break
                    advance_together(pending)
            for i in active:
                while prefix_batch_evaluator is None and not done[i] and (states[i].steps if selection_budget_unit=='steps' else states[i].resolved_prefix) < step_budget:
                    advance(i)
                reports[i] = dict(states[i].prefix_report(opts.n), options=asdict(options[i]))
            if selection_rule == 'proxy':
                survivors = sorted(active, key=lambda i: (reports[i]['score'], i))[:keep]
            elif selection_rule == 'random' and keep < len(active):
                if keep == 1:
                    survivors = [active[int(routing_rng.integers(len(active)))]]
                else:
                    survivors = list(map(int, routing_rng.choice(active, keep, replace=False)))
            else:
                survivors = active[:keep]
            eliminated = [i for i in active if i not in survivors]
            stage_reports.append(dict(**({'step_budget':step_budget} if selection_budget_unit=='steps' else
                                         {'resolved_prefix_budget':step_budget}),
                                      budget_unit=selection_budget_unit, budget=step_budget,active=list(active),
                                      survivors=list(survivors), eliminated=eliminated,
                                      candidates=[dict(index=i, **reports[i]) for i in active]))
            for i in eliminated:
                t0 = time.perf_counter()
                iterators[i].close()
                states[i].active_seconds += time.perf_counter() - t0
            active = survivors
        winner = active[0]
        states[winner].selected_for_completion = True
        selection_seconds = time.perf_counter() - started
        while not done[winner]:
            advance(winner)
        result = states[winner].result
    finally:
        for iterator in iterators:
            iterator.close()
    mx.synchronize()
    elapsed = time.perf_counter() - started
    for i, state in enumerate(states):
        reports[i].update(selected=i == winner, total_steps=state.steps,
                          full_passes=state.full_passes, cached_passes=state.cached_passes,
                          prefix_passes=state.prefix_passes, active_seconds=state.active_seconds,
                          stagnation_refreshes=state.stagnation_refreshes,
                          body_seconds=state.body_seconds, head_seconds=state.head_seconds)
    result.update(seconds=elapsed, tok_per_sec=result['output_tokens'] / elapsed,
                  winner_steps=states[winner].steps,
                  steps_taken=sum(s.steps for s in states),
                  full_passes=sum(s.full_passes for s in states),
                  cached_passes=sum(s.cached_passes for s in states),
                  prefix_passes=sum(s.prefix_passes for s in states),
                  winner_stagnation_refreshes=states[winner].stagnation_refreshes,
                  stagnation_refreshes_all_candidates=sum(s.stagnation_refreshes for s in states),
                  body_seconds_all_candidates=sum(s.body_seconds for s in states),
                  head_seconds_all_candidates=sum(s.head_seconds for s in states),
                  selection={'winner': winner, 'rule': selection_rule,
                             'budget_unit':selection_budget_unit,
                             'prefix_steps': stages[-1][0] if selection_budget_unit=='steps' else None,
                             'prefix_resolved_tokens':stages[-1][0] if selection_budget_unit=='resolved_prefix' else None,
                             'seconds': selection_seconds, 'candidates': reports, 'stages': stage_reports},
                  selected_options=asdict(options[winner]), selected_seed=seeds[winner],
                  prediction_proxy=states[winner].prediction_proxy,
                  selection_proxy=states[winner].selection_proxy)
    return result
