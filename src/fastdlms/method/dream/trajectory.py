#!/usr/bin/env python3
"""Four-scheduler trajectories, anchored KV and verified body reuse."""
import copy
import time

import mlx.core as mx
import numpy as np
import fastdlms.method.prefix_cache as prefix_cache
from fastdlms.models.dream.base import commitment_proxies, compiled_statistics, finish
from fastdlms.method.dream.selection import sampled_statistics
from fastdlms.models.dream.window import recent_positions
from fastdlms.method.dream.schedulers import MASK, PaperPolicy, phase_entropy_budget
from fastdlms.method.dream.phase_cache import pending_phase_rows
from fastdlms.method.cache_governor import StagnationRefresh
from fastdlms.method.dream.router import StepRouter
from fastdlms.method.dream.batching import DensePrefixRequest
from fastdlms.method.dream.stale_draft import StaleDraftObserver
from fastdlms.method.dream.speculation import DenseStepSpeculator


class SharedPrefill:
    """Share the exact initial masked-canvas body evaluation across candidates.

    Arrays are immutable: each trajectory gets its own cache list and later
    sparse updates produce new arrays. No sampled tokens or RNG state are shared.
    Preparation happens inside the first candidate's timed prefix.
    """
    def __init__(self):
        self.identity = None
        self.cache = None
        self.features = None
        self.evaluations = 0

    def get(self, model, prompt, n, queries):
        identity = (id(model), tuple(prompt), n)
        if self.identity is not None and self.identity != identity:
            raise ValueError('shared prefill is scoped to one model/prompt/canvas')
        computed = self.cache is None
        plen = len(prompt)
        if computed:
            self.identity = identity
            self.cache = [None] * model.cfg['NumLayers']
            ids = list(prompt) + [MASK] * n
            self.features = model.forward_window_features(
                ids, list(range(plen - 1, plen + n - 1)), np.arange(len(ids)), self.cache, True)
            mx.eval(self.features, self.cache)
            self.evaluations += 1
        rows = mx.array(np.asarray(queries, dtype=np.int32) - (plen - 1))
        return self.features[:, rows], list(self.cache), computed


@mx.compile
def sampled_reveal_statistics(logits, temperature, key):
    # Keep the existing draw and all paper-proxy statistics under the base
    # model distribution. A separate tempered distribution controls reveals.
    base = sampled_statistics(logits, temperature, key)
    scaled = logits.astype(mx.float32) / temperature
    logp = scaled - mx.logsumexp(scaled,axis=-1,keepdims=True)
    probability = mx.exp(logp)
    proposed = mx.take_along_axis(probability,base[0][:,None],axis=-1)[:,0]
    return (*base,proposed,-mx.sum(probability*logp,axis=-1))


def nucleus_logits(logits, top_p):
    """Dream's descending cumulative cutoff, retaining the crossing token.

    Scatter back to vocabulary order before sampling. Sorting is bounded by the
    existing head chunk, and its full cost is inside generation timing.
    """
    indices = mx.argsort(-logits, axis=-1)
    sorted_logits = mx.take_along_axis(logits, indices, axis=-1)
    cumulative = mx.cumsum(mx.softmax(sorted_logits, axis=-1), axis=-1)
    previous = mx.concatenate([mx.zeros_like(cumulative[:, :1]), cumulative[:, :-1]], axis=-1)
    keep = mx.put_along_axis(mx.zeros_like(logits, dtype=mx.bool_), indices,
                             previous <= top_p, axis=-1)
    return mx.where(keep, logits, mx.finfo(mx.float32).min)


@mx.compile
def nucleus_statistics(logits, temperature, top_p, key, greedy=False):
    logits = logits.astype(mx.float32)
    base_logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    base_probability = mx.exp(base_logp)
    scaled = logits if greedy else logits / temperature
    filtered = nucleus_logits(scaled, top_p)
    token = mx.argmax(filtered, axis=-1) if greedy else mx.random.categorical(filtered, axis=-1, key=key)
    logp = filtered - mx.logsumexp(filtered, axis=-1, keepdims=True)
    probability = mx.exp(logp)
    return (token,
            mx.take_along_axis(base_probability, token[:, None], axis=-1)[:, 0],
            -mx.sum(base_probability * base_logp, axis=-1),
            mx.max(base_probability, axis=-1),
            mx.take_along_axis(probability, token[:, None], axis=-1)[:, 0],
            -mx.sum(probability * logp, axis=-1))


def bounded_statistics(model, features, temperature, key, chunk_rows=32,
                       batch_chunks=1, caches=None, projection_chunks=1, tempered_reveals=False,
                       top_p=1.):
    # Keep the original per-chunk RNG splits and matrix shapes. Deferring a
    # bounded group of evaluations only removes host/GPU synchronization points.
    if chunk_rows < 1 or batch_chunks < 1 or projection_chunks < 1:
        raise ValueError('positive head chunk and batch sizes required')
    if not np.isfinite(top_p) or not 0 < top_p <= 1 or (top_p < 1 and not tempered_reveals):
        raise ValueError('top-p requires a probability in (0,1] and separate reveal statistics')
    outputs = [[] for _ in range(6 if tempered_reveals else 4)]
    pending = []
    def drain():
        mx.eval(pending, caches)
        for values in pending:
            for dest, value in zip(outputs, values):
                dest.append(np.array(value))
        pending.clear()
    projected = None
    group_rows = chunk_rows * projection_chunks
    for start in range(0, features.shape[1], chunk_rows):
        if start % group_rows == 0:
            projected = model.linear(features[:, start:start + group_rows], 'output')[0]
        offset = start % group_rows
        logits = projected[offset:offset + chunk_rows]
        if temperature:
            key, sampling_key = mx.random.split(key)
            if top_p < 1:
                values = nucleus_statistics(logits, mx.array(temperature), mx.array(top_p), sampling_key)
            else:
                function = sampled_reveal_statistics if tempered_reveals else sampled_statistics
                values = function(logits, mx.array(temperature), sampling_key)
        elif top_p < 1:
            values = nucleus_statistics(logits, mx.array(1.), mx.array(top_p), key, greedy=True)
        else:
            token, confidence, entropy = compiled_statistics(logits)
            values = (token, confidence, entropy, confidence)
            if tempered_reveals:
                values += (confidence,entropy)
        pending.append(values)
        if len(pending) == batch_chunks:
            drain()
    if pending:
        drain()
    return tuple(np.concatenate(v) for v in outputs), key


def completed_result(tokens, started, progress, termination):
    # Only a fully resolved prefix ending at EOS is a valid early stop.
    prefix = []
    stopped = False
    for token in tokens:
        if token == MASK:
            break
        if token in (151643, 151645):
            stopped = True
            break
        prefix.append(int(token))
    unresolved = int(np.count_nonzero(np.asarray(tokens) == MASK))
    valid = stopped or unresolved == 0
    if valid:
        r = finish(list(tokens), started, progress.steps, progress.full_passes,
                   progress.cached_passes, progress.trace)
    else:
        mx.synchronize()
        seconds = time.perf_counter() - started
        r = dict(generated_ids=prefix, output_tokens=len(prefix), seconds=seconds,
                 tok_per_sec=len(prefix) / seconds, steps_taken=progress.steps,
                 full_passes=progress.full_passes, cached_passes=progress.cached_passes,
                 step_trace=progress.trace, raw_canvas=list(map(int, tokens)))
    r.update(generation_valid=valid, unresolved_masks=unresolved,
             termination=('resolved_eos' if stopped else termination))
    return r


def paper_trajectory(model, prompt, opts, progress, shared_prefill=None):
    opts.validate()
    structural=getattr(model,'structural_guard',None) if opts.structural_guard!='off' else None
    if opts.structural_guard!='off' and (structural is None or structural.mode!=opts.structural_guard):
        raise ValueError('Structural guard needs a matching model token-text decoder')
    if not prompt:
        raise ValueError('Dream requires the preceding prediction row')
    policy = PaperPolicy(opts)
    ids = list(prompt) + [MASK] * opts.n
    plen = len(prompt)
    history = np.full(len(ids), -1, np.int32)
    cache = [None] * model.cfg['NumLayers']
    last_full = last_phase = -1
    key = mx.random.key(progress.seed)
    prefill_reuses = 0
    previous_commits = []
    commit_confidence = np.full(opts.n, np.nan, dtype=np.float32) if opts.record_commit_confidence else None
    observer = StaleDraftObserver() if opts.observe_stale_draft or opts.speculative_dense_steps > 1 else None
    speculator = (DenseStepSpeculator(getattr(model,'dense_step_evaluator',None))
                  if opts.speculative_dense_steps > 1 else None)
    cache_epoch = 0
    governor = (StagnationRefresh(opts.refresh_window, opts.refresh_max_mean_commits)
                if opts.refresh_window else None)
    started = time.perf_counter()
    def result_at_end(termination):
        result = completed_result(ids[plen:], started, progress, termination)
        if commit_confidence is not None:
            visible = commit_confidence[:result['output_tokens']]
            if not np.all(np.isfinite(visible)) or np.any((visible < 0) | (visible > 1)):
                raise RuntimeError('Every visible token needs its own base-distribution commit probability')
            result['commit_confidences'] = visible.tolist()
            result['commit_confidence_distribution'] = 'base probability of the actual committed token'
        if observer is not None:
            result['stale_draft_observation'] = observer.report()
            if speculator is not None:
                result['stale_draft_observation']['qualification'] = 'Stale predictions recorded during verified two-state batching; bodies may be reused only after exact state checks. No stale draft tokens are committed.'
        if speculator is not None:
            result['dense_speculation'] = speculator.report()
        return result
    while True:
        if opts.router_after_steps and progress.steps >= opts.router_after_steps and not isinstance(policy,StepRouter):
            policy = StepRouter(opts,policy,commitment_proxies)
        policy_before = copy.copy(policy)
        request = policy.request(ids[plen:])
        if request is None:
            progress.result = result_at_end('policy_finished')
            progress.result.update(shared_prefill_reuses=prefill_reuses,
                                   body_evaluations=progress.steps - prefill_reuses +
                                   (speculator.attempts-speculator.hits if speculator is not None else 0))
            return
        phase = request['start'] // opts.refresh_span
        context_end = (min(len(ids), plen + phase * opts.refresh_span + opts.lookahead)
                       if opts.lookahead else len(ids))
        anchor = opts.cache_mode == 'anchored' and (progress.steps == 0 or phase != last_phase)
        if anchor:
            # A common cache adaptation, outside the paper's scheduled reveals:
            # fix the first unresolved phase token using the full fresh context.
            # Restore the scheduler so this extra pass cannot consume its quota.
            policy = policy_before
            phase_start = phase * opts.refresh_span
            phase_end = min(phase_start + opts.refresh_span, opts.n)
            first = np.flatnonzero(np.asarray(ids[plen + phase_start:plen + phase_end]) == MASK)[0]
            request = dict(targets=np.array([phase_start + first]), quota=1, start=phase_start)
        targets = request['targets'] + plen
        queries = targets - 1
        requested_refresh = bool(governor is not None and governor.should_refresh(phase))
        full = (progress.steps == 0 or opts.cache_mode == 'full' or requested_refresh or
                (phase != last_phase and (phase < last_phase or
                                         phase // opts.prefix_cache_phases != last_phase // opts.prefix_cache_phases)))
        prefix_anchor = bool(anchor and not full and opts.prefix_cache_phases > 1)
        cache_epoch += int(full or prefix_anchor)
        observe_dense = bool(observer is not None and isinstance(policy,StepRouter) and
                             progress.selected_for_completion and opts.greedy_after_selection and
                             opts.cache_mode=='anchored' and opts.phase_rows=='dense' and
                             not anchor and not full and not prefix_anchor)
        draft_plan = (observer.prepare(policy, request, ids[plen:], phase, opts.refresh_span, observe_dense)
                      if observer is not None else None)
        new_cache_rows = 0
        if full:
            active = np.arange(context_end, dtype=np.int32)
            if opts.lookahead:
                # A growing context changes KV lengths. Replace the cache on
                # phase refresh; do not slice-update a shorter old allocation.
                cache = [None] * model.cfg['NumLayers']
            last_full = progress.steps
        elif prefix_anchor:
            cache, old_length = prefix_cache.grow_cache(cache, context_end)
            active = prefix_cache.anchor_rows(plen, phase * opts.refresh_span, opts.refresh_span,
                                              opts.recent, context_end, old_length, queries)
            new_cache_rows = context_end-old_length
        elif opts.cache_mode == 'anchored':
            start = plen + phase * opts.refresh_span
            end = min(start + opts.refresh_span, len(ids))
            active = (pending_phase_rows(ids, start, end, previous_commits)
                      if opts.phase_rows == 'pending' else np.arange(start, end, dtype=np.int32))
        else:
            recent = recent_positions(history, opts.recent, last_full)
            active = np.unique(np.concatenate([queries, recent, recent - 1]))
        profile = getattr(model, 'profile_steps', False)
        body_started = time.perf_counter() if profile else 0.
        reused = False
        spec_attempted = spec_reused = False
        prepared = (speculator.take(ids[plen:], queries.tolist(), phase, int(active[0]), len(active),
                                    context_end, cache_epoch, cache, observe_dense)
                    if speculator is not None else None)
        if prepared is not None:
            features, future_cache = prepared
            cache[:] = future_cache
            spec_reused = True
        elif progress.steps == 0 and shared_prefill is not None:
            features, cache, computed = shared_prefill.get(model, prompt, context_end - plen, queries)
            reused = not computed
            prefill_reuses += int(reused)
        elif opts.cache_mode == 'anchored' and not full and not prefix_anchor and opts.phase_rows == 'dense':
            offset = int(active[0])
            rows = queries - offset
            if np.any(rows < 0) or np.any(rows >= len(active)):
                raise ValueError('anchor did not retain the preceding Dream prediction row')
            if speculator is not None and observe_dense and draft_plan['eligible']:
                features = speculator.evaluate(model, ids[offset:offset+len(active)], rows.tolist(),
                                                cache, offset, plen, phase, context_end, cache_epoch, draft_plan)
                spec_attempted = True
            elif getattr(model, 'candidate_batch_size', 1) > 1 and not progress.selected_for_completion:
                features = yield DensePrefixRequest(model, ids[offset:offset+len(active)],
                                                    rows.tolist(), cache, offset)
            else:
                features = model.forward_features(ids[offset:offset + len(active)], rows.tolist(), cache, offset)
        else:
            if np.any(queries >= context_end):
                raise ValueError('scheduler query lies beyond retained future context')
            features = model.forward_window_features(ids[:context_end], queries.tolist(), active, cache, full)
        last_phase = phase
        deferred_head = getattr(model, 'defer_head_eval', False)
        if not deferred_head:
            mx.eval(features, cache)
        body_finished = time.perf_counter() if profile else 0.
        repair = bool(request.get('repair'))
        greedy_continuation = bool((opts.greedy_after_steps and progress.steps >= opts.greedy_after_steps) or
                                   (opts.greedy_after_selection and progress.selected_for_completion))
        temperature = 0. if repair or greedy_continuation else opts.temperature
        statistics, key = bounded_statistics(
            model, features, temperature, key,
            batch_chunks=2 if deferred_head else 1,
            caches=cache if deferred_head else None,
            projection_chunks=getattr(model, 'head_projection_chunks', 1),
            tempered_reveals=opts.tempered_reveals, top_p=opts.top_p)
        token,confidence,entropy,argmax = statistics[:4]
        reveal_confidence,reveal_entropy = statistics[4:] if opts.tempered_reveals else (confidence,entropy)
        head_finished = time.perf_counter() if profile else 0.
        if profile:
            progress.body_seconds += body_finished - body_started
            progress.head_seconds += head_finished - body_finished
        proxy_confidence = confidence if opts.prediction_confidence == 'proposed' else argmax
        guard_active=structural is not None and progress.selected_for_completion
        if anchor:
            chosen = np.array([0])
        elif repair and guard_active:
            # Refine unresolved holes from left to right. A more confident
            # later closing delimiter must not leap over an earlier hole.
            chosen = np.array([int(np.argmin(targets))])
        elif isinstance(policy,StepRouter):
            chosen = policy.choose(reveal_confidence,reveal_entropy,request,
                                   proxy_confidence=proxy_confidence,proxy_entropy=entropy)
        else:
            chosen = policy.choose(reveal_confidence,reveal_entropy,request)
        retained = (np.ones(len(chosen), dtype=bool) if anchor or repair else policy.retain(reveal_confidence[chosen])) & (token[chosen] != MASK)
        structural_deferred=0
        if guard_active and opts.strategy=='dus' and not anchor and not repair:
            deferred=structural.deferred(token[chosen],targets[chosen],plen+progress.resolved_prefix)
            structural_deferred=int(np.count_nonzero(retained & deferred))
            retained &= ~deferred
        if (anchor or repair) and not np.all(retained):
            raise RuntimeError('anchor/repair proposed a mask token instead of making progress')
        committed = chosen[retained]
        # Appendix A defines S_t as newly revealed positions that remain
        # unmasked. Read their pre-commit statistics, excluding DUS rejections.
        # Eq.4 defines c_i for the argmax token. Appendix A and the upstream
        # stochastic tracer instead store p(proposed token). Keep both explicit
        # so this ablation changes only prediction scoring, not sampling or J.
        m, j = commitment_proxies(proxy_confidence[committed], entropy[committed])
        for idx, keep in zip(chosen, retained):
            target = int(targets[idx])
            ids[target] = int(token[idx]) if keep else MASK
            history[target] = progress.steps if keep else -1
            if commit_confidence is not None:
                commit_confidence[target-plen] = confidence[idx] if keep else np.nan
        previous_commits = targets[committed].tolist()
        if governor is not None:
            governor.observe(phase, full=full, new_commits=len(committed), requested=requested_refresh)
        progress.stagnation_refreshes += int(requested_refresh)
        progress.steps += 1
        progress.committed = int(np.count_nonzero(np.asarray(ids[plen:]) != MASK))
        while progress.resolved_prefix<opts.n and ids[plen+progress.resolved_prefix] not in (MASK,151643,151645):
            progress.resolved_prefix+=1
        progress.full_passes += int(full and not reused)
        progress.cached_passes += int(not full or reused)
        progress.prediction_proxy += m
        progress.selection_proxy += j
        progress.trace.append(dict(step=progress.steps, committed=progress.committed,
                                   full=full and not reused, shared_prefill_reuse=reused,
                                   active_rows=0 if reused or spec_reused else len(active), prediction_rows=len(queries),
                                   context_tokens=context_end,
                                   new_reveals=len(chosen), retained=int(np.count_nonzero(retained)),
                                   new_commits=len(committed),
                                   phase_anchor=anchor, scheduled_calls=policy.calls,
                                   phase_rows_policy=opts.phase_rows,
                                   stagnation_refresh=requested_refresh,
                                   dus_repair=repair, sampling_temperature=temperature,
                                   greedy_continuation=greedy_continuation,
                                   prediction_confidence=opts.prediction_confidence,
                                   reveal_statistics=('nucleus' if opts.top_p < 1 else
                                                      'temperature_scaled' if opts.tempered_reveals and temperature else 'base'),
                                   top_p=opts.top_p,
                                   remasked=int(len(chosen) - np.count_nonzero(retained)),
                                   block_start=request['start'], prediction_proxy=m, selection_proxy=j))
        progress.trace[-1].update(resolved_prefix=progress.resolved_prefix,
                                 structural_guard=opts.structural_guard if guard_active and opts.strategy=='dus' else 'off',
                                 structural_deferrals=structural_deferred,
                                 causal_repair=bool(repair and guard_active))
        progress.trace[-1].update(prefix_cache_anchor=prefix_anchor, prefix_cache_new_rows=new_cache_rows)
        if speculator is not None:
            progress.trace[-1].update(speculative_body_batch=spec_attempted, speculative_body_reuse=spec_reused)
        if observer is not None:
            progress.trace[-1]['stale_draft'] = observer.complete(draft_plan, ids[plen:], phase,
                                                                progress.steps, observe_dense)
            if observe_dense:
                observer.remember(phase, request['targets'], token, reveal_confidence, reveal_entropy,
                                  proxy_confidence, entropy)
            else:
                observer.previous = None
        if isinstance(policy,StepRouter):
            progress.trace[-1]['step_router'] = (dict(scheduler='anchor',proposals=[]) if anchor else policy.last_choice)
        if opts.strategy == 'eb':
            progress.trace[-1]['entropy_budget'] = phase_entropy_budget(
                opts.gamma, opts.gamma_end, request.get('resolved', 0), request.get('width', opts.n))
        if profile:
            progress.trace[-1].update(body_seconds=body_finished-body_started,
                                      head_seconds=head_finished-body_finished)
        if progress.steps % 32 == 0:
            print(f'  {opts.strategy} seed={progress.seed} step={progress.steps} committed={progress.committed}/{opts.n}', flush=True)
        stopped = False
        for token_id in ids[plen:]:
            if token_id == MASK:
                break
            if token_id in (151643, 151645):
                stopped = True
                break
        if stopped or progress.committed == opts.n:
            progress.result = result_at_end('canvas_filled')
            progress.result.update(shared_prefill_reuses=prefill_reuses,
                                   body_evaluations=progress.steps - prefill_reuses +
                                   (speculator.attempts-speculator.hits if speculator is not None else 0))
            return
        yield progress
