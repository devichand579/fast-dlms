"""Select real verified stochastic prefixes, then resume exactly one live state.

This is an explicit NLD adaptation of the paper ideas, not a reproduction:
EB/Top-k-C/BD/DUS x two diffusion proposal seeds, two stochastic draft passes
and one winner-policy refinement/closure at the beginning of each candidate.
Every candidate reaches a common32 visible-token prefix with causal categorical
verification, then all eight VERIFIED prefixes are ranked by normalized M+J.
Subsequent drafts are native one-pass diffusion with causal verification.
Target RNG streams are separate for each pair, including equal proposal seeds.
Selection changes the target output distribution; no AR equivalence is claimed
for the selected method. First/random controls pay for the identical full pool.
"""
import time

import mlx.core as mx
import numpy as np
from fastdlms.method.nemotron.generation import generate, prefill_known
from fastdlms.models.dream.base import commitment_proxies
from fastdlms.method.dream.schedulers import NAMES


def search(model,prompt,n=2048,prefix_tokens=32,temperature=.7,selection_rule='proxy',seed=42,
           log_progress=False, task_stop_check=None):
    if not 1<=prefix_tokens<=n:raise ValueError('Prefix must be within total output budget')
    if not np.isfinite(temperature) or temperature<=0:raise ValueError('Stochastic search requires positive finite target temperature')
    if selection_rule not in ('proxy','first','random'):raise ValueError('Unknown matched-cost selection')
    mx.synchronize();started=time.perf_counter();trace=[]
    known=prefill_known(model,prompt,trace)
    candidates=[];reports=[]
    for i,strategy in enumerate(NAMES):
        for sample in range(2):
            proposal_seed=seed+sample;target_seed=seed+1000*i+sample
            if log_progress:print(f'Prefix {strategy}/{proposal_seed}, target stream={target_seed}',flush=True)
            r=generate(model,prompt,prefix_tokens,'policy_spec',seed=proposal_seed,
                policy_strategy=strategy,target_temperature=temperature,target_seed=target_seed,
                prefilled=known,return_state=True,refinement_budget=1,collect_target_proxies=True)
            m,j=commitment_proxies(r['target_confidence'],r['target_entropy'])
            fraction=r['output_tokens']/n
            score=(m+j)/max(fraction,1e-12)
            state=r.pop('_state');candidates.append((state,r))
            reports.append(dict(scheduler=strategy,proposal_seed=proposal_seed,target_seed=target_seed,
                proxy_m=m,proxy_j=j,committed_fraction=fraction,proxy_score=score,generation=r))
    winner=(int(np.argmin([r['proxy_score'] for r in reports])) if selection_rule=='proxy' else 0
            if selection_rule=='first' else int(np.random.default_rng(seed).integers(len(reports))))
    state,chosen=candidates[winner];chosen_seed=reports[winner]['target_seed']
    for i,r in enumerate(reports):r['selected']=i==winner
    # Release discarded KV before continuing. Their serializable reports remain.
    del candidates,known
    selection_seconds=time.perf_counter()-started
    if log_progress:print(f'Selected prefix={winner}, {chosen["output_tokens"]} tokens, pool elapsed={selection_seconds:.3f}s',flush=True)
    continuation=generate(model,prompt,n,'self_spec',initial_state=state,
        target_temperature=temperature,target_seed=chosen_seed,log_progress=log_progress,task_stop_check=task_stop_check)
    mx.synchronize();seconds=time.perf_counter()-started
    ids=continuation['generated_ids']
    return dict(generated_ids=ids,output_tokens=len(ids),seconds=seconds,actual_tok_per_sec=len(ids)/seconds,
        stop_reason=continuation['stop_reason'],selection_rule=selection_rule,winner=winner,
        prefix_tokens=prefix_tokens,target_temperature=temperature,seed=seed,candidate_pool=reports,
        unique_verified_prefixes=len({tuple(r['generation']['generated_ids']) for r in reports}),
        selection_seconds=selection_seconds,shared_prefill_trace=trace,continuation=continuation,
        body_evaluations=len(trace)+sum(r['generation']['body_evaluations'] for r in reports)+continuation['body_evaluations'],
        discarded_visible_prefix_tokens=sum(r['generation']['output_tokens'] for i,r in enumerate(reports) if i!=winner),
        all_discarded_work_included=True,score_definition='M+J over verified base-distribution prefix statistics / committed fraction of total output budget',
        qualification='Development adaptation. Selection intentionally changes the target distribution; no quality gain or full goal success assumed.')
