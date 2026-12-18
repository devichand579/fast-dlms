"""AR controls, diffusion self-speculation, and four-policy/seed draft search.

All causal-verification failures are discarded inside the measured timer. The
AR verifier protects its own greedy distribution, not factual correctness.
Paper policies operate on a 32-token draft canvas, an explicit adaptation.
"""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np
from transformers import PreTrainedTokenizerFast

from fastdlms.models.nemotron.model import accepted_tokens, crop_prefix
from fastdlms.models.dream.base import commitment_proxies, compiled_statistics
from fastdlms.method.dream.selection import sampled_statistics
from fastdlms.method.dream.schedulers import MASK, NAMES, PaperOptions, PaperPolicy
from fastdlms.method.dream.router import StepRouter
from fastdlms.method.nemotron.sampling import target_tokens


def tokenizer_at(root):
    root=Path(root)
    c=json.loads((root/'tokenizer_config.json').read_bytes())
    args={k:c[k] for k in ('eos_token','bos_token','pad_token','unk_token') if c.get(k) is not None}
    tokenizer=PreTrainedTokenizerFast(tokenizer_file=str(root/'tokenizer.json'),**args)
    tokenizer.chat_template=(root/'chat_template.jinja').read_text()
    if tokenizer.eos_token_id != 11:
        raise ValueError('Unexpected stop token')
    return tokenizer


def chat_ids(tokenizer,text):
    # Transformers5 defaults to a dict-like result;4 returns a list. Request
    # one explicit representation so both validation environments agree.
    ids=tokenizer.apply_chat_template([dict(role='user',content=text)],tokenize=True,
        add_generation_prompt=True,enable_thinking=False,return_dict=False)
    if not isinstance(ids,list) or not ids or any(not isinstance(i,int) for i in ids):
        raise ValueError('A flat list of prompt token IDs is required')
    return ids


def draft_options(strategy, width):
    return PaperOptions(n=width,steps=8 if strategy=='bd' else 64,strategy=strategy,
        temperature=.7,gamma=.1,topk=4,bd_block=32,dus_block=16,dus_remask=.1,dus_repair=True)


def new_candidate(seed_token,width,strategy,seed,routed=False,confidence_floor=.9,topk_max=32):
    opts=draft_options(strategy,width)
    policy=PaperPolicy(opts)
    if routed:
        opts=replace(opts,steps=64,cache_mode='anchored',local_window=32,refresh_span=32,
                     router_after_steps=1,router_proxy_cap=1.,router_confidence_floor=confidence_floor,
                     router_topk_max=topk_max,router_confidence_quota=True,dus_repair=False)
        policy=StepRouter(opts,PaperPolicy(opts),commitment_proxies)
        policy.policies={name:PaperPolicy(draft_options(name,width)) for name in NAMES}
    ids=[100]*width;ids[0]=seed_token
    return dict(ids=ids,policy=policy,strategy=strategy,seed=seed,key=mx.random.key(seed),
                proxy_sum=0.,commits=0,calls=0,repairs=0,routed=routed,choices=Counter())


def advance_draft(model,prefix,state,temperature,trace,force_close=False):
    ids=state['ids']; canvas=np.array([MASK if t==100 else -1 for t in ids])
    pending=np.flatnonzero(canvas==MASK)
    if not len(pending):return False
    policy=state['policy']
    req=None if force_close else policy.request(canvas)
    repair=req is None or bool(req.get('repair'))
    if req is None:
        req=dict(targets=pending,quota=len(pending),start=0)
    targets=np.asarray(req['targets'])
    features,_=model.features(ids,targets.tolist(),prefix,causal=False)
    logits=model.linear(features,'output')[0]
    if temperature>0:
        state['key'],subkey=mx.random.split(state['key'])
        stats=sampled_statistics(logits,temperature,subkey)
    else:
        base=compiled_statistics(logits);stats=(*base,base[1])
    mx.eval(stats)
    token,confidence,entropy,argmax=[np.array(a) for a in stats]
    if repair:
        chosen=np.arange(len(targets))
    elif state['routed']:
        chosen=policy.choose(confidence,entropy,req,proxy_confidence=argmax,proxy_entropy=entropy)
    else:
        chosen=policy.choose(confidence,entropy,req)
    retained=(np.ones(len(chosen),bool) if repair else policy.retain(confidence[chosen])) & (token[chosen]!=100)
    chosen=chosen[retained]
    if repair and not len(chosen):
        raise RuntimeError('Draft repair proposed only mask tokens')
    for j in chosen:ids[int(targets[j])]=int(token[j])
    m,j=commitment_proxies(argmax[chosen],entropy[chosen])
    state['proxy_sum']+=m+j;state['commits']+=len(chosen);state['calls']+=1
    state['repairs']+=int(repair)
    choice='paid_closure' if force_close else 'paid_repair' if repair else policy.last_choice['scheduler'] if state['routed'] else state['strategy']
    state['choices'][choice]+=1
    trace.append(dict(kind='diffusion',scheduler=choice,seed=state['seed'],
                      committed=len(chosen),temperature=temperature,proxy_m=m,proxy_j=j,
                      body_rows=len(ids),head_rows=len(targets)))
    return True


def complete_draft(model,prefix,state,trace,refinement_budget=None):
    refinements=0
    while 100 in state['ids']:
        if state['calls']>=96:raise RuntimeError('Draft budget exhausted with masks')
        closing=refinement_budget is not None and refinements>=refinement_budget
        advance_draft(model,prefix,state,0.,trace,force_close=closing)
        refinements+=1
    return state['ids']


def prefill_known(model,prompt,trace,chunk_size=128):
    """Evaluate every known prompt token causally, bounding temporary storage."""
    if not prompt or not isinstance(chunk_size,int) or chunk_size<1:
        raise ValueError('A nonempty prompt and positive prefill chunk required')
    prefix=None
    for start in range(0,len(prompt),chunk_size):
        chunk=prompt[start:start+chunk_size]
        features,prefix=model.features(chunk,[len(chunk)-1],prefix,causal=True)
        mx.eval(features,prefix)
        trace.append(dict(kind='prefill',body_rows=len(chunk),
                          head_rows=int(start+len(chunk)==len(prompt))))
    return features,prefix


def generate(model,prompt,n,mode='ar',block=32,seed=42,selection_rule='proxy',log_progress=False,
             refinement_budget=None,router_confidence_floor=.9,router_topk_max=32,
             continuation_refinements=None,prefill_chunk=128,target_temperature=0.,target_seed=42,
             policy_strategy='eb',initial_state=None,prefilled=None,return_state=False,
             collect_target_proxies=False, task_stop_check=None):
    if not prompt or n<1 or block<2 or block>32 or mode not in ('ar','self_spec','joint','dlm','joint_dlm','policy_spec'):
        raise ValueError('Supported prompt/budget/mode required')
    if not np.isfinite(target_temperature) or target_temperature<0:raise ValueError('Finite nonnegative target temperature required')
    if target_temperature and mode in ('dlm','joint_dlm'):raise ValueError('Target sampling requires causal verification')
    if policy_strategy not in NAMES:raise ValueError('Unknown prefix policy')
    if initial_state is not None and prefilled is not None:raise ValueError('Resume state and prefill are exclusive')
    if selection_rule not in ('proxy','first','random'):
        raise ValueError('Unknown matched-cost selection rule')
    if refinement_budget is not None and refinement_budget<0:raise ValueError('Refinement budget must be nonnegative')
    if continuation_refinements is not None and continuation_refinements<0:
        raise ValueError('Continuation refinement budget must be nonnegative')
    if not 0<=router_confidence_floor<=1 or not 4<=router_topk_max<=32:
        raise ValueError('Supported router confidence/top-k bounds required')
    if len(prompt)+n>model.cfg['MaxSeqLen']:raise ValueError('Context exceeded')
    trace=[];generated=[];pool_report=[];selection=None;last_logged=0;policy_started=False
    target_confidence=[];target_entropy=[]
    def collect(logits,count):
        if collect_target_proxies and count:
            _,confidence,entropy=compiled_statistics(logits[:count]);mx.eval(confidence,entropy)
            target_confidence.extend(np.array(confidence).tolist());target_entropy.extend(np.array(entropy).tolist())
    mx.synchronize();started=time.perf_counter()
    if initial_state is not None:
        generated=list(initial_state['generated_ids']);token=initial_state['token'];prefix=initial_state['prefix']
        if len(generated)>n:raise ValueError('Resume state exceeds requested total budget')
        expected=len(prompt)+len(generated)-(token!=11)
        if prefix[0][0].shape[2]!=expected:raise ValueError('Resume KV length does not match visible prefix')
        if token!=11 and (not generated or generated[-1]!=token):raise ValueError('Invalid pending seed token')
        policy_started=initial_state.get('policy_started',False)
        selection=initial_state.get('selection');pool_report=list(initial_state.get('candidate_pool',[]))
    else:
        features,prefix=(prefill_known(model,prompt,trace,prefill_chunk) if prefilled is None else prefilled)
        logits=model.linear(features,'output')[0]
        token=int(target_tokens(logits,target_temperature,target_seed,0)[0].item())
        mx.eval(prefix)
        if token!=11:generated.append(token);collect(logits,1)
    initial_length=len(generated) if initial_state is not None else 0
    while token!=11 and len(generated)<n:
        if mode=='self_spec' and task_stop_check is not None and task_stop_check(generated):break
        if mode=='ar':
            features,prefix=model.features([token],[0],prefix,causal=True)
            logits=model.linear(features,'output')[0]
            token=int(target_tokens(logits,target_temperature,target_seed,len(generated))[0].item())
            # The compiled body returns hidden states AND all layer KV. Mark
            # both branches evaluated so retained lazy cache outputs cannot
            # keep previous graph state alive across thousands of AR steps.
            mx.eval(prefix)
            trace.append(dict(kind='ar',body_rows=1,head_rows=1))
            if token!=11:generated.append(token);collect(logits,1)
            if log_progress and len(generated)%128==0:
                print(f'progress tokens={len(generated)} active={mx.get_active_memory()/2**30:.3f}GiB cache={mx.get_cache_memory()/2**30:.3f}GiB elapsed={time.perf_counter()-started:.2f}s',flush=True)
            continue
        remaining=n-len(generated)
        width=min(block,remaining) # This many inputs predict at most width output tokens.
        if width==1:
            draft=[token]
        elif mode=='policy_spec' and not policy_started:
            state=new_candidate(token,width,policy_strategy,seed)
            for _ in range(2):advance_draft(model,prefix,state,.7,trace)
            draft=complete_draft(model,prefix,state,trace,refinement_budget)
            pool_report.append(dict(scheduler=policy_strategy,seed=seed,calls=state['calls'],
                                    commits=state['commits'],prefix_ids=list(state['ids'])))
            policy_started=True
        elif mode in ('joint','joint_dlm'):
            if selection is None:
                candidates=[new_candidate(token,width,name,seed+s) for name in NAMES for s in range(2)]
                for state in candidates:
                    for _ in range(2):advance_draft(model,prefix,state,.7,trace)
                scores=[s['proxy_sum']/max(s['commits']/max(width-1,1),1e-12) for s in candidates]
                selection=(int(np.argmin(scores)) if selection_rule=='proxy' else 0 if selection_rule=='first'
                           else int(np.random.default_rng(seed).integers(len(candidates))))
                for i,s in enumerate(candidates):
                    pool_report.append(dict(scheduler=s['strategy'],seed=s['seed'],calls=s['calls'],
                        commits=s['commits'],proxy_score=scores[i],selected=i==selection,
                        prefix_ids=list(s['ids'])))
                winner=candidates[selection]
                draft=complete_draft(model,prefix,winner,trace,refinement_budget)
                del candidates
            else:
                state=new_candidate(token,width,'eb',seed,routed=True,
                    confidence_floor=router_confidence_floor,topk_max=router_topk_max)
                budget=refinement_budget if continuation_refinements is None else continuation_refinements
                draft=complete_draft(model,prefix,state,trace,budget)
        else:
            draft=[token]+[100]*(width-1)
            features,draft_cache=model.features(draft,list(range(1,width)),prefix,causal=False)
            draft[1:]=np.array(mx.argmax(model.linear(features,'output')[0],axis=-1)).tolist()
            # This KV is bidirectional/provisional and must not survive into
            # causal verification. A throwaway `_` local still retains it.
            del features,draft_cache
            if 100 in draft:raise RuntimeError('Native one-pass draft proposed mask')
            trace.append(dict(kind='diffusion_native',body_rows=width,head_rows=width-1))
        if mode in ('dlm','joint_dlm'):
            # Direct diffusion emits the resolved canvas. The causal pass
            # commits a clean prefix and predicts the NEXT block's seed;
            # it does not verify/correct the emitted diffusion tokens.
            new_tokens=draft[1:]
            if 11 in new_tokens:
                generated.extend(new_tokens[:new_tokens.index(11)])
                token=11
                continue
            generated.extend(new_tokens)
            features,prefix=model.features(draft,[width-1],prefix,causal=True)
            token=int(mx.argmax(model.linear(features,'output')[0,0]).item())
            mx.eval(prefix)
            if token!=11:generated.append(token)
            trace.append(dict(kind='dlm_finalize',body_rows=width,head_rows=1,
                              emitted_diffusion_tokens=len(new_tokens)))
            del features
            if log_progress and len(generated)//128>last_logged:
                last_logged=len(generated)//128
                print(f'progress tokens={len(generated)} active={mx.get_active_memory()/2**30:.3f}GiB cache={mx.get_cache_memory()/2**30:.3f}GiB elapsed={time.perf_counter()-started:.2f}s',flush=True)
            continue
        old_length=prefix[0][0].shape[2]
        features,provisional=model.features(draft,list(range(width)),prefix,causal=True)
        logits=model.linear(features,'output')[0]
        predictions=np.array(target_tokens(logits,target_temperature,target_seed,len(generated))).tolist()
        accepted=accepted_tokens(draft,predictions,remaining,11)
        prefix=crop_prefix(provisional,old_length+len(accepted))
        mx.eval(prefix)
        token=accepted[-1]
        generated.extend(accepted[:-1] if token==11 else accepted)
        collect(logits,len(accepted)-int(token==11))
        trace.append(dict(kind='verify',body_rows=width,head_rows=width,accepted=len(accepted),
                          rejected_draft_inputs=width-len(accepted),prefix_length=old_length+len(accepted)))
        del provisional
        if log_progress and len(generated)//128>last_logged:
            last_logged=len(generated)//128
            print(f'progress tokens={len(generated)} accepted={len(accepted)} active={mx.get_active_memory()/2**30:.3f}GiB cache={mx.get_cache_memory()/2**30:.3f}GiB elapsed={time.perf_counter()-started:.2f}s',flush=True)
    mx.synchronize();seconds=time.perf_counter()-started
    result=dict(generated_ids=generated,output_tokens=len(generated),new_output_tokens=len(generated)-initial_length,seconds=seconds,
                actual_tok_per_sec=(len(generated)-initial_length)/seconds,stop_reason='eos' if token==11 else 'budget',
                all_discarded_work_included=True,mode=mode,block_length=block,temperature=target_temperature,target_seed=target_seed,
                candidate_temperature=.7 if mode in ('joint','joint_dlm','policy_spec') else None,selection_rule=selection_rule,
                causal_verification=mode in ('self_spec','joint','policy_spec'),
                refinement_budget=refinement_budget,router_confidence_floor=router_confidence_floor,
                continuation_refinements=continuation_refinements,prefill_chunk=prefill_chunk,
                router_topk_max=router_topk_max,
                candidate_pool=pool_report,trace=trace,body_evaluations=len(trace),
                target_confidence=target_confidence,target_entropy=target_entropy,
                accepted_per_verification=[r['accepted'] for r in trace if r['kind']=='verify'])
    if return_state:result['_state']=dict(generated_ids=generated,token=token,prefix=prefix,
        policy_started=policy_started,selection=selection,candidate_pool=pool_report)
    return result
