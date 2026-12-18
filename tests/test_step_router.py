"""Independent proposal choices, state isolation and conservative fallback."""
from dataclasses import replace
import numpy as np
from fastdlms.method.dream.schedulers import MASK, PaperOptions, PaperPolicy
from fastdlms.method.dream.router import StepRouter


def proxies(confidence,entropy):
    if not len(confidence):return 0.,0.
    gated=confidence[entropy <= np.median(entropy)]
    return float(-np.log(gated).sum()),float(np.sum(entropy)-np.max(entropy))


opts=PaperOptions(n=64,steps=32,cache_mode='anchored',local_window=64,router_after_steps=1)
tokens=np.full(64,MASK);tokens[0]=2

def proposal(option=opts,initial=None,canvas=tokens):
    router=StepRouter(option,initial or PaperPolicy(option),proxies)
    request=router.request(canvas)
    return router,request

router,request=proposal()
choice=router.choose(np.full(63,.999),np.zeros(63),request)
assert router.last_choice['scheduler']=='eb' and len(choice)==63
assert router.calls==1 and router.policies['eb'].calls==1
assert all(router.policies[name].calls==0 for name in ('topk_c','bd','dus'))
assert router.policies['bd'].slot==router.policies['dus'].slot==0
print('EB can commit a confident phase; unselected BD/DUS state and quotas stay untouched')

router,request=proposal()
confidence=np.full(63,.2);entropy=np.ones(63)
for target,value in ((31,.98),(47,.97)):
    index=np.where(request['targets']==target)[0][0]
    confidence[index]=value;entropy[index]=.3
choice=router.choose(confidence,entropy,request)
assert router.last_choice['scheduler']=='topk_c'
assert set(request['targets'][choice])=={31,47}
assert router.policies['topk_c'].calls==1 and router.policies['bd'].slot==0
print('Top-k-C can choose across the phase when first-block BD/DUS proposals fail confidence limits')

router,request=proposal(replace(opts,router_proxy_cap=.4))
confidence=np.full(63,.2);entropy=np.full(63,1.5)
for target,value,h in ((48,.91,1.3),(49,.90,1.3),(4,.89,.4),(5,.88,.4)):
    index=np.where(request['targets']==target)[0][0]
    confidence[index]=value;entropy[index]=h
choice=router.choose(confidence,entropy,request)
assert router.last_choice['scheduler']=='bd' and set(request['targets'][choice])=={4,5}
assert router.policies['bd'].slot==1 and router.policies['topk_c'].calls==0
print('BD wins a lower-proxy first-block set when the global top-k set exceeds the proxy cap')

dus_opts=replace(opts,strategy='dus')
initial=PaperPolicy(dus_opts);initial.slot=2;initial.calls=2
partly=tokens.copy();partly[[4,8,12]]=2
router,request=proposal(dus_opts,initial,partly)
confidence=np.full(len(request['targets']),.98);entropy=np.full(len(confidence),.2)
choice=router.choose(confidence,entropy,request)
assert router.last_choice['scheduler']=='dus' and set(request['targets'][choice])=={2,6,10,14}
assert router.policies['dus'].slot==3 and initial.slot==2
assert router.calls==3
print('DUS preserves its carried dilation state and can win a four-position confident proposal')

router,request=proposal(replace(opts,router_topk_max=16))
choice=router.choose(np.full(63,.98),np.full(63,.2),request)
assert router.last_choice['scheduler']=='topk_c' and len(choice)==16
assert router.policies['topk_c'].calls==1
assert len([p for p in router.last_choice['proposals'] if p['scheduler']=='topk_c'])==4
router,request=proposal(replace(opts,router_topk_max=16))
confidence=np.full(63,.4);entropy=np.full(63,2.)
confidence[:2]=.98;entropy[:2]=.2
choice=router.choose(confidence,entropy,request)
assert router.last_choice['scheduler']=='topk_c' and len(choice)==2
print('Adaptive Top-k quota uses one paid proposal state, expands to16 when eligible, and rejects weak larger sets')

router,request=proposal(replace(opts,router_topk_max=16))
choice=router.choose(np.full(63,.999),np.zeros(63),request,
                     proxy_confidence=np.full(63,.3),proxy_entropy=np.full(63,3.))
assert len(choice)==1 and router.last_choice['fallback']
assert all(not p['eligible'] for p in router.last_choice['proposals'])
assert router.last_choice['chosen_commits']==1
print('Sharpened reveal statistics cannot replace base M/J scoring or bypass the cap through a bulk fallback')

router,request=proposal()
choice=router.choose(np.full(63,.3),np.ones(63),request)
assert len(choice)==1 and router.last_choice['scheduler']=='eb' and router.last_choice['fallback']
for c,h in [(np.full(62,.9),np.ones(63)),(np.full(63,np.nan),np.ones(63)),
            (np.full(63,1.1),np.ones(63)),(np.full(63,.9),np.full(63,-1.))]:
    try:router.choose(c,h,request)
    except ValueError:pass
    else:raise AssertionError('Invalid router statistics accepted')
router.calls=opts.steps
assert router.request(tokens) is None
print('No eligible expansion falls back to one EB commitment; invalid statistics and exhausted budgets cannot produce false completion')
try:replace(opts,dus_repair=True).validate()
except ValueError:pass
else:raise AssertionError('Unimplemented greedy DUS repair/router combination accepted')
print('Router and standalone greedy DUS repair cannot silently mix incompatible proposal semantics')

threshold_opts=replace(opts,router_topk_max=32,router_confidence_floor=.9,router_proxy_cap=.5)
confidence=np.r_[np.full(13,.99),np.full(50,.2)]
entropy=np.r_[np.full(13,.2),np.full(50,1.)]
router,request=proposal(threshold_opts)
fixed_choice=router.choose(confidence,entropy,request)
assert len(fixed_choice)==8 and router.last_choice['scheduler']=='topk_c'
router,request=proposal(replace(threshold_opts,router_confidence_quota=True))
choice=router.choose(confidence,entropy,request)
assert len(choice)==13 and set(choice)==set(range(13))
assert router.last_choice['scheduler']=='topk_c' and router.policies['topk_c'].calls==1
assert all(router.policies[name].calls==0 for name in ('eb','bd','dus'))
assert len({p['commits'] for p in router.last_choice['proposals'] if p['scheduler']=='topk_c'})==6

router,request=proposal(replace(threshold_opts,router_confidence_quota=True,router_topk_max=6))
choice=router.choose(confidence,entropy,request)
assert len(choice)==6
assert [p['commits'] for p in router.last_choice['proposals'] if p['scheduler']=='topk_c']==[2,4,6]
router,request=proposal(replace(threshold_opts,router_confidence_quota=True))
choice=router.choose(confidence,entropy,request,
                     proxy_confidence=np.full(63,.3),proxy_entropy=np.full(63,3.))
assert len(choice)==1 and router.last_choice['fallback']
assert all(not p['eligible'] for p in router.last_choice['proposals'])
try:replace(threshold_opts,router_confidence_quota=True,router_after_steps=0).validate()
except ValueError:pass
else:raise AssertionError('Unused confidence-count quota silently accepted')
print('Confidence-count Top-k-C adds the exact13-position set, respects its cap/state isolation and never bypasses base M/J limits')
