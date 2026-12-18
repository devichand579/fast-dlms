"""Independent CPU-math gates for the LLaDA port, without loading 8B weights."""
import sys
import os
from pathlib import Path
import unittest
import mlx.core as mx
if os.environ.get('FASTDLMS_TEST_CPU')=='1':mx.set_default_device(mx.cpu)
import numpy as np
import importlib.util
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('Install fast-dlms[test] for the independent PyTorch math reference')
import torch
from fastdlms.models.llada.model import LLaDADiffusion


def precise_cpu(test):
    def run(*args,**kwargs):
        previous=mx.default_device();mx.set_default_device(mx.cpu)
        try:return test(*args,**kwargs)
        finally:mx.set_default_device(previous)
    return run


def tiny():
    m=LLaDADiffusion.__new__(LLaDADiffusion)
    m.cfg=dict(HiddenSize=128,IntermediateSize=256,NumLayers=2,NumAttnHeads=2,NumKVHeads=2,
               HeadDim=64,VocabSize=64,RMSNormEps=1e-5,RopeTheta=500000.,MaskTokenID=0,MaxSeqLen=256)
    m.mode='none';m.dtype=mx.float32;m.weights={};m.host_embedding=None
    m.compile_body=False;m.compile_ops=True;m.bits=6;m.gate_up_bits=None
    rng=np.random.default_rng(812)
    m.weights['token_embd.weight']=mx.array(rng.normal(0,.2,(64,128)).astype(np.float32))
    m.weights['output.weight']=mx.array(rng.normal(0,.07,(64,128)).astype(np.float32))
    m.weights['output_norm.weight']=mx.array(rng.uniform(.8,1.2,128).astype(np.float32))
    for i in range(2):
        shapes=dict(attn_norm=(128,),ffn_norm=(128,),attn_q=(128,128),attn_k=(128,128),attn_v=(128,128),
                    attn_output=(128,128),ffn_gate=(256,128),ffn_up=(256,128),ffn_down=(128,256))
        for name,shape in shapes.items():
            a=rng.uniform(.8,1.2,shape) if len(shape)==1 else rng.normal(0,.04,shape)
            m.weights[f'blk.{i}.{name}.weight']=mx.array(a.astype(np.float32))
    return m


def cpu(m,ids,positions,prior=None):
    c=m.cfg;w={k:torch.from_numpy(np.array(v)) for k,v in m.weights.items()}
    x=w['token_embd.weight'][ids][None];updated=[]
    positions=torch.tensor(positions,dtype=torch.float32)
    def linear(x,name):return x@w[name+'.weight'].T
    def norm(x,name):
        original=x.dtype;value=x.float()
        normalized=(value*torch.rsqrt(value.pow(2).mean(-1,keepdim=True)+c['RMSNormEps'])).to(original)
        return normalized*w[name+'.weight'].to(original)
    def rope(x):
        inv=1/(c['RopeTheta']**(torch.arange(0,64,2,dtype=torch.float32)/64))
        a=positions[:,None]*inv[None,:];a=torch.cat([a,a],-1)[None,None]
        left,right=x.chunk(2,-1)
        return (x*a.cos()+torch.cat([-right,left],-1)*a.sin()).to(x.dtype)
    for i in range(2):
        p=f'blk.{i}.';normalized=norm(x,p+'attn_norm')
        q,k,v=[linear(normalized,p+'attn_'+name).reshape(1,len(ids),2,64).transpose(1,2) for name in ('q','k','v')]
        q,k=rope(q),rope(k)
        if prior is not None:
            fullk=torch.tensor(np.array(prior[i][0]));fullv=torch.tensor(np.array(prior[i][1]))
            fullk[:,:,positions.long(),:]=k;fullv[:,:,positions.long(),:]=v;k,v=fullk,fullv
        updated.append((k,v))
        a=(torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=False) if q.dtype==torch.float16 else
           torch.softmax((q@k.transpose(-1,-2))*(64**-.5),dim=-1)@v)
        a=a.transpose(1,2).reshape(1,len(ids),128)
        x=x+linear(a,p+'attn_output');normalized=norm(x,p+'ffn_norm')
        x=x+linear(torch.nn.functional.silu(linear(normalized,p+'ffn_gate'))*linear(normalized,p+'ffn_up'),p+'ffn_down')
    return norm(x,'output_norm').numpy(),updated


class LLaDAMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    @precise_cpu
    def test_full_and_dense_frozen_context_against_cpu(self):
        m=tiny();ids=list(range(12));cache=[None]*2
        got=m.forward_features(ids,list(range(12)),cache)
        wanted,_=cpu(m,ids,range(12))
        np.testing.assert_allclose(np.array(got),wanted,atol=1e-5,rtol=1e-5)
        prior=list(cache);changed=[22,23,24,25]
        got=m.forward_features(changed,list(range(4)),cache,3)
        wanted,_=cpu(m,changed,range(3,7),prior)
        np.testing.assert_allclose(np.array(got),wanted,atol=1e-5,rtol=1e-5)
    @precise_cpu
    def test_sparse_native_positions_against_cpu(self):
        m=tiny();ids=list(range(12));cache=[None]*2
        m.forward_features(ids,list(range(12)),cache)
        positions=np.array([1,5,6,10],np.int32);tokens=np.array([22,23,24,25],np.int32)
        x=m.weights['token_embd.weight'][mx.array(tokens)][None]
        got,_=m.sparse_hidden_body(x,mx.array(positions),cache)
        got=m.norm(got,'output_norm')
        wanted,_=cpu(m,tokens.tolist(),positions,cache)
        np.testing.assert_allclose(np.array(got),wanted,atol=1e-5,rtol=1e-5)
    def test_two_internal_states_match_separate_evaluations(self):
        from fastdlms.method.llada.batching import DensePrefixRequest, PrefixBatchEvaluator
        m=tiny();cache=[None]*2;m.forward_features(list(range(12)),list(range(12)),cache)
        requests=[DensePrefixRequest(m,ids,list(range(4)),list(cache),3) for ids in ([22,23,24,25],[26,27,28,29])]
        expected=[np.array(m.forward_features(r.ids,r.rows,list(cache),r.offset)) for r in requests]
        actual=PrefixBatchEvaluator(2)(requests)
        for a,b in zip(actual,expected):np.testing.assert_allclose(np.array(a),b,atol=1e-5,rtol=1e-5)
    def test_declared_fp16_norm_rope_and_silu_boundaries(self):
        m=tiny();m.dtype=mx.float16
        m.weights={k:v.astype(mx.float16) for k,v in m.weights.items()}
        ids=list(range(12));cache=[None]*2
        actual=m.forward_features(ids,list(range(12)),cache)
        expected,_=cpu(m,ids,range(12))
        np.testing.assert_allclose(np.array(actual),expected,atol=.006,rtol=.006)


if __name__=='__main__':unittest.main()
