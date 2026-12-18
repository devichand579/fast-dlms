"""Memory-bounded Nemotron diffusion/causal forward path for local experiments.

This is a separate model cohort. Diffusion predicts at the masked position;
causal verification predicts the next position. Draft KV is never committed.
No checkpoint Python module is imported or executed by the loader.
"""
import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from fastdlms.models.checkpoint import MappedTensor, checkpoint_name
from fastdlms.models.dream.base import load_checkpoint_tensor, fused_swiglu
from fastdlms.models.dream.projections import FusedDream

REPO = 'nvidia/Nemotron-Labs-Diffusion-8B'
REVISION = '16c67f0560b912e93e0cabb6e0c4f5c3086d95fc'


class NLDRope:
    """Pinned full-head YaRN frequencies, including cos/sin scaling.

    Validated against Transformers' _compute_yarn_parameters. Keep this small
    adapter independent of mlx-lm imports so the CPU reference environment can
    validate it without loading a second model stack.
    """
    def __init__(self, dims, parameters):
        p = parameters
        base,factor,original = p['rope_theta'],p['factor'],p['original_max_position_embeddings']
        if p['rope_type'] != 'yarn' or p.get('truncate',True) is not True or dims % 2:
            raise ValueError('Unsupported YaRN parameters')
        def mscale(value):
            return 1. if factor <= 1 else 1 + .1 * value * math.log(factor)
        self.mscale = p.get('attention_factor')
        if self.mscale is None:
            self.mscale = (mscale(p['mscale'])/mscale(p['mscale_all_dim'])
                           if p.get('mscale') and p.get('mscale_all_dim') else mscale(1.))
        def correction(rotations):
            return dims * math.log(original/(rotations*2*math.pi))/(2*math.log(base))
        low=max(math.floor(correction(p.get('beta_fast') or 32)),0)
        high=min(math.ceil(correction(p.get('beta_slow') or 1)),dims-1)
        if low==high:high+=.001
        extrapolation = 1-np.clip((np.arange(dims//2,dtype=np.float32)-low)/(high-low),0,1)
        frequencies = base ** (np.arange(0,dims,2,dtype=np.float32)/dims)
        inverse = extrapolation/frequencies + (1-extrapolation)/(factor*frequencies)
        self._freqs = mx.array(1/inverse)
        # Preserve the original fast path above. The explicit half-operation
        # profile follows the source's inverse-frequency expression order.
        native_inverse=((np.float32(1)/(np.float32(factor)*frequencies))*(1-extrapolation)
                        +(np.float32(1)/frequencies)*extrapolation)
        self._half_inverse = mx.array(native_inverse.astype(np.float32))
        self.dims=dims

    def __call__(self,x,offset=0,half_rounding=False):
        if half_rounding:
            positions=mx.arange(x.shape[-2],dtype=mx.float32)+offset
            angles=positions[:,None]*self._half_inverse[None,:]
            cos=(mx.cos(angles)*self.mscale).astype(x.dtype)
            sin=(mx.sin(angles)*self.mscale).astype(x.dtype)
            a=mx.take(x,mx.arange(self.dims//2),axis=-1).astype(mx.float32)
            b=mx.take(x,mx.arange(self.dims//2,self.dims),axis=-1).astype(mx.float32)
            cos,sin=cos.astype(mx.float32),sin.astype(mx.float32)
            ac=(a*cos).astype(x.dtype).astype(mx.float32)
            bs=(b*sin).astype(x.dtype).astype(mx.float32)
            bc=(b*cos).astype(x.dtype).astype(mx.float32)
            ass=(a*sin).astype(x.dtype).astype(mx.float32)
            return mx.concatenate([(ac-bs).astype(x.dtype),(bc+ass).astype(x.dtype)],axis=-1)
        if self.mscale != 1.:x=x*self.mscale
        return mx.fast.rope(x,self.dims,traditional=False,base=None,scale=1.,
                            offset=offset,freqs=self._freqs)


def native_name(name):
    key = checkpoint_name(name)
    return 'diffusion_head.weight' if key == 'lm_head.weight' else key.replace('model.', 'encoder.', 1)


def tensor_shapes(c):
    h, f = c['hidden_size'], c['intermediate_size']
    q, kv = c['num_attention_heads'] * c['head_dim'], c['num_key_value_heads'] * c['head_dim']
    shapes = {'token_embd.weight': (c['vocab_size'], h),
              'output.weight': (c['vocab_size'], h), 'output_norm.weight': (h,)}
    for i in range(c['num_hidden_layers']):
        for name, shape in {'attn_norm': (h,), 'ffn_norm': (h,), 'attn_q': (q, h),
                            'attn_k': (kv, h), 'attn_v': (kv, h), 'attn_output': (h, q),
                            'ffn_gate': (f, h), 'ffn_up': (f, h), 'ffn_down': (h, f)}.items():
            shapes[f'blk.{i}.{name}.weight'] = shape
    return shapes


class NLDCheckpoint:
    def __init__(self, root):
        self.root = Path(root).resolve()
        manifest = json.loads((self.root / 'download-manifest.json').read_bytes())
        if (manifest['repo'], manifest['revision'], manifest['status']) != (REPO, REVISION, 'verified'):
            raise ValueError('Requires verified pinned Nemotron diffusion checkpoint')
        self.config = json.loads((self.root / 'config.json').read_bytes())
        c = self.config
        if (c.get('model_type') != 'nemotron_labs_diffusion' or c.get('block_size') != 32
                or c.get('hidden_act') != 'silu' or c.get('attention_bias') or c.get('mlp_bias')
                or c.get('sliding_window') is not None or c.get('tie_word_embeddings')
                or c.get('dlm_paradigm') != 'bidirectional' or c.get('attention_dropout') != 0
                or c['rope_parameters'].get('rope_type') != 'yarn'):
            raise ValueError('Unsupported Nemotron architecture')
        self.path = self.root / 'model.safetensors'
        with self.path.open('rb') as stream:
            self.header_size = int.from_bytes(stream.read(8), 'little')
            if not 0 < self.header_size < 16 * 1024**2:
                raise ValueError('Invalid safetensors header length')
            raw = stream.read(self.header_size)
        self.header = json.loads(raw)
        self.shapes = tensor_shapes(c)
        if {native_name(n) for n in self.shapes} != set(self.header) - {'__metadata__'}:
            raise ValueError('Checkpoint tensor set differs from supported architecture')
        for name, shape in self.shapes.items():
            entry = self.header[native_name(name)]
            if tuple(entry['shape']) != shape or entry['dtype'] != 'BF16':
                raise ValueError(f'Unsupported shape/precision: {name}')
        if self.path.stat().st_size != manifest['files']['model.safetensors']['bytes']:
            raise ValueError('Checkpoint size differs from verified download')
        self.manifest = dict(repo=REPO, revision=REVISION, root=str(self.root),
                             header_sha256=hashlib.sha256(raw).hexdigest(),
                             weight_sha256=manifest['files']['model.safetensors']['sha256'],
                             qualification='Download manifest verified before loading; file size rechecked here.')

    def tensor(self, name):
        return MappedTensor(self.path, self.header_size, self.header[native_name(name)])


class NemotronDiffusion(FusedDream):
    def __init__(self, root, bits=6, mode='both', residual_float32=False, compute_float32=False,
                 official_half_ops=False):
        import os
        if os.environ.get('FASTDLMS_MEMORY_GUARDED') != '1':
            raise RuntimeError('Use run_limited.py with an 8 GiB budget')
        if bits not in (4, 6, 8) or mode not in ('none', 'both'):
            raise ValueError('Supported local precisions are Q4/Q6 and fused/unfused projections')
        if official_half_ops and (residual_float32 or compute_float32):
            raise ValueError('Official half operation order requires FP16 residual execution')
        source = NLDCheckpoint(root)
        c = source.config
        self.cfg = dict(Arch='nemotron_labs_diffusion', HiddenSize=c['hidden_size'],
                        IntermediateSize=c['intermediate_size'], NumLayers=c['num_hidden_layers'],
                        NumAttnHeads=c['num_attention_heads'], NumKVHeads=c['num_key_value_heads'],
                        HeadDim=c['head_dim'], VocabSize=c['vocab_size'], RMSNormEps=c['rms_norm_eps'],
                        MaxSeqLen=c['max_position_embeddings'])
        self.raw_config, self.bits, self.mode = c, bits, mode
        self.residual_float32 = residual_float32 or compute_float32
        self.official_half_ops = official_half_ops
        self.dtype, self.weights, self.splits = mx.float16, {}, {}
        self.gate_up_bits = None
        self.compile_ops = self.compile_body = True
        self.weight_source, self.weight_source_info = 'checkpoint', source.manifest
        self.host_embedding = source.tensor('token_embd.weight')
        # Stream one tensor at a time; never construct the dense 17GB model.
        names = ['output_norm.weight', 'output.weight']
        for i in range(self.cfg['NumLayers']):
            names.extend(n for n in source.shapes if n.startswith(f'blk.{i}.'))
        for name in names:
            tensor = source.tensor(name)
            self.weights[name] = load_checkpoint_tensor(tensor, self.dtype, bits, len(tensor.shape) == 2)
            if name.endswith('ffn_down.weight'):
                p = name.removesuffix('ffn_down.weight')
                if mode == 'both':
                    self.join(p+'attn_qkv', [p+'attn_'+s for s in ('q', 'k', 'v')])
                    self.join(p+'ffn_gate_up', [p+'ffn_gate', p+'ffn_up'])
                mx.clear_cache()
                print(f'loaded {p}active={mx.get_active_memory()/2**30:.3f}GiB', flush=True)
        self.rope = NLDRope(c['head_dim'], c['rope_parameters'])
        # Quantization always starts from FP16 values/scales above. FP32 is a
        # separate execution point, not a different weight quantizer.
        if compute_float32:self.dtype=mx.float32
        self._compiled_bodies = {}
        mx.clear_cache()

    def linear(self,x,name):
        if getattr(self,'residual_float32',False):x=x.astype(self.dtype)
        return super().linear(x,name)

    def norm(self,x,name):
        weight=self.weights[name+'.weight'].astype(x.dtype)
        if getattr(self,'official_half_ops',False):
            # The official decoder rounds normalized states to the input
            # dtype BEFORE multiplying the learned gain. A weighted fused
            # RMS kernel can instead round only after applying that gain.
            return mx.fast.rms_norm(x,None,self.cfg['RMSNormEps'])*weight
        return mx.fast.rms_norm(x,weight,self.cfg['RMSNormEps'])

    def joined_parts(self,x,name):
        value=self.linear(x,name)
        weight=self.weights[name+'.weight']
        total=weight[0].shape[0] if isinstance(weight,(tuple,list)) else weight.shape[0]
        boundaries=[0]+self.splits[name]+[total]
        # MLX0.32.5 Split lacks shapeless output-shape inference. Constant
        # gather indices preserve the fused coefficients and support a
        # reusable graph with a changing KV length.
        return [mx.take(value,mx.arange(a,b),axis=-1) for a,b in zip(boundaries,boundaries[1:])]

    def attention_projections(self,x,prefix):
        if self.mode=='both':return self.joined_parts(x,prefix+'attn_qkv')
        return super().attention_projections(x,prefix)

    def ffn_projections(self,x,prefix):
        if self.mode=='both':return self.joined_parts(x,prefix+'ffn_gate_up')
        return super().ffn_projections(x,prefix)

    def features(self, ids, rows, prefix=None, causal=True):
        if not ids or min(ids) < 0 or max(ids) >= self.cfg['VocabSize']:
            raise ValueError('Supported nonempty token input required')
        indices = np.asarray(rows, dtype=np.int32)
        if indices.ndim != 1 or not len(indices) or np.any(indices < 0) or np.any(indices >= len(ids)):
            raise ValueError('Prediction rows outside recomputed input')
        offset = 0 if prefix is None else prefix[0][0].shape[2]
        if prefix is not None:
            expected = (1, self.cfg['NumKVHeads'], offset, self.cfg['HeadDim'])
            if len(prefix) != self.cfg['NumLayers'] or any(k.shape != expected or v.shape != expected for k,v in prefix):
                raise ValueError('Inconsistent immutable causal prefix')
        if offset + len(ids) > self.cfg['MaxSeqLen']:
            raise ValueError('Context limit exceeded')
        x = mx.array(self.host_embedding[np.asarray(ids)].astype(np.float16))[None]
        if self.compile_body:
            # KV length changes every token. A shape-specialized whole-model
            # graph for each length retains substantial compiler memory. Keep
            # input row count/mode fixed per callable, allowing KV length to
            # vary without growing the graph cache with generation length.
            key=(len(ids),causal,prefix is None)
            if key not in self._compiled_bodies:
                self._compiled_bodies[key]=mx.compile(
                    lambda x,past,position:self.hidden_body(x,past,position,causal),shapeless=True)
            hidden,updated=self._compiled_bodies[key](x,prefix,mx.array(offset))
        else:
            hidden,updated=self.hidden_body(x,prefix,mx.array(offset),causal)
        return self.norm(hidden[:, mx.array(indices)], 'output_norm'), updated

    def hidden_body(self, x, prior_cache, offset, causal=True):
        if getattr(self,'residual_float32',False):x=x.astype(mx.float32)
        c, length = self.cfg, x.shape[1]
        # MLX's native causal mask uses lower-right alignment: every query
        # sees the known prefix plus earlier/equal positions of this input.
        mask = 'causal' if causal else None
        r = self.raw_config['rope_parameters']
        attn_scale = (1 + r['llama_4_scaling_beta'] * mx.log(1 + mx.floor(
            (mx.arange(length) + offset) / r['original_max_position_embeddings']))).astype(self.dtype)
        updated = []
        half_rounding=(self.dtype==mx.float16 and (getattr(self,'official_half_ops',False)
                                                or getattr(self,'residual_float32',False)))
        for i in range(c['NumLayers']):
            p = f'blk.{i}.'
            q,k,v = self.attention_projections(self.norm(x,p+'attn_norm'),p)
            q = q.reshape(1,length,c['NumAttnHeads'],c['HeadDim']).transpose(0,2,1,3)
            k = k.reshape(1,length,c['NumKVHeads'],c['HeadDim']).transpose(0,2,1,3)
            v = v.reshape(1,length,c['NumKVHeads'],c['HeadDim']).transpose(0,2,1,3)
            q = self.rope(q,offset=offset,half_rounding=half_rounding) * attn_scale[None,None,:,None]
            k = self.rope(k,offset=offset,half_rounding=half_rounding)
            if prior_cache is not None:
                k = mx.concatenate([prior_cache[i][0],k],axis=2)
                v = mx.concatenate([prior_cache[i][1],v],axis=2)
            updated.append((k,v))
            a = mx.fast.scaled_dot_product_attention(q,k,v,scale=c['HeadDim']**-.5,mask=mask,force_fused=True)
            a = a.transpose(0,2,1,3).reshape(1,length,c['HiddenSize'])
            x = x + self.linear(a,p+'attn_output')
            gate,up = self.ffn_projections(self.norm(x,p+'ffn_norm'),p)
            if (getattr(self,'official_half_ops',False) or
                    (getattr(self,'residual_float32',False) and self.dtype==mx.float16)):
                # Torch SiLU returns FP16, then the separate up multiplication
                # rounds again. Preserve that boundary explicitly.
                gate32=gate.astype(mx.float32)
                activated=(gate32*mx.sigmoid(gate32)).astype(gate.dtype)
                intermediate=activated*up
            else:
                intermediate=fused_swiglu(gate,up)
            x = x + self.linear(intermediate,p+'ffn_down')
        return x, updated

    def forward(self, *args, **kwargs):
        raise ValueError('Use features with explicit causal/diffusion mode and immutable prefix')

    def forward_features(self, *args, **kwargs):
        raise ValueError('Dream-style shifted/in-place cache API is invalid for Nemotron')


def crop_prefix(prefix, length):
    if length < 0 or not prefix or length > prefix[0][0].shape[2]:
        raise ValueError('Invalid verified prefix length')
    return [(k[:,:,:length,:],v[:,:,:length,:]) for k,v in prefix]


def accepted_tokens(draft, ar_predictions, remaining, eos_id):
    """Accept consecutive verified matches plus one causal correction/bonus.

    draft[0] is the already emitted seed. Its next-token prediction is output0.
    The committed cache grows by exactly the emitted count, retaining the seed
    and matching draft inputs but excluding the correction/bonus input.
    """
    if len(draft) != len(ar_predictions) or not draft or remaining < 1:
        raise ValueError('Equal nonempty draft/prediction arrays and positive budget required')
    count = 0
    while count < len(draft)-1 and draft[count+1] == ar_predictions[count]:
        count += 1
    result = list(ar_predictions[:min(count+1, remaining)])
    if eos_id in result:
        result = result[:result.index(eos_id)+1]
    return result
