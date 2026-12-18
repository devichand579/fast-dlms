"""Stream the pinned original LLaDA-8B-Instruct checkpoint into bounded MLX weights.

Architecture mapping follows its published llama blocks: same-position masked
prediction, bidirectional attention, FP32 RoPE, round-before-gain RMSNorm and
FP16 SiLU then up multiplication. No checkpoint Python module is executed.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import mlx.core as mx
from fastdlms.models.checkpoint import MappedTensor
from fastdlms.models.llada.base import load_checkpoint_tensor
from fastdlms.models.llada.window import WindowDream

REPO='GSAI-ML/LLaDA-8B-Instruct'
REVISION='08b83a6feb34df1a6011b80c3c00c7563e963b07'


def native_name(name):
    special={'token_embd.weight':'model.transformer.wte.weight',
             'output.weight':'model.transformer.ff_out.weight',
             'output_norm.weight':'model.transformer.ln_f.weight'}
    if name in special:return special[name]
    match=re.fullmatch(r'blk\.(\d+)\.([a-z_]+)\.weight',name)
    fields={'attn_norm':'attn_norm','ffn_norm':'ff_norm','attn_q':'q_proj',
            'attn_k':'k_proj','attn_v':'v_proj','attn_output':'attn_out',
            'ffn_gate':'ff_proj','ffn_up':'up_proj','ffn_down':'ff_out'}
    if match is None or match[2] not in fields:raise ValueError('Unknown LLaDA tensor')
    return f'model.transformer.blocks.{match[1]}.{fields[match[2]]}.weight'


@mx.compile
def llada_activation(gate,up):
    g=gate.astype(mx.float32)
    return (g*mx.sigmoid(g)).astype(gate.dtype)*up


def rope(x,offset,base):
    return mx.fast.rope(x.astype(mx.float32),x.shape[-1],traditional=False,
                        base=base,scale=1.,offset=offset).astype(x.dtype)


class LLaDACheckpoint:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.manifest=json.loads((self.root/'download-manifest.json').read_text())
        if (self.manifest['repo'],self.manifest['revision'],self.manifest['status'])!=(REPO,REVISION,'verified'):
            raise ValueError('Requires the content-verified pinned LLaDA checkpoint')
        self.config=json.loads((self.root/'config.json').read_text());c=self.config
        expected=dict(model_type='llada',block_type='llama',block_group_size=1,activation_type='silu',
                      rope=True,rope_full_precision=True,layer_norm_type='rms',weight_tying=False,
                      attention_layer_norm=False,include_bias=False,include_qkv_bias=False,
                      scale_logits=False,input_emb_norm=False,alibi=False)
        if any(c.get(k)!=v for k,v in expected.items()):raise ValueError('Unsupported LLaDA architecture')
        index=json.loads((self.root/'model.safetensors.index.json').read_text());self.index=index['weight_map'];self.headers={}
    def tensor(self,name):
        key=native_name(name);path=self.root/self.index[key]
        if path.name not in self.headers:
            if path.stat().st_size!=self.manifest['files'][path.name]['bytes']:raise ValueError('Checkpoint size mismatch')
            with path.open('rb') as stream:
                size=int.from_bytes(stream.read(8),'little');raw=stream.read(size)
            self.headers[path.name]=(size,json.loads(raw))
        size,header=self.headers[path.name]
        return MappedTensor(path,size,header[key])


class LLaDADiffusion(WindowDream):
    prediction_shift=0
    def __init__(self,root,bits=6):
        if os.environ.get('FASTDLMS_MEMORY_GUARDED')!='1':raise RuntimeError('Run through fastdlms run with the physical-memory guard active')
        source=LLaDACheckpoint(root);c=source.config
        self.cfg=dict(Arch='llada',HiddenSize=c['d_model'],IntermediateSize=c['mlp_hidden_size'],
                      NumLayers=c['n_layers'],NumAttnHeads=c['n_heads'],NumKVHeads=c['n_kv_heads'],
                      HeadDim=c['d_model']//c['n_heads'],VocabSize=c['vocab_size'],RMSNormEps=c['rms_norm_eps'],
                      RopeTheta=c['rope_theta'],MaskTokenID=c['mask_token_id'],MaxSeqLen=c['max_sequence_length'])
        self.raw_config=c;self.bits=bits;self.mode='none';self.dtype=mx.float16
        self.splits={};self.weights={};self.gate_up_bits=None
        self.compile_ops=self.compile_body=True
        self.weight_source='checkpoint'
        self.weight_source_info=dict(repo=REPO,revision=REVISION,
             download_manifest_sha256=hashlib.sha256((source.root/'download-manifest.json').read_bytes()).hexdigest())
        self.host_embedding=source.tensor('token_embd.weight')
        names=['output_norm.weight','output.weight']
        fields=['attn_norm','ffn_norm','attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down']
        names += [f'blk.{i}.{field}.weight' for i in range(c['n_layers']) for field in fields]
        if {native_name(n) for n in names+['token_embd.weight']}!=set(source.index):raise ValueError('Unexpected checkpoint tensors')
        for i,name in enumerate(names):
            tensor=source.tensor(name)
            self.weights[name]=load_checkpoint_tensor(tensor,self.dtype,bits,len(tensor.shape)==2)
            if name.endswith('ffn_down.weight'):
                mx.clear_cache();print(f'loaded {name} active={mx.get_active_memory()/2**30:.3f}GiB',flush=True)
        self.compiled_body=mx.compile(self.body)
        self.compiled_hidden_body=mx.compile(self.hidden_body)
        self.compiled_sparse=mx.compile(self.sparse_body)
        self.compiled_sparse_hidden=mx.compile(self.sparse_hidden_body)
        mx.clear_cache()

    def norm(self,x,name):
        return mx.fast.rms_norm(x,None,self.cfg['RMSNormEps'])*self.weights[name+'.weight'].astype(x.dtype)

    def hidden_body(self,x,prior_cache,offset):
        c=self.cfg;batch,length,_=x.shape;updated=[]
        for i in range(c['NumLayers']):
            p=f'blk.{i}.'
            q,k,v=self.attention_projections(self.norm(x,p+'attn_norm'),p)
            q=q.reshape(batch,length,c['NumAttnHeads'],c['HeadDim']).transpose(0,2,1,3)
            k=k.reshape(batch,length,c['NumKVHeads'],c['HeadDim']).transpose(0,2,1,3)
            v=v.reshape(batch,length,c['NumKVHeads'],c['HeadDim']).transpose(0,2,1,3)
            q=rope(q,offset,c['RopeTheta']);k=rope(k,offset,c['RopeTheta'])
            if prior_cache is not None:
                k=mx.slice_update(prior_cache[i][0],k,offset.reshape(1),axes=(2,))
                v=mx.slice_update(prior_cache[i][1],v,offset.reshape(1),axes=(2,))
            updated.append((k,v))
            a=mx.fast.scaled_dot_product_attention(q,k,v,scale=c['HeadDim']**-.5,mask=None)
            a=a.transpose(0,2,1,3).reshape(batch,length,c['HiddenSize'])
            x=x+self.linear(a,p+'attn_output')
            gate,up=self.ffn_projections(self.norm(x,p+'ffn_norm'),p)
            x=x+self.linear(llada_activation(gate,up),p+'ffn_down')
        return x,updated

    def sparse_hidden_body(self,x,positions,prior):
        from fastdlms.models.llada.sparse import scatter_positions
        c=self.cfg;length=x.shape[1];updated=[]
        def positioned(value):
            rows=value.transpose(2,1,0,3)
            rows=rope(rows,positions,c['RopeTheta'])
            return rows.transpose(2,1,0,3)
        for i in range(c['NumLayers']):
            p=f'blk.{i}.'
            q,k,v=self.attention_projections(self.norm(x,p+'attn_norm'),p)
            q=q.reshape(1,length,c['NumAttnHeads'],c['HeadDim']).transpose(0,2,1,3)
            k=k.reshape(1,length,c['NumKVHeads'],c['HeadDim']).transpose(0,2,1,3)
            v=v.reshape(1,length,c['NumKVHeads'],c['HeadDim']).transpose(0,2,1,3)
            q=positioned(q);k=positioned(k)
            k=scatter_positions(prior[i][0],k,positions,2);v=scatter_positions(prior[i][1],v,positions,2)
            updated.append((k,v))
            a=mx.fast.scaled_dot_product_attention(q,k,v,scale=c['HeadDim']**-.5,mask=None)
            a=a.transpose(0,2,1,3).reshape(1,length,c['HiddenSize'])
            x=x+self.linear(a,p+'attn_output')
            gate,up=self.ffn_projections(self.norm(x,p+'ffn_norm'),p)
            x=x+self.linear(llada_activation(gate,up),p+'ffn_down')
        return x,updated
