"""Position-keyed categorical target sampling for reproducible resume checks.

One independent uniform per output position, using a domain-separated SHA256
counter stream, then inverse CDF over the temperature-scaled FP32 softmax.
The same uniforms are used for AR and verification regardless of batch width.
This is independent of stochastic diffusion proposal keys. Finite precision
batch-shape differences in model logits can still change real-model outputs.
"""
import hashlib
import math
import struct
import mlx.core as mx


def uniforms(seed,start,count):
    if type(seed) is not int or not 0<=seed<2**64 or type(start) is not int or start<0 or count<1:
        raise ValueError('Unsigned64 seed, nonnegative position, and positive count required')
    return [((int.from_bytes(hashlib.sha256(b'fastdlms-target-v1'+struct.pack('<QQ',seed,i)).digest()[:8],'little')>>11)+.5)/2**53
            for i in range(start,start+count)]


@mx.compile
def _categorical(logits,temperature,u):
    p=mx.softmax(logits.astype(mx.float32)/temperature,axis=-1)
    cdf=mx.cumsum(p,axis=-1)
    # Renormalize the numerical CDF endpoint and bound rounding at u~=1.
    cdf=cdf/cdf[:,-1:]
    return mx.minimum(mx.sum(cdf<u[:,None],axis=-1),logits.shape[-1]-1)


def target_tokens(logits,temperature,seed,start):
    if not math.isfinite(temperature) or temperature<0:raise ValueError('Finite nonnegative target temperature required')
    if logits.ndim!=2 or logits.shape[0]<1:raise ValueError('Nonempty rows x vocabulary logits required')
    if temperature==0:return mx.argmax(logits,axis=-1)
    return _categorical(logits,mx.array(temperature,mx.float32),mx.array(uniforms(seed,start,logits.shape[0]),mx.float32))
