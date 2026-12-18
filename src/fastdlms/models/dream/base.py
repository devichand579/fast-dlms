#!/usr/bin/env python3
"""Native-checkpoint transformer operations, bounded weight loading and token statistics."""
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import fastdlms.models.checkpoint as checkpoint_io

# The outer fastdlms.memory monitor enforces the process footprint budget.
# MLX's own memory limit is only an allocator guideline, not a hard cap.
if 'FASTDLMS_MLX_MEMORY_GIB' in os.environ:
    mx.set_memory_limit(int(float(os.environ['FASTDLMS_MLX_MEMORY_GIB']) * 1024**3))
    mx.set_cache_limit(int(float(os.environ.get('FASTDLMS_MLX_CACHE_MIB', '128')) * 1024**2))


@mx.compile
def fused_swiglu(gate, up):
    return gate * mx.sigmoid(gate) * up


def logit_statistics(logits):
    logits = logits.astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    probability = mx.exp(logp)
    return mx.argmax(logits, axis=-1), mx.max(probability, axis=-1), -mx.sum(probability * logp, axis=-1)


compiled_statistics = mx.compile(logit_statistics)


def confidence_statistics(logits):
    """Threshold decoding only needs the top token and its base probability."""
    logits = logits.astype(mx.float32)
    peak = mx.max(logits, axis=-1)
    confidence = mx.exp(peak - mx.logsumexp(logits, axis=-1))
    return mx.argmax(logits, axis=-1), confidence


compiled_confidence = mx.compile(confidence_statistics)


def commitment_proxies(confidence, entropy):
    """PDF's deterministic argmax proxies over the selected commitment set."""
    if len(confidence) == 0:
        return 0., 0.
    confidence = np.asarray(confidence, dtype=np.float64)
    entropy = np.asarray(entropy, dtype=np.float64)
    gated = confidence[entropy <= np.median(entropy)]
    prediction = float(-np.log(np.maximum(gated, np.finfo(np.float64).tiny)).sum())
    selection = max(0., float(np.sum(entropy) - np.max(entropy)))
    return prediction, selection


def proxy_selection(confidence, entropy, order, budget, floor, prediction_confidence=None):
    # Stochastic position ranking/floor use sampled-token probability, while
    # the paper's M proxy always uses base-model argmax confidence.
    prediction_confidence = confidence if prediction_confidence is None else prediction_confidence
    eligible = int(np.count_nonzero(confidence >= floor))
    count = 1
    size = 1
    while eligible:
        m, j = commitment_proxies(prediction_confidence[order[:size]], entropy[order[:size]])
        if (m + j) / size <= budget:
            count = size
        if size == eligible:
            break
        size = min(size * 2, eligible)
    return order[:count]


def load_tokenizer(directory):
    from transformers import Qwen2Tokenizer
    from tokenizers import Regex, pre_tokenizers
    vocab = json.loads((directory / 'vocab.json').read_text())
    added = json.loads((directory / 'added_tokens.json').read_text())
    vocab.update(added)
    merges = [tuple(line.split()) for line in (directory / 'merges.txt').read_text().splitlines()
              if line and not line.startswith('#')]
    tokenizer = Qwen2Tokenizer(vocab=vocab, merges=merges,
                               additional_special_tokens=list(added))
    # Pin the checkpoint's DreamTokenizer regex instead of inheriting the
    # installed Transformers version's constructor defaults. Transformers
    # 5.27.1 in the benchmark environment has a differently escaped pattern.
    # Source: Dream-org/Dream-v0-Instruct-7B/tokenization_dream.py.
    pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pattern), behavior='isolated'),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    return tokenizer


def load_checkpoint_tensor(tensor, dtype, bits, quantized):
    """Quantize original checkpoint values once, with bounded row staging."""
    target = np.float16 if dtype == mx.float16 else np.float32
    if len(tensor.shape) == 1:
        return mx.array(tensor[:].astype(target))
    n, k = tensor.shape
    rows = max(1, 16 * 1024**2 // (k * 4))
    parts = []
    for start in range(0, n, rows):
        dense = mx.array(tensor[start:start + rows].astype(target))
        value = mx.quantize(dense, group_size=32, bits=bits) if quantized else dense
        mx.eval(value)
        parts.append(value)
        del dense
    if quantized:
        result = tuple(mx.concatenate([p[i] for p in parts], axis=0) for i in range(3))
    else:
        result = mx.concatenate(parts, axis=0)
    mx.eval(result)
    return result


class Dream:
    def __init__(self, layout, dtype=mx.float32, bits=8, compile_ops=False, compile_body=False,
                 host_embedding=False, weight_source='checkpoint', gate_up_bits=None):
        self.cfg = layout['config']
        if self.cfg['HiddenSize'] >= 1024 and os.environ.get('FASTDLMS_MEMORY_GUARDED') != '1':
            raise RuntimeError('Run through fastdlms run with the physical-memory guard active')
        self.dtype = dtype
        self.bits = bits
        if gate_up_bits not in (None, 4, 6, 8):
            raise ValueError('FFN gate/up precision must be4,6,8 or the base precision')
        self.gate_up_bits = gate_up_bits
        self.compile_ops = compile_ops
        self.compile_body = compile_body
        self.weights = {}
        self.host_embedding = None
        self.weight_source = weight_source
        self.weight_source_info = {'source': weight_source, 'model': layout['model']}
        if weight_source == 'checkpoint':
            source = checkpoint_io.Checkpoint(Path(layout['model']).parent)
            for i, info in enumerate(layout['tensors']):
                tensor = source.tensor(info['name'])
                if tensor.shape != tuple(info['shape']):
                    raise ValueError(f"checkpoint shape mismatch for {info['name']}")
                if host_embedding and info['name'] == 'token_embd.weight':
                    self.host_embedding = tensor
                else:
                    self.weights[info['name']] = load_checkpoint_tensor(
                        tensor, dtype, self.quantization_bits(info['name']), info['type'] == 1000)
                if i % 50 == 0:
                    print(f"loaded {i + 1}/{len(layout['tensors'])} checkpoint tensors", flush=True)
            self.weight_source_info = source.manifest
        else:
            raise ValueError('Only native safetensors checkpoints are supported')
        mx.clear_cache()
        self.compiled_body = mx.compile(self.body)
        self.compiled_hidden_body = mx.compile(self.hidden_body)


    def quantization_bits(self, name):
        name = name.removesuffix('.weight')
        if self.gate_up_bits is not None and name.endswith(('.ffn_gate', '.ffn_up', '.ffn_gate_up')):
            return self.gate_up_bits
        return self.bits

    def linear(self, x, name):
        weight = self.weights[name + '.weight']
        if isinstance(weight, (tuple, list)):
            out = mx.quantized_matmul(x, weight[0], scales=weight[1], biases=weight[2], transpose=True,
                                      group_size=32, bits=self.quantization_bits(name))
        else:
            out = x @ weight.T
        bias = self.weights.get(name + '.bias')
        return out if bias is None else out + bias

    def norm(self, x, name):
        return mx.fast.rms_norm(x, self.weights[name + '.weight'], self.cfg['RMSNormEps'])

    def attention_projections(self, x, prefix):
        return [self.linear(x, prefix + 'attn_' + a) for a in ('q', 'k', 'v')]

    def ffn_projections(self, x, prefix):
        return self.linear(x, prefix + 'ffn_gate'), self.linear(x, prefix + 'ffn_up')

    def forward(self, ids, rows, caches=None, offset=0):
        return self.linear(self.forward_features(ids, rows, caches, offset), 'output')[0]

    def forward_features(self, ids, rows, caches=None, offset=0):
        """Normalized features permit memory-bounded vocabulary projection."""
        full = caches is None or caches[0] is None or (offset == 0 and len(ids) == caches[0][0].shape[2])
        if self.host_embedding is None:
            inputs = mx.array(ids)
            body_fn = self.compiled_body if self.compile_body else self.body
        else:
            target = np.float16 if self.dtype == mx.float16 else np.float32
            inputs = mx.array(self.host_embedding[np.asarray(ids, dtype=np.int32)].astype(target))[None]
            body_fn = self.compiled_hidden_body if self.compile_body else self.hidden_body
        x, updated = body_fn(inputs, None if full else caches, mx.array(offset))
        if caches is not None:
            caches[:] = updated
        return self.norm(x[:, mx.array(rows)], 'output_norm')

    def body(self, ids, prior_cache, offset):
        x = self.weights['token_embd.weight'][ids][None]
        return self.hidden_body(x, prior_cache, offset)

    def hidden_body(self, x, prior_cache, offset):
        c = self.cfg
        length = x.shape[1]
        updated = []
        for i in range(c['NumLayers']):
            p = f'blk.{i}.'
            normed = self.norm(x, p + 'attn_norm')
            q, k, v = self.attention_projections(normed, p)
            q = q.reshape(1, length, c['NumAttnHeads'], c['HeadDim']).transpose(0, 2, 1, 3)
            k = k.reshape(1, length, c['NumKVHeads'], c['HeadDim']).transpose(0, 2, 1, 3)
            v = v.reshape(1, length, c['NumKVHeads'], c['HeadDim']).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, c['HeadDim'], traditional=False, base=c['RopeTheta'], scale=1., offset=offset)
            k = mx.fast.rope(k, c['HeadDim'], traditional=False, base=c['RopeTheta'], scale=1., offset=offset)
            if prior_cache is not None:
                k = mx.slice_update(prior_cache[i][0], k, offset.reshape(1), axes=(2,))
                v = mx.slice_update(prior_cache[i][1], v, offset.reshape(1), axes=(2,))
            updated.append((k, v))
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=c['HeadDim'] ** -0.5, mask=None)
            attn = attn.transpose(0, 2, 1, 3).reshape(1, length, c['HiddenSize'])
            x = x + self.linear(attn, p + 'attn_output')
            normed = self.norm(x, p + 'ffn_norm')
            gate, up = self.ffn_projections(normed, p)
            activated = fused_swiglu(gate, up) if self.compile_ops else gate * mx.sigmoid(gate) * up
            x = x + self.linear(activated, p + 'ffn_down')
        return x, updated


def finish(ids, started, steps, full, cached, trace):
    mx.synchronize()
    seconds = time.perf_counter() - started
    for i, token in enumerate(ids):
        if token in (151643, 151645):
            ids = ids[:i]
            break
    if 151666 in ids:
        raise RuntimeError('unresolved mask in visible output')
    return {'generated_ids': ids, 'output_tokens': len(ids), 'steps_taken': steps,
            'full_passes': full, 'cached_passes': cached, 'seconds': seconds,
            'tok_per_sec': len(ids) / seconds, 'step_trace': trace}
