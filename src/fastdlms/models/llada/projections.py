#!/usr/bin/env python3
"""Concatenated QKV and gate/up projections for the declared numerical profiles."""

import mlx.core as mx
import numpy as np
from fastdlms.models.llada.base import Dream


class FusedDream(Dream):
    def __init__(self, layout, bits=6, mode='both', host_embedding=False, weight_source='checkpoint', gate_up_bits=None):
        if mode not in ('none', 'qkv', 'ffn', 'both'):
            raise ValueError('unknown projection mode')
        self.mode = mode
        self.splits = {}
        super().__init__(layout, mx.float16, bits, compile_ops=True, compile_body=True,
                         host_embedding=host_embedding, weight_source=weight_source, gate_up_bits=gate_up_bits)
        for i in range(self.cfg['NumLayers']):
            p = f'blk.{i}.'
            if mode in ('qkv', 'both'):
                self.join(p + 'attn_qkv', [p + 'attn_' + s for s in ('q', 'k', 'v')])
            if mode in ('ffn', 'both'):
                self.join(p + 'ffn_gate_up', [p + 'ffn_gate', p + 'ffn_up'])
        mx.clear_cache()

    def join(self, destination, names):
        values = [self.weights[n + '.weight'] for n in names]
        quantized = isinstance(values[0], (tuple, list))
        if any(isinstance(v, (tuple, list)) != quantized for v in values):
            raise ValueError('cannot concatenate different weight representations')
        sizes = [v[0].shape[0] if quantized else v.shape[0] for v in values]
        self.splits[destination] = np.cumsum(sizes).tolist()[:-1]
        if quantized:
            joined = tuple(mx.concatenate([v[j] for v in values], axis=0) for j in range(3))
        else:
            joined = mx.concatenate(values, axis=0)
        mx.eval(joined)
        self.weights[destination + '.weight'] = joined
        biases = [self.weights.get(n + '.bias') for n in names]
        if any(b is not None for b in biases):
            joined_bias = mx.concatenate([b if b is not None else mx.zeros((s,), dtype=self.dtype)
                                          for b, s in zip(biases, sizes)])
            mx.eval(joined_bias)
            self.weights[destination + '.bias'] = joined_bias
        for n in names:
            del self.weights[n + '.weight']
            self.weights.pop(n + '.bias', None)

    def attention_projections(self, x, prefix):
        if self.mode not in ('qkv', 'both'):
            return super().attention_projections(x, prefix)
        name = prefix + 'attn_qkv'
        return mx.split(self.linear(x, name), self.splits[name], axis=-1)

    def ffn_projections(self, x, prefix):
        if self.mode not in ('ffn', 'both'):
            return super().ffn_projections(x, prefix)
        name = prefix + 'ffn_gate_up'
        return mx.split(self.linear(x, name), self.splits[name], axis=-1)
