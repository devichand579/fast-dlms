#!/usr/bin/env python3
"""Dense and sparse features with frozen prefix KV and absolute positions."""

import mlx.core as mx
import numpy as np
from fastdlms.models.llada.base import fused_swiglu
from fastdlms.models.llada.projections import FusedDream
from fastdlms.models.llada.sparse import scatter_positions


def position_rope(x, positions, theta):
    # Treat each selected sequence position as a one-token batch item. MLX's
    # vector offset supplies its absolute position without constructing a
    # full-canvas query tensor. This uses the same fast RoPE kernel arithmetic.
    rows = x.transpose(2, 1, 0, 3)
    rows = mx.fast.rope(rows, x.shape[-1], traditional=False, base=theta,
                        scale=1., offset=positions)
    return rows.transpose(2, 1, 0, 3)


class WindowDream(FusedDream):
    def __init__(self, layout, bits=6, mode='both', host_embedding=False, weight_source='checkpoint', gate_up_bits=None):
        super().__init__(layout, bits, mode, host_embedding=host_embedding, weight_source=weight_source,
                         gate_up_bits=gate_up_bits)
        self.compiled_sparse = mx.compile(self.sparse_body)
        self.compiled_sparse_hidden = mx.compile(self.sparse_hidden_body)

    def sparse_body(self, ids, positions, prior):
        x = self.weights['token_embd.weight'][ids][None]
        return self.sparse_hidden_body(x, positions, prior)

    def sparse_hidden_body(self, x, positions, prior):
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
            q = position_rope(q, positions, c['RopeTheta'])
            k = position_rope(k, positions, c['RopeTheta'])
            k = scatter_positions(prior[i][0], k, positions, 2)
            v = scatter_positions(prior[i][1], v, positions, 2)
            updated.append((k, v))
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=c['HeadDim'] ** -.5, mask=None)
            attn = attn.transpose(0, 2, 1, 3).reshape(1, length, c['HiddenSize'])
            x = x + self.linear(attn, p + 'attn_output')
            normed = self.norm(x, p + 'ffn_norm')
            gate, up = self.ffn_projections(normed, p)
            x = x + self.linear(fused_swiglu(gate, up), p + 'ffn_down')
        return x, updated

    def forward_window(self, ids, queries, active, cache, full):
        features = self.forward_window_features(ids, queries, active, cache, full)
        return self.linear(features, 'output')[0]

    def forward_window_features(self, ids, queries, active, cache, full):
        if full:
            return self.forward_features(ids, queries, cache)
        active = np.asarray(active, dtype=np.int32)
        rows = np.searchsorted(active, queries)
        if np.any(rows >= len(active)) or not np.array_equal(active[rows], queries):
            raise ValueError('every prediction query must be recomputed')
        selected_ids = np.asarray(ids, dtype=np.int32)[active]
        if self.host_embedding is None:
            x, updated = self.compiled_sparse(mx.array(selected_ids), mx.array(active), cache)
        else:
            inputs = mx.array(self.host_embedding[selected_ids].astype(np.float16))[None]
            x, updated = self.compiled_sparse_hidden(inputs, mx.array(active), cache)
        cache[:] = updated
        return self.norm(x[:, mx.array(rows)], 'output_norm')


def recent_positions(history, keep, last_full):
    """Commit-step ties are retained, so the result can exceed the budget."""
    valid = np.flatnonzero(history >= last_full)
    if not keep or not valid.size:
        return np.array([], dtype=np.int32)
    cutoff = np.sort(history[valid])[-min(keep, len(valid))]
    return valid[history[valid] >= cutoff]
