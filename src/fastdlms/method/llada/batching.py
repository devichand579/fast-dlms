"""Cooperative batching of compatible dense cached candidate-prefix bodies.

Queries, RNG, reveal policies and pruning remain per candidate. The grouped
matrix shapes can change FP16 rounding, so this is opt-in and requires real
answer parity/quality checks. Full/sparse anchors retain their existing path.
"""
from dataclasses import dataclass
import mlx.core as mx
import numpy as np
from fastdlms.models.llada.model import llada_activation as fused_swiglu


@dataclass
class DensePrefixRequest:
    model: object
    ids: list
    rows: list
    cache: list
    offset: int


def batched_hidden_body(model, x, prior, offset):
    c = model.cfg
    batch, length, _ = x.shape
    updated = []
    for i in range(c['NumLayers']):
        p = f'blk.{i}.'
        normed = model.norm(x, p+'attn_norm')
        q, k, v = model.attention_projections(normed, p)
        q = q.reshape(batch, length, c['NumAttnHeads'], c['HeadDim']).transpose(0, 2, 1, 3)
        k = k.reshape(batch, length, c['NumKVHeads'], c['HeadDim']).transpose(0, 2, 1, 3)
        v = v.reshape(batch, length, c['NumKVHeads'], c['HeadDim']).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q.astype(mx.float32), c['HeadDim'], traditional=False, base=c['RopeTheta'], scale=1., offset=offset).astype(q.dtype)
        k = mx.fast.rope(k.astype(mx.float32), c['HeadDim'], traditional=False, base=c['RopeTheta'], scale=1., offset=offset).astype(k.dtype)
        k = mx.slice_update(prior[i][0], k, offset.reshape(1), axes=(2,))
        v = mx.slice_update(prior[i][1], v, offset.reshape(1), axes=(2,))
        updated.append((k, v))
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=c['HeadDim']**-.5, mask=None)
        a = a.transpose(0, 2, 1, 3).reshape(batch, length, c['HiddenSize'])
        x = x + model.linear(a, p+'attn_output')
        normed = model.norm(x, p+'ffn_norm')
        gate, up = model.ffn_projections(normed, p)
        x = x + model.linear(fused_swiglu(gate, up), p+'ffn_down')
    return x, updated


class PrefixBatchEvaluator:
    def __init__(self, max_batch=2, defer_eval=False, deduplicate=False):
        if max_batch not in (2, 4, 8):
            raise ValueError('Candidate prefix batches must have size2,4 or8')
        self.max_batch = max_batch
        self.defer_eval = defer_eval
        self.deduplicate = deduplicate
        self.logical_requests = 0
        self.deduplicated_requests = 0
        self.model = None
        self.compiled = None
        self.batch_sizes = []

    def geometry(self, request):
        if not isinstance(request, DensePrefixRequest):
            raise ValueError('Only dense prefix requests may be grouped')
        m = request.model
        if (request.offset < 0 or not request.ids or not request.rows or
                min(request.rows) < 0 or max(request.rows) >= len(request.ids) or
                len(request.cache) != m.cfg['NumLayers']):
            raise ValueError('Invalid cached dense query geometry')
        geometry = []
        for pair in request.cache:
            if pair is None or len(pair) != 2:
                raise ValueError('Dense batching requires an initialized cache')
            k, v = pair
            if (k.ndim != 4 or k.shape != v.shape or k.shape[0] != 1 or
                    k.shape[2] < request.offset+len(request.ids) or k.dtype != v.dtype):
                raise ValueError('Invalid cached KV shape')
            geometry.append((tuple(k.shape), str(k.dtype)))
        return (id(m), request.offset, len(request.ids), tuple(geometry))

    def __call__(self, requests):
        self.logical_requests += len(requests)
        if not self.deduplicate:
            return self.evaluate_unique(requests)
        # Identity of every prior KV array is a deliberately conservative
        # equality certificate. Query rows may differ; the dense body does not.
        groups = {}
        for i, request in enumerate(requests):
            geometry = self.geometry(request)
            key = (geometry, tuple(request.ids), tuple(id(v) for pair in request.cache for v in pair))
            groups.setdefault(key, []).append(i)
        representatives, members = [], []
        for indices in groups.values():
            first = requests[indices[0]]
            if len(indices) == 1:
                representatives.append(first)
            else:
                rows = np.unique(np.concatenate([np.asarray(requests[i].rows) for i in indices])).tolist()
                representatives.append(DensePrefixRequest(first.model, first.ids, rows, list(first.cache), first.offset))
                self.deduplicated_requests += len(indices)-1
            members.append(indices)
        unique_values = self.evaluate_unique(representatives)
        result = [None]*len(requests)
        for representative, value, indices in zip(representatives, unique_values, members):
            if len(indices) == 1:
                result[indices[0]] = value
                continue
            for i in indices:
                request = requests[i]
                positions = np.searchsorted(representative.rows, request.rows)
                result[i] = value[:, mx.array(positions)]
                request.cache[:] = representative.cache
        return result

    def evaluate_unique(self, requests):
        groups = {}
        for i, request in enumerate(requests):
            groups.setdefault(self.geometry(request), []).append(i)
        result = [None]*len(requests)
        for indices in groups.values():
            for start in range(0, len(indices), self.max_batch):
                chunk = indices[start:start+self.max_batch]
                jobs = [requests[i] for i in chunk]
                model = jobs[0].model
                if len(chunk) == 1:
                    request = jobs[0]
                    result[chunk[0]] = model.forward_features(request.ids, request.rows,
                                                             request.cache, request.offset)
                    self.batch_sizes.append(1)
                    continue
                if self.model is None:
                    self.model = model
                    self.compiled = mx.compile(lambda x, prior, offset: batched_hidden_body(model, x, prior, offset))
                elif self.model is not model:
                    raise ValueError('Evaluator is scoped to one model')
                ids = np.asarray([r.ids for r in jobs], dtype=np.int32)
                if model.host_embedding is None:
                    inputs = model.weights['token_embd.weight'][mx.array(ids)]
                else:
                    dtype = np.float16 if model.dtype == mx.float16 else np.float32
                    inputs = mx.array(model.host_embedding[ids].astype(dtype))
                prior = [(mx.concatenate([r.cache[layer][0] for r in jobs], axis=0),
                          mx.concatenate([r.cache[layer][1] for r in jobs], axis=0))
                         for layer in range(model.cfg['NumLayers'])]
                x, updated = self.compiled(inputs, prior, mx.array(jobs[0].offset))
                features = []
                for b, request in enumerate(jobs):
                    features.append(model.norm(x[b:b+1, mx.array(request.rows)], 'output_norm'))
                    request.cache[:] = [(k[b:b+1], v[b:b+1]) for k, v in updated]
                if not self.defer_eval:
                    mx.eval(features, updated)
                for i, value in zip(chunk, features):
                    result[i] = value
                self.batch_sizes.append(len(chunk))
        return result

    def report(self):
        return dict(max_batch=self.max_batch, dense_logical_requests=self.logical_requests,
                    deferred_evaluation=self.defer_eval,
                    duplicate_body_reuse=self.deduplicate, deduplicated_requests=self.deduplicated_requests,
                    dense_body_dispatches=len(self.batch_sizes), batch_sizes=list(self.batch_sizes),
                    qualification='Dense selection-prefix requests only. Identical-input/identical-KV duplicates may share one body; all heads remain independent and paid. Full/sparse anchors retain their path. Batched shapes can change rounding.')
