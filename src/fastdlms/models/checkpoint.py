"""Read-only, row-bounded safetensors access for the local Dream checkpoint.

No remote code or model framework is loaded. BF16 values are decoded by their
IEEE bit representation on CPU. The caller chooses its execution/quantization
dtype; reading a tensor does not imply preserving full BF16 inference quality.
"""
import hashlib
import json
from pathlib import Path
import re
import numpy as np


def checkpoint_name(name):
    special = {'token_embd.weight': 'model.embed_tokens.weight',
               'output.weight': 'lm_head.weight', 'output_norm.weight': 'model.norm.weight'}
    if name in special:
        return special[name]
    match = re.fullmatch(r'blk\.(\d+)\.([a-z_]+)\.(weight|bias)', name)
    fields = {'attn_norm': 'input_layernorm', 'ffn_norm': 'post_attention_layernorm',
              'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj',
              'attn_v': 'self_attn.v_proj', 'attn_output': 'self_attn.o_proj',
              'ffn_gate': 'mlp.gate_proj', 'ffn_up': 'mlp.up_proj', 'ffn_down': 'mlp.down_proj'}
    if match is None or match[2] not in fields:
        raise ValueError(f'unknown Dream tensor mapping: {name}')
    return f'model.layers.{match[1]}.{fields[match[2]]}.{match[3]}'


class MappedTensor:
    def __init__(self, path, header_size, entry):
        self.shape = tuple(entry['shape'])
        self.dtype = entry['dtype']
        types = {'BF16': '<u2', 'F16': '<f2', 'F32': '<f4'}
        if self.dtype not in types:
            raise ValueError(f'unsupported checkpoint dtype: {self.dtype}')
        dtype = np.dtype(types[self.dtype])
        start, end = entry['data_offsets']
        if start < 0 or end - start != int(np.prod(self.shape)) * dtype.itemsize:
            raise ValueError('tensor offsets do not match its dtype/shape')
        if 8 + header_size + end > path.stat().st_size:
            raise ValueError('truncated checkpoint tensor')
        self.raw = np.memmap(path, mode='r', dtype=dtype, shape=self.shape, offset=8 + header_size + start)

    @property
    def flags(self):
        return self.raw.flags

    def __getitem__(self, key):
        raw = self.raw[key]
        if self.dtype == 'BF16':
            return (raw.astype('<u4') << 16).view('<f4')
        return np.asarray(raw).astype(np.float32, copy=False)


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root).resolve()
        index_bytes = (self.root / 'model.safetensors.index.json').read_bytes()
        self.index = json.loads(index_bytes)['weight_map']
        self.headers = {}
        self.manifest = {'index_sha256': hashlib.sha256(index_bytes).hexdigest(),
                         'root': str(self.root), 'files': {},
                         'qualification': 'Shard sizes and mtimes recorded; these are not shard content hashes.'}

    def tensor(self, name):
        key = checkpoint_name(name)
        filename = self.index[key]
        path = (self.root / filename).resolve()
        if path.parent != self.root:
            raise ValueError('checkpoint shard must be inside the checkpoint directory')
        if filename not in self.headers:
            with path.open('rb') as stream:
                size = int.from_bytes(stream.read(8), 'little')
                if not 0 < size <= 16 * 1024**2:
                    raise ValueError('invalid safetensors header size')
                header_bytes = stream.read(size)
                self.headers[filename] = (size, json.loads(header_bytes))
            stat = path.stat()
            self.manifest['files'][filename] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                                    header_sha256=hashlib.sha256(header_bytes).hexdigest())
        size, header = self.headers[filename]
        return MappedTensor(path, size, header[key])
