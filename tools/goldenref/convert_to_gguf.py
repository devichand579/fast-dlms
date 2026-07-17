"""Converts the locally-cached GSAI-ML/LLaDA-8B-Instruct bf16 safetensors
checkpoint into an F32 GGUF file that internal/gguf + internal/model can
load directly, with zero new Go code needed -- this is what lets us
actually compare our Go Forward() output against the golden-reference dumps
in testdata/golden/ (docs/architecture.md Phase 1 gate). No new network
download: only reads the safetensors shards tools/goldenref/dump_logits.py
already downloaded.

Streams tensor-by-tensor (safetensors' safe_open is mmap-backed and lazy —
get_tensor() only materializes the one tensor requested) since this machine
has 16GB RAM and a full-precision 8B model is ~32GB; loading everything at
once isn't an option. Uses framework="pt" rather than numpy because plain
numpy has no native bfloat16 dtype; torch does.

Tensor name mapping verified 2026-07-14 against modeling_llada.py:
LLaDALlamaBlock.forward computes down_proj(SiLU(ff_proj(x)) * up_proj(x)),
confirming FFNGate=ff_proj, FFNUp=up_proj, FFNDown=ff_out exactly as
internal/model/transformer.go assumes.

Usage: .venv/bin/python tools/goldenref/convert_to_gguf.py <output.gguf> [--dry-run]
"""

import json
import struct
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

REPO = "GSAI-ML/LLaDA-8B-Instruct"

FIELD_MAP = {
    "attn_norm": "attn_norm",
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "attn_out": "attn_output",
    "ff_norm": "ffn_norm",
    "ff_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "ff_out": "ffn_down",
}


def gguf_name(hf_name: str) -> str:
    if hf_name == "model.transformer.wte.weight":
        return "token_embd.weight"
    if hf_name == "model.transformer.ln_f.weight":
        return "output_norm.weight"
    if hf_name == "model.transformer.ff_out.weight":
        return "output.weight"
    parts = hf_name.split(".")
    assert parts[0] == "model" and parts[1] == "transformer" and parts[2] == "blocks", hf_name
    n, field = parts[3], parts[4]
    return f"blk.{n}.{FIELD_MAP[field]}.weight"


GGUF_MAGIC = 0x46554747
TYPE_F32 = 0
VALUE_UINT32 = 4
VALUE_FLOAT32 = 6
ALIGNMENT = 32


def write_str(f, s: str):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def write_kv_uint32(f, key, value):
    write_str(f, key)
    f.write(struct.pack("<I", VALUE_UINT32))
    f.write(struct.pack("<I", value))


def write_kv_float32(f, key, value):
    write_str(f, key)
    f.write(struct.pack("<I", VALUE_FLOAT32))
    f.write(struct.pack("<f", value))


def collect_tensor_infos(snapshot_dir: Path):
    index = json.loads((snapshot_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]

    shard_files = sorted(set(weight_map.values()))
    shapes = {}
    for shard in shard_files:
        with safe_open(snapshot_dir / shard, framework="pt") as f:
            for name in f.keys():
                shapes[name] = tuple(f.get_slice(name).get_shape())

    hf_names = sorted(shapes.keys(), key=gguf_name)
    tensor_infos = []
    offset = 0
    for hf_name in hf_names:
        shape = shapes[hf_name]
        n_elements = 1
        for d in shape:
            n_elements *= d
        byte_len = n_elements * 4
        tensor_infos.append({"gguf_name": gguf_name(hf_name), "hf_name": hf_name, "shape": shape, "offset": offset, "byte_len": byte_len})
        offset += byte_len
        if rem := offset % ALIGNMENT:
            offset += ALIGNMENT - rem

    return tensor_infos, weight_map, offset


def main():
    if len(sys.argv) < 2:
        print("usage: convert_to_gguf.py <output.gguf> [--dry-run]", file=sys.stderr)
        sys.exit(2)
    out_path = Path(sys.argv[1])
    dry_run = "--dry-run" in sys.argv

    snapshot_dir = Path(snapshot_download(REPO, local_files_only=True))
    tensor_infos, weight_map, total_bytes = collect_tensor_infos(snapshot_dir)

    print(f"{len(tensor_infos)} tensors, {total_bytes / 1e9:.2f} GB of F32 tensor data")
    print("sample mappings:")
    for t in tensor_infos[:3] + tensor_infos[-3:]:
        print(f"  {t['hf_name']} -> {t['gguf_name']} shape={t['shape']}")

    expected_layer_tensors = 32 * 9  # 9 per-block tensors x 32 layers
    expected_total = expected_layer_tensors + 3  # + wte, ln_f, ff_out
    if len(tensor_infos) != expected_total:
        print(f"WARNING: expected {expected_total} tensors, got {len(tensor_infos)}", file=sys.stderr)

    if dry_run:
        print("dry run, not writing")
        return

    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", GGUF_MAGIC))
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", len(tensor_infos)))

        kv = [
            ("llama.embedding_length", write_kv_uint32, 4096),
            ("llama.block_count", write_kv_uint32, 32),
            ("llama.attention.head_count", write_kv_uint32, 32),
            ("llama.attention.head_count_kv", write_kv_uint32, 32),
            ("llama.feed_forward_length", write_kv_uint32, 12288),
            ("llama.context_length", write_kv_uint32, 4096),
            ("llama.rope.freq_base", write_kv_float32, 500000.0),
            ("llama.attention.layer_norm_rms_epsilon", write_kv_float32, 1e-5),
            ("llama.vocab_size", write_kv_uint32, 126464),
            ("general.alignment", write_kv_uint32, ALIGNMENT),
        ]
        f.write(struct.pack("<Q", len(kv)))
        for key, writer, value in kv:
            writer(f, key, value)

        for t in tensor_infos:
            write_str(f, t["gguf_name"])
            f.write(struct.pack("<I", len(t["shape"])))
            for d in t["shape"]:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<I", TYPE_F32))
            f.write(struct.pack("<Q", t["offset"]))

        pos = f.tell()
        if rem := pos % ALIGNMENT:
            f.write(b"\x00" * (ALIGNMENT - rem))
        data_start = f.tell()

        shard_handles = {}
        for i, t in enumerate(tensor_infos):
            assert f.tell() - data_start == t["offset"], (t["gguf_name"], f.tell() - data_start, t["offset"])
            shard = weight_map[t["hf_name"]]
            if shard not in shard_handles:
                shard_handles[shard] = safe_open(snapshot_dir / shard, framework="pt")
            arr = shard_handles[shard].get_tensor(t["hf_name"]).float().numpy()
            f.write(arr.tobytes())
            pos = f.tell()
            if rem := (pos - data_start) % ALIGNMENT:
                f.write(b"\x00" * (ALIGNMENT - rem))
            if (i + 1) % 40 == 0 or i + 1 == len(tensor_infos):
                print(f"  {i + 1}/{len(tensor_infos)} tensors written")

    print(f"wrote {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
