"""Dumps golden-reference logits and per-layer hidden states from the real
GSAI-ML/LLaDA-8B-Instruct checkpoint, for validating internal/backend/cpuref
and internal/model against the actual reference implementation (see
docs/architecture.md Phase 1 gate).

Loads the checkpoint in bf16 with accelerate's disk-offloaded device_map,
since the ~16GB of bf16 weights don't comfortably fit in this machine's 16GB
unified memory alongside the OS and activations. This means the forward
pass streams part of the model from disk and is slow (expect low-single-
-digit minutes, not seconds) -- it only needs to run once.

Confirmed from GSAI-ML/LLaDA-8B-Instruct's modeling_llada.py (fetched
2026-07-14): attention is unconditionally non-causal (`is_causal=False` is
hardcoded in every scaled-dot-product-attention call, with the comment
"Modify: MDM set causal to False", and the model's forward() asserts
`past_key_values is None and not use_cache` with the message "The kvcache
is not suppotred for MDM"). This independently confirms
internal/model/attention_mask.go's FullBidirectional is the right mask, and
that any KV-cache reuse (docs/architecture.md Phase 5) is a genuine
approximation the reference authors themselves don't support, not merely an
unverified assumption.

Usage: .venv/bin/python tools/goldenref/dump_logits.py [llada|dream]
(defaults to llada)
Output: testdata/golden/<prefix><id>.json (shapes + metadata) and
        testdata/golden/<prefix><id>.bin (flat float32: each hidden_states
        layer, then final logits, in that order, each row-major
        [seq, hidden] or [seq, vocab] -- see the sidecar json's "tensors"
        list for exact byte offsets). prefix is "" for llada (unchanged,
        existing golden files), "dream_" for dream.

Dream support (2026-07-16): Dream-org/Dream-v0-Instruct-7B, confirmed via
its real generation_utils.py to also assert no KV-cache use during
diffusion generation (same FullBidirectional mask as LLaDA is correct) and
to apply a one-position logit shift in its _sample loop
(`logits = torch.cat([logits[:,:1], logits[:,:-1]], dim=1)`) BEFORE
sampling -- deliberately NOT applied here, so this dump stays comparable to
Forward()'s raw (unshifted) output; internal/sampler applies the shift
itself when consuming raw logits (see internal/sampler/shift.go).
"""

import json
import pathlib
import sys
import time

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

# model_class picks the right HF auto-loader entry point per repo's own
# config.json auto_map -- confirmed by fetching both real config.json files:
# LLaDA registers BOTH AutoModelForCausalLM and AutoModel (same class), but
# Dream-org/Dream-v0-Instruct-7B's auto_map only has "AutoModel":
# "modeling_dream.DreamModel" -- AutoModelForCausalLM.from_pretrained raises
# "Unrecognized configuration class" for it, even with trust_remote_code=True.
# DreamModel's own forward() still returns .logits (confirmed in
# generation_utils.py's _sample loop), so AutoModel is the correct loader,
# not a lesser fallback.
MODELS = {
    "llada": {"repo": "GSAI-ML/LLaDA-8B-Instruct", "prefix": "", "prompts": "prompts.json", "model_class": "AutoModelForCausalLM"},
    "dream": {"repo": "Dream-org/Dream-v0-Instruct-7B", "prefix": "dream_", "prompts": "prompts_dream.json", "model_class": "AutoModel"},
}
MODEL_CLASSES = {"AutoModelForCausalLM": AutoModelForCausalLM, "AutoModel": AutoModel}

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "testdata" / "golden"
OFFLOAD_DIR = ROOT / ".hf_offload"
TOOLS_DIR = pathlib.Path(__file__).resolve().parent


def load_model(repo, model_class_name):
    print(f"loading tokenizer from {repo} ...")
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)

    print(f"loading model from {repo} (bf16, disk-offloaded, this is slow) ...")
    OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model_cls = MODEL_CLASSES[model_class_name]
    model = model_cls.from_pretrained(
        repo,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={"cpu": "9GiB"},
        offload_folder=str(OFFLOAD_DIR),
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"model loaded in {time.time() - t0:.1f}s")
    return tok, model


def dump_one(tok, model, spec, prefix):
    prompt, gen_len, id_ = spec["prompt"], spec["gen_len"], spec["id"]
    out_id = prefix + id_
    mask_id = model.config.mask_token_id

    if hasattr(tok, "apply_chat_template") and tok.chat_template is not None:
        prompt_ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
        )
    else:
        prompt_ids = tok.encode(prompt)

    input_ids = prompt_ids + [mask_id] * gen_len
    input_tensor = torch.tensor([input_ids], dtype=torch.long)

    print(f"[{out_id}] prompt={prompt!r} tokens={len(prompt_ids)} + {gen_len} mask -> seq_len={len(input_ids)}")
    t0 = time.time()
    with torch.no_grad():
        out = model(input_ids=input_tensor, output_hidden_states=True, return_dict=True)
    print(f"[{out_id}] forward pass took {time.time() - t0:.1f}s")

    logits = out.logits[0].float()  # [seq, vocab] -- raw, unshifted (see module docstring)
    hidden_states = [h[0].float() for h in out.hidden_states]  # each [seq, hidden]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = OUT_DIR / f"{out_id}.bin"
    meta = {
        "id": out_id,
        "prompt": prompt,
        "input_ids": input_ids,
        "mask_token_id": mask_id,
        "num_prompt_tokens": len(prompt_ids),
        "gen_len": gen_len,
        "seq_len": len(input_ids),
        "hidden_size": hidden_states[0].shape[-1],
        "vocab_size": logits.shape[-1],
        "num_hidden_state_layers": len(hidden_states),  # embeddings + one per block
        "tensors": [],
    }

    with open(bin_path, "wb") as f:
        offset = 0
        for i, hs in enumerate(hidden_states):
            data = hs.numpy().astype("float32").tobytes()
            f.write(data)
            meta["tensors"].append(
                {"name": f"hidden_states.{i}", "shape": list(hs.shape), "byte_offset": offset, "byte_len": len(data)}
            )
            offset += len(data)
        data = logits.numpy().astype("float32").tobytes()
        f.write(data)
        meta["tensors"].append({"name": "logits", "shape": list(logits.shape), "byte_offset": offset, "byte_len": len(data)})
        offset += len(data)

    with open(OUT_DIR / f"{out_id}.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[{out_id}] wrote {bin_path} ({offset} bytes) and sidecar json")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "llada"
    if which not in MODELS:
        print(f"usage: dump_logits.py [{'|'.join(MODELS)}]", file=sys.stderr)
        sys.exit(2)
    cfg = MODELS[which]

    prompts_path = TOOLS_DIR / cfg["prompts"]
    prompts = json.loads(prompts_path.read_text())
    tok, model = load_model(cfg["repo"], cfg["model_class"])
    for spec in prompts:
        dump_one(tok, model, spec, cfg["prefix"])
    print("done")


if __name__ == "__main__":
    main()
