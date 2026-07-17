"""Pure-PyTorch reference for the tiny synthetic transformer used by
internal/model/model_test.go's TestForwardEndToEndSmoke.

This does NOT touch a real LLaDA/Dream checkpoint (see docs/architecture.md
Phase 1 for why: LLaDA-8B doesn't comfortably fit this machine's 16GB
unified memory in fp32 or bf16). Instead it independently reimplements the
exact same tiny config (hidden=4, heads=2, headDim=2, kvHeads=2, ffn=6,
vocab=5, 1 layer) with the same deterministic weight-generation formula the
Go test uses, and prints the resulting logits.

The Go implementation and this script agree on the operation formulas by
construction (both were written from the same understanding of the HF
rotate_half RoPE convention and GQA head-grouping) — so a match here
verifies arithmetic/wiring correctness (tensor layout, head grouping, layer
ordering, matmul convention), not that the chosen conventions themselves
match LLaDA's true reference code. That stronger check still requires the
real checkpoint.

No third-party deps beyond torch (already installed).
"""

import math

import torch


def gen(n: int, scale: float) -> torch.Tensor:
    return torch.tensor([scale * (i + 1) for i in range(n)], dtype=torch.float32)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    mean_sq = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(mean_sq + eps) * weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [seq, heads, headDim]
    head_dim = x.shape[-1]
    half = head_dim // 2
    freqs = theta ** (-2.0 * torch.arange(half, dtype=torch.float32) / head_dim)
    angles = positions.float().unsqueeze(-1) * freqs.unsqueeze(0)  # [seq, half]
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).unsqueeze(1)  # [seq, 1, headDim]
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).unsqueeze(1)
    return x * cos + rotate_half(x) * sin


def attention(q, k, v, q_heads, kv_heads, head_dim):
    # q: [seq, qHeads*headDim] -> [seq, qHeads, headDim]; k,v similarly with kvHeads.
    seq = q.shape[0]
    q = q.view(seq, q_heads, head_dim)
    k = k.view(seq, kv_heads, head_dim)
    v = v.view(seq, kv_heads, head_dim)

    group = q_heads // kv_heads
    k_rep = k.repeat_interleave(group, dim=1)  # [seq, qHeads, headDim]
    v_rep = v.repeat_interleave(group, dim=1)

    scale = 1.0 / math.sqrt(head_dim)
    # scores: [qHeads, seq, seq]
    scores = torch.einsum("iqd,jqd->qij", q, k_rep) * scale
    weights = torch.softmax(scores, dim=-1)
    out = torch.einsum("qij,jqd->iqd", weights, v_rep)  # [seq, qHeads, headDim]
    return out.reshape(seq, q_heads * head_dim)


def main():
    hidden, heads, head_dim, kv_heads, ffn, vocab = 4, 2, 2, 2, 6, 5
    eps = 1e-5

    token_embd = gen(vocab * hidden, 0.01).view(vocab, hidden)
    output_norm_w = gen(hidden, 0.1)
    attn_norm_w = gen(hidden, 0.1)
    attn_q_w = gen(heads * head_dim * hidden, 0.02).view(heads * head_dim, hidden)
    attn_k_w = gen(kv_heads * head_dim * hidden, 0.02).view(kv_heads * head_dim, hidden)
    attn_v_w = gen(kv_heads * head_dim * hidden, 0.02).view(kv_heads * head_dim, hidden)
    attn_out_w = gen(hidden * heads * head_dim, 0.02).view(hidden, heads * head_dim)
    ffn_norm_w = gen(hidden, 0.1)
    ffn_gate_w = gen(ffn * hidden, 0.02).view(ffn, hidden)
    ffn_up_w = gen(ffn * hidden, 0.02).view(ffn, hidden)
    ffn_down_w = gen(hidden * ffn, 0.02).view(hidden, ffn)
    # output.weight omitted -> tied to token_embd, matching the Go test.
    output_w = token_embd

    token_ids = torch.tensor([0, 2, 4])
    positions = torch.tensor([0, 1, 2])

    x = token_embd[token_ids]  # [seq, hidden]

    normed = rms_norm(x, attn_norm_w, eps)
    q = normed @ attn_q_w.T
    k = normed @ attn_k_w.T
    v = normed @ attn_v_w.T

    q = apply_rope(q.view(-1, heads, head_dim), positions, 10000.0).reshape(-1, heads * head_dim)
    k = apply_rope(k.view(-1, kv_heads, head_dim), positions, 10000.0).reshape(-1, kv_heads * head_dim)

    attn_out = attention(q, k, v, heads, kv_heads, head_dim)
    attn_out = attn_out @ attn_out_w.T
    x = x + attn_out

    normed2 = rms_norm(x, ffn_norm_w, eps)
    gate = torch.nn.functional.silu(normed2 @ ffn_gate_w.T)
    up = normed2 @ ffn_up_w.T
    gated = gate * up
    down = gated @ ffn_down_w.T
    x = x + down

    x = rms_norm(x, output_norm_w, eps)
    logits = x @ output_w.T

    torch.set_printoptions(precision=8, sci_mode=False)
    print("logits:")
    print(logits)
    print()
    print("flat (row-major, for pasting into Go test):")
    print(", ".join(f"{v:.8f}" for v in logits.flatten().tolist()))


if __name__ == "__main__":
    main()
