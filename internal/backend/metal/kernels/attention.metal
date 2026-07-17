#include <metal_stdlib>
using namespace metal;

struct AttentionParams {
    uint seq;
    uint qHeads;
    uint kvHeads;
    uint headDim;
};

// MAX_SEQ bounds the per-thread scores[] array below to a compile-time
// constant (MSL doesn't support dynamically-sized thread-local arrays).
// Originally set to 4096 to match LLaDA-8B's own max_sequence_length
// (config.json), but profiling found that value makes this specific
// kernel's FIRST-USE pipeline compilation take ~4.45s (vs ~7us for every
// other kernel in this package) — a huge, previously invisible one-time
// cost baked into every fresh Metal instance, apparently from the Metal
// compiler's register/stack allocation for a 16KB-per-thread array. 512 is
// well above this project's current test sequences (28-30 tokens) while
// keeping compile time reasonable; this is still a Phase 3 simplification,
// not a fundamental limit — materializing per-thread scores like this is
// exactly the "full S×S score matrix" problem docs/architecture.md flags
// as untenable at scale, and Phase 4's real fix is a proper online-softmax
// fused kernel that never materializes it (and has no MAX_SEQ ceiling at
// all).
constant uint MAX_SEQ = 512;

// One thread per (query position, query head) pair — matches
// internal/backend/cpuref.Attention's structure (GQA via integer head
// grouping, mask[i][j] gates visibility, softmax via max-subtraction).
kernel void attention_f32(device const float* q [[buffer(0)]],
                           device const float* k [[buffer(1)]],
                           device const float* v [[buffer(2)]],
                           device const float* mask [[buffer(3)]], // [seq*seq], 1.0=allowed 0.0=masked
                           device float* out [[buffer(4)]],
                           constant AttentionParams& params [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    uint seq = params.seq;
    uint qHeads = params.qHeads;
    uint kvHeads = params.kvHeads;
    uint headDim = params.headDim;
    uint group = qHeads / kvHeads;

    uint i = gid / qHeads;
    uint h = gid % qHeads;
    uint kvh = h / group;

    float scale = rsqrt(float(headDim));
    float scores[MAX_SEQ];

    uint qBase = (i * qHeads + h) * headDim;
    float maxScore = -INFINITY;
    for (uint j = 0; j < seq; j++) {
        if (mask[i * seq + j] == 0.0f) {
            scores[j] = -INFINITY;
            continue;
        }
        uint kBase = (j * kvHeads + kvh) * headDim;
        float dot = 0.0f;
        for (uint d = 0; d < headDim; d++) {
            dot += q[qBase + d] * k[kBase + d];
        }
        dot *= scale;
        scores[j] = dot;
        maxScore = max(maxScore, dot);
    }

    float sum = 0.0f;
    for (uint j = 0; j < seq; j++) {
        if (scores[j] == -INFINITY) {
            scores[j] = 0.0f;
            continue;
        }
        float e = exp(scores[j] - maxScore);
        scores[j] = e;
        sum += e;
    }

    uint oBase = (i * qHeads + h) * headDim;
    for (uint d = 0; d < headDim; d++) {
        float acc = 0.0f;
        for (uint j = 0; j < seq; j++) {
            if (scores[j] == 0.0f) continue;
            uint vBase = (j * kvHeads + kvh) * headDim;
            acc += scores[j] * v[vBase + d];
        }
        out[oBase + d] = acc / sum;
    }
}
