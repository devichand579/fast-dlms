#include <metal_stdlib>
using namespace metal;

struct LogitStatsParams {
    uint vocab;
};

struct LogitStatOut {
    uint argmax;
    float p1;      // softmax prob of argmax
    float p2;      // softmax prob of runner-up
    float entropy; // -sum p log p
};

// Per-row softmax statistics for the sampler (EB + Confidence remasking):
// one 256-thread threadgroup per requested row computes argmax, top-2
// probabilities and entropy in two strided passes with the standard
// max-subtraction stabilization — replacing the sampler's Go-side scans
// (~126K math.Exp calls per masked position, ~30-60ms/step single-core).
// The CPU reads back 16 bytes per row instead of the raw logits.
kernel void logit_stats_f32(device const float* logits [[buffer(0)]],
                             device const int* rows [[buffer(1)]],
                             device LogitStatOut* out [[buffer(2)]],
                             constant LogitStatsParams& params [[buffer(3)]],
                             uint2 tid [[thread_position_in_threadgroup]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint simdLane [[thread_index_in_simdgroup]],
                             uint simdId [[simdgroup_index_in_threadgroup]]) {
    const uint V = params.vocab;
    const uint lid = tid.x;
    device const float* row = logits + uint(rows[tgid.x]) * V;

    // Phase 1: strided top-2 + argmax per thread, then a linear merge by
    // thread 0 (256 entries; top-2 merges don't reduce associatively in a
    // simple simd_max, and 256 iterations is trivial next to the scans).
    float m1 = -INFINITY, m2 = -INFINITY;
    uint a1 = 0;
    for (uint i = lid; i < V; i += 256) {
        float v = row[i];
        if (v > m1) {
            m2 = m1;
            m1 = v;
            a1 = i;
        } else if (v > m2) {
            m2 = v;
        }
    }
    threadgroup float tm1[256];
    threadgroup float tm2[256];
    threadgroup uint ta[256];
    tm1[lid] = m1;
    tm2[lid] = m2;
    ta[lid] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float gMax;
    threadgroup float gMax2;
    threadgroup uint gArg;
    if (lid == 0) {
        float b1 = -INFINITY, b2 = -INFINITY;
        uint ba = 0;
        for (uint i = 0; i < 256; i++) {
            // Tie-break toward the LOWEST index (matching Go's first-
            // occurrence scan) so generation stays deterministic and
            // comparable across backends even on exactly-tied logits.
            if (tm1[i] > b1 || (tm1[i] == b1 && ta[i] < ba)) {
                b2 = max(b1, tm2[i]);
                b1 = tm1[i];
                ba = ta[i];
            } else {
                // tm2[i] <= tm1[i] <= b1, so tm1[i] alone is the b2
                // candidate from this thread.
                b2 = max(b2, tm1[i]);
            }
        }
        gMax = b1;
        gMax2 = b2;
        gArg = ba;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: S = sum exp(l-m), T = sum exp(l-m)*(l-m).
    const float m = gMax;
    float S = 0.0f, T = 0.0f;
    for (uint i = lid; i < V; i += 256) {
        float d = row[i] - m;
        float e = exp(d);
        S += e;
        T += e * d;
    }
    S = simd_sum(S);
    T = simd_sum(T);
    threadgroup float ss[8];
    threadgroup float ts[8];
    if (simdLane == 0) {
        ss[simdId] = S;
        ts[simdId] = T;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0) {
        float St = 0.0f, Tt = 0.0f;
        for (uint i = 0; i < 8; i++) {
            St += ss[i];
            Tt += ts[i];
        }
        device LogitStatOut* o = &out[tgid.x];
        o->argmax = gArg;
        o->p1 = 1.0f / St;
        o->p2 = exp(gMax2 - m) / St;
        o->entropy = log(St) - Tt / St;
    }
}
