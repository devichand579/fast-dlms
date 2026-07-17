#include <metal_stdlib>
using namespace metal;

struct AttentionSimdParams {
    uint seq;
    uint qHeads;
    uint kvHeads;
    uint headDim; // must be 128 (asserted Go-side; both LLaDA and Dream use 128)
};

// One SIMDGROUP per (query position, head) — replaces attention_f32's one
// THREAD per pair (which launched only seq*heads ~= 1.2K threads, each
// walking ~9K scalar ops). Phase 1: lanes own key positions (<=2 each for
// seq<=64), dot products as 32 float4 FMAs, softmax entirely in registers
// via simd_max/simd_sum. Phase 2: lanes switch to owning 4 output dims
// each (128/32), with simd_shuffle broadcasting each key's probability.
// No threadgroup memory, no barriers.
//
// Requires headDim == 128 and seq <= 512 (ATT_SLOTS keys per lane); the
// Go side falls back to the naive kernel otherwise.
constant uint ATT_HD4 = 32;   // headDim/4
constant uint ATT_SLOTS = 16; // max keys per lane -> seq <= 512

kernel void attention_simd_f32(device const float* q [[buffer(0)]],
                                device const float* k [[buffer(1)]],
                                device const float* v [[buffer(2)]],
                                device const float* mask [[buffer(3)]], // [seq*seq], 1.0=allowed
                                device float* out [[buffer(4)]],
                                constant AttentionSimdParams& params [[buffer(5)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint lane = gid & 31;
    const uint pair = gid >> 5;
    const uint seq = params.seq;
    const uint qHeads = params.qHeads;
    const uint kvHeads = params.kvHeads;
    const uint i = pair / qHeads;
    const uint h = pair % qHeads;
    const uint kvh = h / (qHeads / kvHeads);
    const float scale = rsqrt(128.0f);

    device const float4* q4 = (device const float4*)(q + (i * qHeads + h) * 128);

    // Phase 1: scores for this lane's keys (j = lane, lane+32, ...).
    // Registers: <= 16 floats per lane at seq 512.
    float score[ATT_SLOTS];
    float localMax = -INFINITY;
    const uint slots = (seq + 31) / 32;
    for (uint s = 0; s < slots; s++) {
        score[s] = -INFINITY;
        uint j = lane + s * 32;
        if (j < seq && mask[i * seq + j] != 0.0f) {
            device const float4* k4 = (device const float4*)(k + (j * kvHeads + kvh) * 128);
            float4 acc = float4(0.0f);
            for (uint d = 0; d < ATT_HD4; d++) {
                acc = fma(q4[d], k4[d], acc);
            }
            score[s] = (acc.x + acc.y + acc.z + acc.w) * scale;
            localMax = max(localMax, score[s]);
        }
    }

    const float m = simd_max(localMax);
    float localSum = 0.0f;
    for (uint s = 0; s < slots; s++) {
        score[s] = (score[s] == -INFINITY) ? 0.0f : exp(score[s] - m);
        localSum += score[s];
    }
    const float sum = simd_sum(localSum);

    // Phase 2: lane owns output dims [lane*4, lane*4+4).
    float4 acc = float4(0.0f);
    for (uint j = 0; j < seq; j++) {
        float p = simd_shuffle(score[j >> 5], j & 31);
        device const float4* v4 = (device const float4*)(v + (j * kvHeads + kvh) * 128);
        acc = fma(float4(p), v4[lane], acc);
    }
    acc /= sum;
    ((device float4*)(out + (i * qHeads + h) * 128))[lane] = acc;
}
