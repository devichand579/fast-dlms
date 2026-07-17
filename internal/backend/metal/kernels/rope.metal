#include <metal_stdlib>
using namespace metal;

struct RoPEParams {
    uint heads;
    uint headDim;
    float theta;
};

// One thread per (seq position, head) pair; matches internal/backend/cpuref's
// RoPE — HF "rotate_half" convention (split-half, not interleaved pairs).
kernel void rope_f32(device const float* x [[buffer(0)]],
                      device const int* positions [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant RoPEParams& params [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    uint heads = params.heads;
    uint headDim = params.headDim;
    uint halfDim = headDim / 2;

    uint seqIdx = gid / heads;
    uint h = gid % heads;
    uint base = (seqIdx * heads + h) * headDim;
    float pos = float(positions[seqIdx]);

    for (uint i = 0; i < halfDim; i++) {
        float freq = pow(params.theta, -2.0f * float(i) / float(headDim));
        float angle = pos * freq;
        float cosA = cos(angle);
        float sinA = sin(angle);
        float x1 = x[base + i];
        float x2 = x[base + halfDim + i];
        out[base + i] = x1 * cosA - x2 * sinA;
        out[base + halfDim + i] = x2 * cosA + x1 * sinA;
    }
}
