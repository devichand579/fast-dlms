#include <metal_stdlib>
using namespace metal;

kernel void mul_f32(device const float* a [[buffer(0)]],
                     device const float* b [[buffer(1)]],
                     device float* out [[buffer(2)]],
                     uint id [[thread_position_in_grid]]) {
    out[id] = a[id] * b[id];
}

kernel void silu_f32(device const float* x [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      uint id [[thread_position_in_grid]]) {
    float v = x[id];
    out[id] = v / (1.0f + exp(-v));
}

struct AddBiasParams {
    uint outFeatures;
};

// Broadcasts bias (length outFeatures) across every row of x ([seq,
// outFeatures]) — Qwen2-family attention projection bias (Dream-7B).
kernel void add_bias_f32(device const float* x [[buffer(0)]],
                          device const float* bias [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant AddBiasParams& params [[buffer(3)]],
                          uint id [[thread_position_in_grid]]) {
    out[id] = x[id] + bias[id % params.outFeatures];
}
