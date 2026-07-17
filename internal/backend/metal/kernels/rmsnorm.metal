#include <metal_stdlib>
using namespace metal;

struct RMSNormParams {
    uint hidden;
    float eps;
};

// One thread per sequence position; each thread reduces its own row. Not
// parallelized across the hidden dimension (that reduction pattern is a
// Phase 4 tuning concern, not a Phase 3 correctness one).
kernel void rmsnorm_f32(device const float* x [[buffer(0)]],
                         device const float* weight [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant RMSNormParams& params [[buffer(3)]],
                         uint row [[thread_position_in_grid]]) {
    uint hidden = params.hidden;
    uint base = row * hidden;

    float sumSq = 0.0f;
    for (uint h = 0; h < hidden; h++) {
        float v = x[base + h];
        sumSq += v * v;
    }
    float meanSq = sumSq / float(hidden);
    float inv = rsqrt(meanSq + params.eps);

    for (uint h = 0; h < hidden; h++) {
        out[base + h] = x[base + h] * inv * weight[h];
    }
}
