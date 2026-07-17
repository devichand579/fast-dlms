#include <metal_stdlib>
using namespace metal;

struct RMSNormParams {
    uint hidden;
    float eps;
};

// Parallel-reduction RMSNorm: one 256-thread threadgroup per sequence row,
// replacing rmsnorm_f32's one-THREAD-per-row scheme (which launched only
// seq_len ~= 28-36 threads on a GPU with thousands of lanes, each serially
// looping 2x4096 elements). Threads stride over the row accumulating
// sum-of-squares, reduce via simd_sum + a threadgroup pass, then stride
// again writing the normalized output.
kernel void rmsnorm_reduce_f32(device const float* x [[buffer(0)]],
                                device const float* weight [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant RMSNormParams& params [[buffer(3)]],
                                uint2 tid [[thread_position_in_threadgroup]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint2 tgSize [[threads_per_threadgroup]]) {
    const uint hidden = params.hidden;
    const uint row = tgid.x;
    const uint lid = tid.x;
    const uint nThreads = tgSize.x;
    device const float* xr = x + row * hidden;

    float partial = 0.0f;
    for (uint i = lid; i < hidden; i += nThreads) {
        float v = xr[i];
        partial += v * v;
    }

    float simdTotal = simd_sum(partial);

    threadgroup float warpSums[32];
    const uint simdLane = lid % 32;
    const uint simdId = lid / 32;
    if (simdLane == 0) {
        warpSums[simdId] = simdTotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float invShared;
    if (lid == 0) {
        float total = 0.0f;
        const uint numSimds = (nThreads + 31) / 32;
        for (uint i = 0; i < numSimds; i++) {
            total += warpSums[i];
        }
        invShared = rsqrt(total / float(hidden) + params.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = invShared;
    for (uint i = lid; i < hidden; i += nThreads) {
        out[row * hidden + i] = xr[i] * inv * weight[i];
    }
}
