#include <metal_stdlib>
using namespace metal;

// Fused SwiGLU gate: out = silu(gate) * up in one dispatch, replacing the
// separate silu_f32 + mul_f32 pair — one fewer kernel launch + sync round
// trip and one fewer intermediate buffer round trip per transformer layer.
kernel void silu_mul_f32(device const float* gate [[buffer(0)]],
                          device const float* up [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          uint id [[thread_position_in_grid]]) {
    float g = gate[id];
    out[id] = (g / (1.0f + exp(-g))) * up[id];
}
