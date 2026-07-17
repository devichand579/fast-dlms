#include <metal_stdlib>
using namespace metal;

// The simplest possible kernel — elementwise add — exists to prove out the
// whole pipeline (MSL compile -> cgo -> dispatch -> readback) before
// anything more complex is built on top of it.
kernel void add_f32(device const float* a [[buffer(0)]],
                     device const float* b [[buffer(1)]],
                     device float* out [[buffer(2)]],
                     uint id [[thread_position_in_grid]]) {
    out[id] = a[id] + b[id];
}
