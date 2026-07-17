#include <metal_stdlib>
using namespace metal;

struct MatMulParams {
    uint in_features;
    uint out_features;
};

// One thread per output element (naive, not threadgroup-tiled). y = x @ w^T
// where x is [seq, in], w is [out, in] (PyTorch nn.Linear.weight / GGUF
// convention) — matches internal/backend/cpuref.MatMul exactly. Phase 4
// replaces this with a threadgroup-tiled GEMM kernel (see
// docs/architecture.md's note on diffusion's matmul-shaped, not
// matvec-shaped, workload) plus in-kernel quantized-weight dequant; this
// version exists to validate correctness first.
kernel void matmul_f32(device const float* x [[buffer(0)]],
                        device const float* w [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        constant MatMulParams& params [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    uint inF = params.in_features;
    uint outF = params.out_features;
    uint row = gid / outF;
    uint o = gid % outF;

    uint xBase = row * inF;
    uint wBase = o * inF;
    float acc = 0.0f;
    for (uint i = 0; i < inF; i++) {
        acc += x[xBase + i] * w[wBase + i];
    }
    out[gid] = acc;
}
