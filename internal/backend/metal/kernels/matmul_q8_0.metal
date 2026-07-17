#include <metal_stdlib>
using namespace metal;

struct MatMulQ8Params {
    uint in_features;
    uint out_features;
};

// Q8_0 in-kernel dequantized matmul: weight is packed ggml Q8_0 (32-value
// blocks, each a 2-byte fp16 scale + 32 signed int8 values = 34 bytes;
// internal/gguf/quant.go / quant_codec.go), NEVER dequantized to a
// separate F32 buffer in memory first. This is the actual point of
// quantized inference, not just a memory-footprint trick: these kernels
// are memory-bandwidth-bound, so streaming packed (4x smaller) weight
// bytes and unpacking in registers moves fewer bytes through unified
// memory per output element than dequant-then-matmul would (see
// docs/architecture.md's Phase 4 notes).
//
// One thread per output element (naive, not threadgroup-tiled, unlike
// matmul_tiled_f32) — tiling a quantized kernel compounds correctness risk
// with performance work; this exists to validate the dequant math first,
// matching how the F32 path was also built naive-then-tiled.
kernel void matmul_q8_0_f32(device const float* x [[buffer(0)]],
                             device const uchar* wPacked [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant MatMulQ8Params& params [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    uint inF = params.in_features;
    uint outF = params.out_features;
    uint row = gid / outF;
    uint o = gid % outF;

    uint blocksPerRow = inF / 32;
    uint rowByteOffset = o * blocksPerRow * 34;
    uint xBase = row * inF;

    float acc = 0.0f;
    for (uint b = 0; b < blocksPerRow; b++) {
        uint blockOffset = rowByteOffset + b * 34;
        half scale = *(device const half*)(wPacked + blockOffset);
        device const char* qs = (device const char*)(wPacked + blockOffset + 2);
        uint xOff = xBase + b * 32;
        for (uint i = 0; i < 32; i++) {
            acc += x[xOff + i] * (float(qs[i]) * float(scale));
        }
    }
    out[gid] = acc;
}
