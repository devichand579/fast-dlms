#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct MatMulQ8TSimdHParams {
    uint in_features;
    uint out_features;
    uint seq;
};

// HALF-precision variant of matmul_q8_0t_simd_f32: half A/B tiles and —
// unavoidably, since MSL simdgroup MMA has no mixed-precision form —
// HALF ACCUMULATION. Quality-gated against the golden logits (Q8
// quantization already injects ~1e-2 per-weight error, so half inputs are
// benign; half accumulation over K=4096-12288 is the actual risk — revert
// if cosine/argmax degrade).
// Q8_0T GEMM on the hardware simdgroup matrix units (simdgroup_float8x8 +
// simdgroup_multiply_accumulate): 256 threads = 8 simdgroups per
// threadgroup; simdgroup i owns output rows [i*8, i*8+8) of a 64-row
// capacity x 32-column tile. Weights dequant into a threadgroup B-tile
// (the matrix units only consume dense float tiles), A stays row-major.
// Inactive simdgroups (rows beyond the real seq) skip their MMA loop at
// 8-row granularity but meet every barrier — the rows64 lesson. Results
// stage through the (by then free) A-tile so edge columns/rows get
// bounds-checked scalar writes; simdgroup_store cannot clip.
constant uint SGH_BM = 64; // row capacity per threadgroup
constant uint SGH_BN = 32;
constant uint SGH_BK = 32;

kernel void matmul_q8_0t_simd_h_f32(device const float* x [[buffer(0)]],
                                   device const uchar* wPacked [[buffer(1)]],
                                   device float* out [[buffer(2)]],
                                   constant MatMulQ8TSimdHParams& params [[buffer(3)]],
                                   uint linear [[thread_index_in_threadgroup]],
                                   uint sgIdx [[simdgroup_index_in_threadgroup]],
                                   uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint K = params.in_features;
    const uint N = params.out_features;
    const uint seq = params.seq;

    threadgroup half aTile[SGH_BM][SGH_BK]; // reused as the C staging tile after the K loop
    threadgroup half bTile[SGH_BK][SGH_BN];

    const uint rowBase = tgid.y * SGH_BM;
    const uint colBase = tgid.x * SGH_BN;
    const uint sgRow = sgIdx * 8;
    const bool active = rowBase + sgRow < seq;

    simdgroup_half8x8 C0(0.0h), C1(0.0h), C2(0.0h), C3(0.0h);

    for (uint kc = 0; kc < K; kc += SGH_BK) {
        for (uint i = linear; i < SGH_BM * SGH_BK; i += 256) {
            uint r = i / SGH_BK, k = i % SGH_BK;
            uint gr = rowBase + r, gk = kc + k;
            aTile[r][k] = (gr < seq && gk < K) ? half(x[gr * K + gk]) : half(0.0h);
        }
        {
            // 8 threads per column, 4 payload bytes each, one shared scale.
            uint n = linear / 8;
            uint eighth = linear % 8;
            uint gn = colBase + n;
            uint blockIdx = kc / 32;
            uint kOff = eighth * 4;
            if (gn < N) {
                uint off = (blockIdx * N + gn) * 34;
                half scale = *(device const half*)(wPacked + off);
                device const char* qs = (device const char*)(wPacked + off + 2 + kOff);
                for (uint v = 0; v < 4; v++) {
                    bTile[kOff + v][n] = half(qs[v]) * scale;
                }
            } else {
                for (uint v = 0; v < 4; v++) {
                    bTile[kOff + v][n] = half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint kk = 0; kk < SGH_BK; kk += 8) {
                simdgroup_half8x8 A;
                simdgroup_load(A, &aTile[sgRow][kk], SGH_BK);
                simdgroup_half8x8 B;
                simdgroup_load(B, &bTile[kk][0], SGH_BN);
                simdgroup_multiply_accumulate(C0, A, B, C0);
                simdgroup_load(B, &bTile[kk][8], SGH_BN);
                simdgroup_multiply_accumulate(C1, A, B, C1);
                simdgroup_load(B, &bTile[kk][16], SGH_BN);
                simdgroup_multiply_accumulate(C2, A, B, C2);
                simdgroup_load(B, &bTile[kk][24], SGH_BN);
                simdgroup_multiply_accumulate(C3, A, B, C3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage C strips into the now-free A tile, then bounds-checked copy out.
    if (active) {
        simdgroup_store(C0, &aTile[sgRow][0], SGH_BK);
        // aTile rows are SGH_BK=32 wide == SGH_BN, one full C strip per sg row range.
        simdgroup_store(C1, &aTile[sgRow][8], SGH_BK);
        simdgroup_store(C2, &aTile[sgRow][16], SGH_BK);
        simdgroup_store(C3, &aTile[sgRow][24], SGH_BK);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = linear; i < SGH_BM * SGH_BN; i += 256) {
        uint r = i / SGH_BN, c = i % SGH_BN;
        uint gr = rowBase + r, gn = colBase + c;
        if (gr < seq && gn < N) {
            out[gr * N + gn] = float(aTile[r][c]);
        }
    }
}
