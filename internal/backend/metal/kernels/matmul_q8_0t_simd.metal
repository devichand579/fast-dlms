#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct MatMulQ8TSimdParams {
    uint in_features;
    uint out_features;
    uint seq;
};

// Q8_0T GEMM on the hardware simdgroup matrix units (simdgroup_float8x8 +
// simdgroup_multiply_accumulate): 256 threads = 8 simdgroups per
// threadgroup; simdgroup i owns output rows [i*8, i*8+8) of a 64-row
// capacity x 32-column tile. Weights dequant into a threadgroup B-tile
// (the matrix units only consume dense float tiles), A stays row-major.
// Inactive simdgroups (rows beyond the real seq) skip their MMA loop at
// 8-row granularity but meet every barrier — the rows64 lesson. Results
// stage through the (by then free) A-tile so edge columns/rows get
// bounds-checked scalar writes; simdgroup_store cannot clip.
constant uint SG_BM = 64; // row capacity per threadgroup
constant uint SG_BN = 32;
constant uint SG_BK = 32;

kernel void matmul_q8_0t_simd_f32(device const float* x [[buffer(0)]],
                                   device const uchar* wPacked [[buffer(1)]],
                                   device float* out [[buffer(2)]],
                                   constant MatMulQ8TSimdParams& params [[buffer(3)]],
                                   uint linear [[thread_index_in_threadgroup]],
                                   uint sgIdx [[simdgroup_index_in_threadgroup]],
                                   uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint K = params.in_features;
    const uint N = params.out_features;
    const uint seq = params.seq;

    threadgroup float aTile[SG_BM][SG_BK]; // reused as the C staging tile after the K loop
    threadgroup float bTile[SG_BK][SG_BN];

    const uint rowBase = tgid.y * SG_BM;
    const uint colBase = tgid.x * SG_BN;
    const uint sgRow = sgIdx * 8;
    const bool active = rowBase + sgRow < seq;

    simdgroup_float8x8 C0(0.0f), C1(0.0f), C2(0.0f), C3(0.0f);

    for (uint kc = 0; kc < K; kc += SG_BK) {
        for (uint i = linear; i < SG_BM * SG_BK; i += 256) {
            uint r = i / SG_BK, k = i % SG_BK;
            uint gr = rowBase + r, gk = kc + k;
            aTile[r][k] = (gr < seq && gk < K) ? x[gr * K + gk] : 0.0f;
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
                float scale = float(*(device const half*)(wPacked + off));
                device const char* qs = (device const char*)(wPacked + off + 2 + kOff);
                for (uint v = 0; v < 4; v++) {
                    bTile[kOff + v][n] = float(qs[v]) * scale;
                }
            } else {
                for (uint v = 0; v < 4; v++) {
                    bTile[kOff + v][n] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint kk = 0; kk < SG_BK; kk += 8) {
                simdgroup_float8x8 A;
                simdgroup_load(A, &aTile[sgRow][kk], SG_BK);
                simdgroup_float8x8 B;
                simdgroup_load(B, &bTile[kk][0], SG_BN);
                simdgroup_multiply_accumulate(C0, A, B, C0);
                simdgroup_load(B, &bTile[kk][8], SG_BN);
                simdgroup_multiply_accumulate(C1, A, B, C1);
                simdgroup_load(B, &bTile[kk][16], SG_BN);
                simdgroup_multiply_accumulate(C2, A, B, C2);
                simdgroup_load(B, &bTile[kk][24], SG_BN);
                simdgroup_multiply_accumulate(C3, A, B, C3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage C strips into the now-free A tile, then bounds-checked copy out.
    if (active) {
        simdgroup_store(C0, &aTile[sgRow][0], SG_BK);
        // aTile rows are SG_BK=32 wide == SG_BN, one full C strip per sg row range.
        simdgroup_store(C1, &aTile[sgRow][8], SG_BK);
        simdgroup_store(C2, &aTile[sgRow][16], SG_BK);
        simdgroup_store(C3, &aTile[sgRow][24], SG_BK);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = linear; i < SG_BM * SG_BN; i += 256) {
        uint r = i / SG_BN, c = i % SG_BN;
        uint gr = rowBase + r, gn = colBase + c;
        if (gr < seq && gn < N) {
            out[gr * N + gn] = aTile[r][c];
        }
    }
}
