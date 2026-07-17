#include <metal_stdlib>
using namespace metal;

struct MatMulQ8TParams {
    uint in_features;
    uint out_features;
    uint seq;
};

// Register-blocked GEMM over block-TRANSPOSED Q8_0 weights (gguf.TypeQ8_0T:
// same 34-byte blocks as Q8_0, stored [kblock][col] instead of
// [col][kblock]). The point: a tile's 32 columns for one K-chunk are one
// CONTIGUOUS 1088-byte run — in-situ profiling showed the [col][kblock]
// layout's 32 scattered ~17KB-apart reads per chunk held the v2 kernel to
// ~9GB/s effective weight bandwidth on a 200GB/s part, making Q8 matmuls
// 88% of forward-pass time.
constant uint BM3 = 32;
constant uint BN3 = 32;
constant uint BK3 = 32;
constant uint TM3 = 4;
constant uint TN3 = 4;

kernel void matmul_q8_0t_blocked_f32(device const float* x [[buffer(0)]],
                                      device const uchar* wPacked [[buffer(1)]],
                                      device float* out [[buffer(2)]],
                                      constant MatMulQ8TParams& params [[buffer(3)]],
                                      uint2 tid [[thread_position_in_threadgroup]],
                                      uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint K = params.in_features;
    const uint N = params.out_features;
    const uint seq = params.seq;

    // aTile stored TRANSPOSED [k][row] and bTile unpadded so both frags
    // read as one aligned float4 per k-iteration — the scalar version's 8
    // threadgroup loads per 16 FMAs made the inner loop load-bound (the
    // block-transpose experiment proved weight streaming wasn't the
    // constraint; this is).
    threadgroup float aTileT[BK3][BM3];
    threadgroup float bTile[BK3][BN3];

    const uint rowBase = tgid.y * BM3;
    const uint colBase = tgid.x * BN3;
    const uint tRow = tid.y * TM3;
    const uint tCol = tid.x * TN3;

    const uint threadsPerTG = (BM3 / TM3) * (BN3 / TN3); // 64
    const uint linear = tid.y * (BN3 / TN3) + tid.x;

    float4 acc4[TM3] = {float4(0.0f)};

    for (uint kc = 0; kc < K; kc += BK3) {
        for (uint i = linear; i < BM3 * BK3; i += threadsPerTG) {
            uint r = i / BK3, k = i % BK3;
            uint gr = rowBase + r, gk = kc + k;
            aTileT[k][r] = (gr < seq && gk < K) ? x[gr * K + gk] : 0.0f;
        }

        // B tile: block-transposed layout puts this chunk's 32 column
        // blocks at consecutive addresses (blockIdx*N + colBase + n)*34 —
        // adjacent thread pairs now read adjacent 34-byte blocks
        // (coalesced), instead of ~17KB apart.
        {
            uint n = linear / 2;
            uint halfIdx = linear % 2;
            uint gn = colBase + n;
            uint blockIdx = kc / 32;
            if (gn < N) {
                uint off = (blockIdx * N + gn) * 34;
                float scale = float(*(device const half*)(wPacked + off));
                device const char* qs = (device const char*)(wPacked + off + 2 + halfIdx * 16);
                uint kOff = halfIdx * 16;
                for (uint v = 0; v < 16; v++) {
                    bTile[kOff + v][n] = float(qs[v]) * scale;
                }
            } else {
                uint kOff = halfIdx * 16;
                for (uint v = 0; v < 16; v++) {
                    bTile[kOff + v][n] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < BK3; k++) {
            float4 a4 = *(threadgroup const float4*)&aTileT[k][tRow];
            float4 b4 = *(threadgroup const float4*)&bTile[k][tCol];
            acc4[0] = fma(float4(a4.x), b4, acc4[0]);
            acc4[1] = fma(float4(a4.y), b4, acc4[1]);
            acc4[2] = fma(float4(a4.z), b4, acc4[2]);
            acc4[3] = fma(float4(a4.w), b4, acc4[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < TM3; i++) {
        uint gr = rowBase + tRow + i;
        if (gr >= seq) {
            continue;
        }
        float vals[4] = {acc4[i].x, acc4[i].y, acc4[i].z, acc4[i].w};
        for (uint j = 0; j < TN3; j++) {
            uint gn = colBase + tCol + j;
            if (gn < N) {
                out[gr * N + gn] = vals[j];
            }
        }
    }
}
