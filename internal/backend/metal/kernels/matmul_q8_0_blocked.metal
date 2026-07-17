#include <metal_stdlib>
using namespace metal;

struct MatMulQ8BlockedParams {
    uint in_features;
    uint out_features;
    uint seq;
};

// Register-blocked tiled GEMM over Q8_0 weights: each threadgroup computes
// a BM x BN output tile, and each of its (BM/TM) x (BN/TN) = 8x8 threads
// computes a TM x TN = 4x4 register block of that tile. Compared to
// matmul_q8_0_tiled_f32 (one output element per thread), each shared-memory
// tile load feeds 16 FMAs per thread instead of 1 — arithmetic intensity is
// the difference between the earlier kernels' single-digit-percent GPU
// utilization and something worth the silicon. Same in-register Q8_0
// dequant on tile load; weights never materialize as F32 in memory.
//
// Uniform-threadgroup dispatch (dispatchThreadgroups) with in-kernel bounds
// checks, like the other tiled kernels — see mtl_dispatch_threadgroups_2d's
// header comment for why dispatchThreads' boundary-skipping corrupts
// cooperative tile loads.
constant uint BM = 32;
constant uint BN = 32;
constant uint BK = 16;
constant uint TM = 4;
constant uint TN = 4;

inline float dequantQ8Blocked(device const uchar* wPacked, uint col, uint blocksPerRow, uint k) {
    uint blockIdx = k / 32;
    uint within = k % 32;
    uint off = (col * blocksPerRow + blockIdx) * 34;
    half scale = *(device const half*)(wPacked + off);
    device const char* qs = (device const char*)(wPacked + off + 2);
    return float(qs[within]) * float(scale);
}

kernel void matmul_q8_0_blocked_f32(device const float* x [[buffer(0)]],
                                     device const uchar* wPacked [[buffer(1)]],
                                     device float* out [[buffer(2)]],
                                     constant MatMulQ8BlockedParams& params [[buffer(3)]],
                                     uint2 tid [[thread_position_in_threadgroup]],
                                     uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint K = params.in_features;
    const uint N = params.out_features;
    const uint seq = params.seq;
    const uint blocksPerRow = K / 32;

    threadgroup float aTile[BM][BK];
    threadgroup float bTile[BK][BN + 1]; // +1 pad against bank conflicts

    const uint rowBase = tgid.y * BM;
    const uint colBase = tgid.x * BN;
    const uint tRow = tid.y * TM;
    const uint tCol = tid.x * TN;

    const uint threadsPerTG = (BM / TM) * (BN / TN); // 64
    const uint linear = tid.y * (BN / TN) + tid.x;

    float acc[TM][TN] = {{0.0f}};

    for (uint kc = 0; kc < K; kc += BK) {
        for (uint i = linear; i < BM * BK; i += threadsPerTG) {
            uint r = i / BK, k = i % BK;
            uint gr = rowBase + r, gk = kc + k;
            aTile[r][k] = (gr < seq && gk < K) ? x[gr * K + gk] : 0.0f;
        }
        for (uint i = linear; i < BK * BN; i += threadsPerTG) {
            uint k = i / BN, n = i % BN;
            uint gn = colBase + n, gk = kc + k;
            bTile[k][n] = (gn < N && gk < K) ? dequantQ8Blocked(wPacked, gn, blocksPerRow, gk) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < BK; k++) {
            float aFrag[TM];
            float bFrag[TN];
            for (uint i = 0; i < TM; i++) {
                aFrag[i] = aTile[tRow + i][k];
            }
            for (uint j = 0; j < TN; j++) {
                bFrag[j] = bTile[k][tCol + j];
            }
            for (uint i = 0; i < TM; i++) {
                for (uint j = 0; j < TN; j++) {
                    acc[i][j] += aFrag[i] * bFrag[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < TM; i++) {
        uint gr = rowBase + tRow + i;
        if (gr >= seq) {
            continue;
        }
        for (uint j = 0; j < TN; j++) {
            uint gn = colBase + tCol + j;
            if (gn < N) {
                out[gr * N + gn] = acc[i][j];
            }
        }
    }
}
