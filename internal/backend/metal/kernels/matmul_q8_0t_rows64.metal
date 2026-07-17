#include <metal_stdlib>
using namespace metal;

struct MatMulQ8TR64Params {
    uint in_features;
    uint out_features;
    uint seq;
};

// Q8_0T GEMM variant for 32 < seq <= 64: one row-tile of 64-row CAPACITY
// (8x16 = 128 threads, TM=4 — same per-thread register footprint as the
// BM=32 kernel; the earlier TM=8 attempt lost to register pressure).
// Threads whose rows fall beyond the real seq skip the FMA loop entirely
// (they still meet every barrier), so compute scales with ACTUAL rows —
// unlike two stacked BM=32 tiles, which burned full FMA work on a
// nearly-empty second tile (in-situ profiling: +0.41s/pass at seq=36) and
// loaded every B-tile twice.
constant uint R64_BM = 64;
constant uint R64_BN = 32;
constant uint R64_BK = 32;
constant uint R64_TM = 4;

kernel void matmul_q8_0t_rows64_f32(device const float* x [[buffer(0)]],
                                     device const uchar* wPacked [[buffer(1)]],
                                     device float* out [[buffer(2)]],
                                     constant MatMulQ8TR64Params& params [[buffer(3)]],
                                     uint2 tid [[thread_position_in_threadgroup]],
                                     uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint K = params.in_features;
    const uint N = params.out_features;
    const uint seq = params.seq;

    threadgroup float aTileT[R64_BK][R64_BM];
    threadgroup float bTile[R64_BK][R64_BN];

    const uint rowBase = tgid.y * R64_BM;
    const uint colBase = tgid.x * R64_BN;
    const uint tRow = tid.y * R64_TM; // 0..60
    const uint tCol = tid.x * 4;      // 0..28

    const uint threadsPerTG = 128; // 8 x 16
    const uint linear = tid.y * 8 + tid.x;

    // This thread contributes output only if its first row is real.
    const bool active = rowBase + tRow < seq;

    float4 acc4[R64_TM] = {float4(0.0f)};

    for (uint kc = 0; kc < K; kc += R64_BK) {
        // A tile: 64x32 = 2048 floats, 16 per thread.
        for (uint i = linear; i < R64_BM * R64_BK; i += threadsPerTG) {
            uint r = i / R64_BK, k = i % R64_BK;
            uint gr = rowBase + r, gk = kc + k;
            aTileT[k][r] = (gr < seq && gk < K) ? x[gr * K + gk] : 0.0f;
        }

        // B tile: 4 threads per column, 8 bytes each, one shared scale.
        {
            uint n = linear / 4;
            uint quarter = linear % 4;
            uint gn = colBase + n;
            uint blockIdx = kc / 32;
            uint kOff = quarter * 8;
            if (gn < N) {
                uint off = (blockIdx * N + gn) * 34;
                float scale = float(*(device const half*)(wPacked + off));
                device const char* qs = (device const char*)(wPacked + off + 2 + kOff);
                for (uint v = 0; v < 8; v++) {
                    bTile[kOff + v][n] = float(qs[v]) * scale;
                }
            } else {
                for (uint v = 0; v < 8; v++) {
                    bTile[kOff + v][n] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = 0; k < R64_BK; k++) {
                float4 a4 = *(threadgroup const float4*)&aTileT[k][tRow];
                float4 b4 = *(threadgroup const float4*)&bTile[k][tCol];
                acc4[0] = fma(float4(a4.x), b4, acc4[0]);
                acc4[1] = fma(float4(a4.y), b4, acc4[1]);
                acc4[2] = fma(float4(a4.z), b4, acc4[2]);
                acc4[3] = fma(float4(a4.w), b4, acc4[3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) {
        return;
    }
    for (uint i = 0; i < R64_TM; i++) {
        uint gr = rowBase + tRow + i;
        if (gr >= seq) {
            continue;
        }
        float vals[4] = {acc4[i].x, acc4[i].y, acc4[i].z, acc4[i].w};
        for (uint j = 0; j < 4; j++) {
            uint gn = colBase + tCol + j;
            if (gn < N) {
                out[gr * N + gn] = vals[j];
            }
        }
    }
}
