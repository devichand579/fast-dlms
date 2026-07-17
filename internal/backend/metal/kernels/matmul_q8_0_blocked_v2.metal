#include <metal_stdlib>
using namespace metal;

struct MatMulQ8BlockedParams {
    uint in_features;
    uint out_features;
    uint seq;
};

// v2 of the register-blocked Q8_0 GEMM: BK widened to 32 so each K-chunk of
// each weight column is EXACTLY one Q8_0 quant block — the fp16 scale loads
// once per 32 weights (v1 reloaded it per element: ~3 bytes of device
// traffic per 1-byte weight) and the 32 int8s stream as scalar
// byte loads (the payload's 2-byte offset forbids aligned vector loads). Two threads cooperate per (column, block): one dequants
// elements 0-15, the other 16-31.
//
// Requires in_features % 32 == 0 (Q8_0 block size; true for all real
// hidden/FFN dims) — the Go side falls back to the v1 kernel otherwise.
constant uint BM2 = 32;
constant uint BN2 = 32;
constant uint BK2 = 32;
constant uint TM2 = 4;
constant uint TN2 = 4;

kernel void matmul_q8_0_blocked_v2_f32(device const float* x [[buffer(0)]],
                                        device const uchar* wPacked [[buffer(1)]],
                                        device float* out [[buffer(2)]],
                                        constant MatMulQ8BlockedParams& params [[buffer(3)]],
                                        uint2 tid [[thread_position_in_threadgroup]],
                                        uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint K = params.in_features;
    const uint N = params.out_features;
    const uint seq = params.seq;
    const uint blocksPerRow = K / 32;

    threadgroup float aTile[BM2][BK2];
    threadgroup float bTile[BK2][BN2 + 1];

    const uint rowBase = tgid.y * BM2;
    const uint colBase = tgid.x * BN2;
    const uint tRow = tid.y * TM2;
    const uint tCol = tid.x * TN2;

    const uint threadsPerTG = (BM2 / TM2) * (BN2 / TN2); // 64
    const uint linear = tid.y * (BN2 / TN2) + tid.x;

    float acc[TM2][TN2] = {{0.0f}};

    for (uint kc = 0; kc < K; kc += BK2) {
        // A tile: 32x32 floats, 16 scalar loads per thread.
        for (uint i = linear; i < BM2 * BK2; i += threadsPerTG) {
            uint r = i / BK2, k = i % BK2;
            uint gr = rowBase + r, gk = kc + k;
            aTile[r][k] = (gr < seq && gk < K) ? x[gr * K + gk] : 0.0f;
        }

        // B tile: one whole Q8_0 block per column; two threads per column,
        // each dequanting 16 elements sharing one scale load.
        {
            uint n = linear / 2;           // 0..31: column within tile
            uint halfIdx = linear % 2;     // 0: k 0-15, 1: k 16-31
            uint gn = colBase + n;
            uint blockIdx = kc / 32;
            if (gn < N) {
                uint off = (gn * blocksPerRow + blockIdx) * 34;
                float scale = float(*(device const half*)(wPacked + off));
                // Scalar int8 loads: the qs payload sits at byte offset 2
                // inside each 34-byte block, so it is NOT 4-byte aligned
                // for even block indices — char4 vector loads here are
                // undefined behavior (learned the hard way: garbage
                // logits, 0/28 argmax agreement). The scale amortization
                // (1 half load per 32 weights instead of per element) is
                // the main traffic win and survives scalar payload reads.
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

        for (uint k = 0; k < BK2; k++) {
            float aFrag[TM2];
            float bFrag[TN2];
            for (uint i = 0; i < TM2; i++) {
                aFrag[i] = aTile[tRow + i][k];
            }
            for (uint j = 0; j < TN2; j++) {
                bFrag[j] = bTile[k][tCol + j];
            }
            for (uint i = 0; i < TM2; i++) {
                for (uint j = 0; j < TN2; j++) {
                    acc[i][j] += aFrag[i] * bFrag[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < TM2; i++) {
        uint gr = rowBase + tRow + i;
        if (gr >= seq) {
            continue;
        }
        for (uint j = 0; j < TN2; j++) {
            uint gn = colBase + tCol + j;
            if (gn < N) {
                out[gr * N + gn] = acc[i][j];
            }
        }
    }
}
