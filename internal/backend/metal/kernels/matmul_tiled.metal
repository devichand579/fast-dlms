#include <metal_stdlib>
using namespace metal;

struct MatMulParams {
    uint in_features;
    uint out_features;
    uint seq;
};

constant uint TILE = 16;

// Threadgroup-tiled GEMM: y = x @ w^T, x is [seq, in], w is [out, in]
// (PyTorch nn.Linear.weight / GGUF convention), y is [seq, out]. Diffusion
// LM inference recomputes the full sequence every denoising step (unlike
// autoregressive decode's one-new-token matvec shape), so weight bytes
// amortize over `seq` rows — caching tiles of x and w in threadgroup
// memory and reusing them across the tile's threads is the intended lever
// here (see docs/architecture.md's note on this), replacing matmul_f32's
// naive one-thread-per-output-element version (kept for reference/tests).
//
// Standard tiled-GEMM pattern: treat this as C = A @ B where A = x
// [seq,in], B = w^T [in,out] (so B[k,col] = w[col,k]), C = y [seq,out].
// Each thread computes one C[row,col], accumulating over K in TILE-sized
// chunks, loading each chunk's A/B tiles into threadgroup memory once and
// reusing them across all TILE threads that need those values instead of
// each thread re-reading device memory independently.
kernel void matmul_tiled_f32(device const float* x [[buffer(0)]],
                              device const float* w [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant MatMulParams& params [[buffer(3)]],
                              uint2 tid [[thread_position_in_threadgroup]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint inF = params.in_features;
    uint outF = params.out_features;
    uint seq = params.seq;

    uint row = gid.y; // sequence position
    uint col = gid.x; // output feature

    threadgroup float aTile[TILE][TILE];
    threadgroup float bTile[TILE][TILE];

    float acc = 0.0f;
    uint numTiles = (inF + TILE - 1) / TILE;
    for (uint t = 0; t < numTiles; t++) {
        uint aCol = t * TILE + tid.x;
        aTile[tid.y][tid.x] = (row < seq && aCol < inF) ? x[row * inF + aCol] : 0.0f;

        uint bRow = t * TILE + tid.y;
        bTile[tid.y][tid.x] = (col < outF && bRow < inF) ? w[col * inF + bRow] : 0.0f;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < TILE; i++) {
            acc += aTile[tid.y][i] * bTile[i][tid.x];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < seq && col < outF) {
        out[row * outF + col] = acc;
    }
}
