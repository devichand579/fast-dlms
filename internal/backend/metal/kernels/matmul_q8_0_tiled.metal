#include <metal_stdlib>
using namespace metal;

struct MatMulQ8TiledParams {
    uint in_features;
    uint out_features;
    uint seq;
};

constant uint TILE_Q8 = 16;

// Dequantizes one weight element on the fly from packed Q8_0 bytes: row
// `outIdx`'s data is (in_features/32) consecutive 34-byte blocks (2-byte
// fp16 scale + 32 int8 values, see internal/gguf/quant_codec.go); `k`
// selects the element within that row.
inline float dequantQ8_0Element(device const uchar* wPacked, uint outIdx, uint blocksPerRow, uint k) {
    uint blockIdx = k / 32;
    uint withinBlock = k % 32;
    uint blockOffset = (outIdx * blocksPerRow + blockIdx) * 34;
    half scale = *(device const half*)(wPacked + blockOffset);
    device const char* qs = (device const char*)(wPacked + blockOffset + 2);
    return float(qs[withinBlock]) * float(scale);
}

// Threadgroup-tiled counterpart to matmul_q8_0_f32 — combines
// matmul_tiled_f32's memory-reuse strategy with in-kernel Q8_0 dequant, so
// each packed weight byte is both (a) 4x smaller to read from device
// memory than F32 and (b) read/dequantized once per tile and reused by all
// TILE_Q8 threads that need it, rather than every thread re-reading and
// re-dequantizing independently the way matmul_q8_0_f32 (naive) does.
// Requires in_features % 32 == 0 (Q8_0's block size) — true for every
// dimension in practice (hidden/ffn sizes are always multiples of 32).
kernel void matmul_q8_0_tiled_f32(device const float* x [[buffer(0)]],
                                   device const uchar* wPacked [[buffer(1)]],
                                   device float* out [[buffer(2)]],
                                   constant MatMulQ8TiledParams& params [[buffer(3)]],
                                   uint2 tid [[thread_position_in_threadgroup]],
                                   uint2 gid [[thread_position_in_grid]]) {
    uint inF = params.in_features;
    uint outF = params.out_features;
    uint seq = params.seq;
    uint blocksPerRow = inF / 32;

    uint row = gid.y;
    uint col = gid.x;

    threadgroup float aTile[TILE_Q8][TILE_Q8];
    threadgroup float bTile[TILE_Q8][TILE_Q8];

    float acc = 0.0f;
    uint numTiles = (inF + TILE_Q8 - 1) / TILE_Q8;
    for (uint t = 0; t < numTiles; t++) {
        uint aCol = t * TILE_Q8 + tid.x;
        aTile[tid.y][tid.x] = (row < seq && aCol < inF) ? x[row * inF + aCol] : 0.0f;

        uint bRow = t * TILE_Q8 + tid.y;
        bTile[tid.y][tid.x] = (col < outF && bRow < inF) ? dequantQ8_0Element(wPacked, col, blocksPerRow, bRow) : 0.0f;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < TILE_Q8; i++) {
            acc += aTile[tid.y][i] * bTile[i][tid.x];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < seq && col < outF) {
        out[row * outF + col] = acc;
    }
}
