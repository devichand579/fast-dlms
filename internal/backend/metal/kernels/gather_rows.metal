#include <metal_stdlib>
using namespace metal;

struct GatherRowsParams {
    uint rowFloats;
    uint numRows;
};

// Extracts numRows arbitrary (int32-indexed) rows from src into a compact
// dst buffer — one thread per (row, element). Entirely deferred (no CPU
// readback): the point is to avoid the mid-pass Sync a CPU-side gather
// would need, which measured as a net LOSS for ForwardRows' masked-row
// head-gather optimization (extra sync cost exceeded the skipped head
// matmul's savings — see docs/architecture.md).
kernel void gather_rows_f32(device const float* src [[buffer(0)]],
                             device const int* indices [[buffer(1)]],
                             device float* dst [[buffer(2)]],
                             constant GatherRowsParams& params [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    uint rowFloats = params.rowFloats;
    uint row = gid / rowFloats;
    uint col = gid % rowFloats;
    if (row >= params.numRows) {
        return;
    }
    uint srcRow = uint(indices[row]);
    dst[row * rowFloats + col] = src[srcRow * rowFloats + col];
}
