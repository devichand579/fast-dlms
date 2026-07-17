//go:build darwin && arm64

package metal

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"
	"syscall"
	"time"
	"unsafe"

	"github.com/devichand579/fast-dlms/internal/backend"
	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// Metal is built up kernel-by-kernel against backend.Backend (see
// docs/architecture.md Phase 3).
//
// Ops ENCODE onto a shared command buffer and return immediately with
// output tensors that alias GPU buffer memory; batches auto-commit
// (WITHOUT waiting) every batchCommitEvery dispatches, so the GPU executes
// early layers while the CPU encodes later ones, and a single Wait happens
// in Sync() — in-situ profiling showed ~418 synchronous per-op dispatches
// per pass each paying a ~250-400µs commit+wait floor (~100-150ms/pass).
//
// The contract that makes deferred encoding safe (informed by the FIRST,
// failed batching attempt and the phys_footprint leak investigation):
//   - CPU code must NOT read output tensor VALUES until Sync(); shape-only
//     use (reshape/reinterpretation) is fine. model.Forward syncs before
//     returning, so its callers never see unsynced data.
//   - No pool buffer is reused within a pass: buffers hand out from the
//     free pool and return only in ReleaseActivations (start of the NEXT
//     pass, after Sync) — so no in-flight dispatch can have an input
//     overwritten, and outputs (e.g. logits the sampler reads between
//     passes) stay valid until the next Forward begins.
//   - Weights bind zero-copy from mmap regions. The first attempt's NaN
//     failure is attributed to ~32GB of per-tensor COPIED F32 weight
//     buffers referenced by one command buffer on a 16GB machine — a
//     residency demand that no longer exists (weights are 3 region
//     buffers that every dispatch already binds today).
//   - Command buffers on one MTLCommandQueue execute in commit order with
//     memory coherence, and within one serial encoder dispatch N+1 sees
//     dispatch N's writes — so chained dispatches stay correct across
//     auto-commit boundaries with no waits in between.
type Metal struct {
	device *Device
	queue  *Queue
	lib    *Library

	mu        sync.Mutex
	pipelines map[string]*Pipeline

	// regions are zero-copy buffers wrapping entire mmap'd GGUF files —
	// see RegisterWeightRegion.
	regions []weightRegion

	// weightCache holds uploaded-once copies of weight tensors NOT inside
	// any registered region (synthetic test weights), keyed by the
	// address of their backing slice. Pointer-keying is safe: these are
	// mmap-backed or long-lived model.Weights fields, never short-lived
	// heap allocations.
	weightCache map[unsafe.Pointer]*Buffer

	// bufPool recycles scratch buffers by exact byte size. Pooling is
	// mandatory, not an optimization: dispatch-bound buffers leak 100% of
	// their bytes on this machine's phys_footprint ledger when released
	// (kernel SIGKILL at ~35GB before the pool; see leak_test.go).
	bufPool map[int][]*Buffer

	// activation maps an output tensor's Data base pointer to its backing
	// buffer so the next op binds it directly instead of staging a CPU
	// copy (which would read unsynced GPU output). Cleared each pass.
	activation map[unsafe.Pointer]*Buffer

	// passBufs: every pool buffer handed out since the last
	// ReleaseActivations. They return to the free pool only there —
	// never mid-pass (in-flight dispatches may still use them).
	passBufs []*Buffer

	// openBatch is the command buffer currently being encoded; inFlight
	// holds committed-but-unwaited batches.
	openBatch *Batch
	openCount int
	inFlight  []*Batch

	// opStats accumulates per-op timings for Stats — with deferred
	// encoding these measure CPU-side ENCODE time; "sync_wait" carries
	// the actual GPU wait.
	opStats map[string]*opStat
}

// batchCommitEvery bounds dispatches per command buffer: small enough to
// start GPU work early and keep any one command buffer modest (the failed
// first attempt put all ~288 dispatches in ONE encoder), large enough to
// amortize commit cost. ~13 dispatches/layer -> a commit every ~2.5 layers.
const batchCommitEvery = 32

type opStat struct {
	Count int
	Total time.Duration
}

type weightRegion struct {
	base uintptr
	size int
	buf  *Buffer
}

var _ backend.Backend = (*Metal)(nil)

// New opens the default Metal device, creates a command queue, and loads
// the embedded compiled kernel library (kernels/*.metal via embed.go).
func New() (*Metal, error) {
	device, err := NewDevice()
	if err != nil {
		return nil, err
	}
	queue, err := device.NewQueue()
	if err != nil {
		device.Close()
		return nil, err
	}
	lib, err := device.LoadLibrary(kernelsLib)
	if err != nil {
		queue.Close()
		device.Close()
		return nil, err
	}
	return &Metal{
		device:      device,
		queue:       queue,
		lib:         lib,
		pipelines:   make(map[string]*Pipeline),
		weightCache: make(map[unsafe.Pointer]*Buffer),
		bufPool:     make(map[int][]*Buffer),
		activation:  make(map[unsafe.Pointer]*Buffer),
		opStats:     make(map[string]*opStat),
	}, nil
}

// Close syncs pending work and releases all Metal resources. The backend
// must not be used afterward.
func (m *Metal) Close() {
	m.Sync()
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, p := range m.pipelines {
		p.Close()
	}
	for _, b := range m.weightCache {
		b.Close()
	}
	for _, r := range m.regions {
		r.buf.Close()
	}
	for _, b := range m.passBufs {
		b.Close()
	}
	for _, bufs := range m.bufPool {
		for _, b := range bufs {
			b.Close()
		}
	}
	m.lib.Close()
	m.queue.Close()
	m.device.Close()
}

// Sync commits any open batch and blocks until every in-flight batch
// completes. Only after Sync are output tensor values safe to read; they
// remain valid until the next ReleaseActivations.
func (m *Metal) Sync() {
	start := time.Now()
	m.mu.Lock()
	open := m.openBatch
	m.openBatch = nil
	m.openCount = 0
	flight := m.inFlight
	m.inFlight = nil
	m.mu.Unlock()

	if open != nil {
		open.Commit()
		flight = append(flight, open)
	}
	for _, b := range flight {
		b.Wait()
		b.Close()
	}
	if len(flight) > 0 {
		m.trackOp("sync_wait", start)
	}
}

// ReleaseActivations syncs, recycles every buffer handed out since the
// previous call, and clears the activation registry. model.Forward calls
// this at the START of each pass — by then the caller must be done reading
// the previous pass's outputs (the sampler consumes logits between passes;
// nothing holds Metal-backed tensors across two Forward calls).
func (m *Metal) ReleaseActivations() {
	m.Sync()
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, b := range m.passBufs {
		m.bufPool[b.length] = append(m.bufPool[b.length], b)
	}
	m.passBufs = m.passBufs[:0]
	for k := range m.activation {
		delete(m.activation, k)
	}
}

func (m *Metal) batchFor() *Batch {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.openBatch == nil {
		m.openBatch = m.queue.BeginBatch()
		m.openCount = 0
	}
	return m.openBatch
}

func (m *Metal) afterEncode() {
	m.mu.Lock()
	m.openCount++
	if m.openCount < batchCommitEvery {
		m.mu.Unlock()
		return
	}
	b := m.openBatch
	m.openBatch = nil
	m.openCount = 0
	m.inFlight = append(m.inFlight, b)
	m.mu.Unlock()
	b.Commit()
}

// encode1D records a 1D dispatch onto the open batch, auto-committing
// every batchCommitEvery dispatches.
func (m *Metal) encode1D(pipeline *Pipeline, refs []BufRef, gridSize, threadgroupSize int) {
	m.batchFor().Encode1D(pipeline, refs, gridSize, threadgroupSize)
	m.afterEncode()
}

func (m *Metal) encodeTG2D(pipeline *Pipeline, refs []BufRef, tgX, tgY, tX, tY int) {
	m.batchFor().EncodeThreadgroups2D(pipeline, refs, tgX, tgY, tX, tY)
	m.afterEncode()
}

// RegisterWeightRegion wraps data — an entire mmap'd GGUF file's bytes
// (gguf.File.Raw()) — as zero-copy GPU buffer(s), so weight tensors inside
// bind by offset with no duplicate copy. Files beyond the device's
// MaxBufferLength (~9.6GB here vs our 10GB model file) are covered by
// OVERLAPPING page-aligned chunks stepping maxLen/2, so any tensor up to
// ~4.8GB lies wholly inside some chunk. Keep the mmap alive until Close.
func (m *Metal) RegisterWeightRegion(data []byte) error {
	if len(data) == 0 {
		return fmt.Errorf("metal: RegisterWeightRegion: empty region")
	}
	maxLen := m.device.MaxBufferLength()
	page := syscall.Getpagesize()

	step := maxLen / 2 / page * page
	if step == 0 {
		return fmt.Errorf("metal: RegisterWeightRegion: device max buffer length %d too small", maxLen)
	}

	for start := 0; ; start += step {
		end := start + maxLen
		if end > len(data) {
			end = len(data)
		}
		buf, err := m.device.NewBufferNoCopy(data[start:end])
		if err != nil {
			return err
		}
		m.mu.Lock()
		m.regions = append(m.regions, weightRegion{
			base: uintptr(unsafe.Pointer(&data[start])),
			size: end - start,
			buf:  buf,
		})
		m.mu.Unlock()
		if end == len(data) {
			return nil
		}
	}
}

// bufferForWeight binds a weight tensor: zero-copy region hit -> (region
// buffer, offset); otherwise upload once into the permanent weight cache.
// Only for weight-role tensors.
func (m *Metal) bufferForWeight(t tensor.Tensor) BufRef {
	if len(t.Data) == 0 {
		return BufRef{Buf: m.getBuffer(0)}
	}
	ptr := uintptr(unsafe.Pointer(&t.Data[0]))

	m.mu.Lock()
	defer m.mu.Unlock()
	for _, r := range m.regions {
		if ptr >= r.base && ptr+uintptr(len(t.Data)) <= r.base+uintptr(r.size) {
			return BufRef{Buf: r.buf, Off: int(ptr - r.base)}
		}
	}
	key := unsafe.Pointer(&t.Data[0])
	if buf, ok := m.weightCache[key]; ok {
		return BufRef{Buf: buf}
	}
	buf := m.mustBuffer(len(t.Data))
	copy(buf.Contents(), t.Data)
	m.weightCache[key] = buf
	return BufRef{Buf: buf}
}

// inputRef binds an activation input: if t was produced by an earlier op
// this pass, reuse its buffer directly (its values may not exist yet —
// queue ordering guarantees the producing dispatch runs first); otherwise
// t is CPU-produced (embeddings, test inputs) and is staged by copy into a
// fresh pool buffer. Never call for weights.
func (m *Metal) inputRef(t tensor.Tensor) BufRef {
	if len(t.Data) == 0 {
		return BufRef{Buf: m.getBuffer(0)}
	}
	key := unsafe.Pointer(&t.Data[0])
	m.mu.Lock()
	if buf, ok := m.activation[key]; ok {
		m.mu.Unlock()
		return BufRef{Buf: buf}
	}
	m.mu.Unlock()

	buf := m.getBuffer(len(t.Data))
	copy(buf.Contents(), t.Data)
	return BufRef{Buf: buf}
}

// outputTensor allocates a pool buffer for an op result and returns it
// with a tensor whose Data aliases the buffer memory directly — readable
// only after Sync — registered for zero-copy chaining via inputRef.
func (m *Metal) outputTensor(name string, shape []int, byteLen int) (BufRef, tensor.Tensor) {
	buf := m.getBuffer(byteLen)
	data := buf.Contents()
	t := tensor.Tensor{Name: name, Shape: shape, DType: gguf.TypeF32, Data: data}
	if len(data) > 0 {
		m.mu.Lock()
		m.activation[unsafe.Pointer(&data[0])] = buf
		m.mu.Unlock()
	}
	return BufRef{Buf: buf}, t
}

func (m *Metal) mustPipeline(name string) *Pipeline {
	m.mu.Lock()
	defer m.mu.Unlock()
	if p, ok := m.pipelines[name]; ok {
		return p
	}
	p, err := m.device.MakePipeline(m.lib, name)
	if err != nil {
		panic(fmt.Sprintf("metal: pipeline %q: %v", name, err))
	}
	m.pipelines[name] = p
	return p
}

// getBuffer hands out a pooled scratch buffer (stale contents — every op
// fully overwrites what it reads/writes) and tracks it for recycling at
// the next ReleaseActivations.
func (m *Metal) getBuffer(length int) *Buffer {
	m.mu.Lock()
	if bufs := m.bufPool[length]; len(bufs) > 0 {
		b := bufs[len(bufs)-1]
		m.bufPool[length] = bufs[:len(bufs)-1]
		m.passBufs = append(m.passBufs, b)
		m.mu.Unlock()
		return b
	}
	m.mu.Unlock()
	b := m.mustBuffer(length)
	m.mu.Lock()
	m.passBufs = append(m.passBufs, b)
	m.mu.Unlock()
	return b
}

func (m *Metal) mustBuffer(length int) *Buffer {
	buf, err := m.device.NewBuffer(length)
	if err != nil {
		panic(fmt.Sprintf("metal: %v", err))
	}
	return buf
}

// paramsBuffer packs small scalar kernel parameters (uint32/float32 fields,
// little-endian, matching the corresponding MSL struct's field order) into
// a pool buffer — MSL kernels take these as a `constant Params&` argument.
func (m *Metal) paramsBuffer(words ...uint32) *Buffer {
	data := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(data[i*4:], w)
	}
	buf := m.getBuffer(len(data))
	copy(buf.Contents(), data)
	return buf
}

func f32bits(f float32) uint32 { return math.Float32bits(f) }

// trackOp records one op invocation's wall time under name.
func (m *Metal) trackOp(name string, start time.Time) {
	d := time.Since(start)
	m.mu.Lock()
	st := m.opStats[name]
	if st == nil {
		st = &opStat{}
		m.opStats[name] = st
	}
	st.Count++
	st.Total += d
	m.mu.Unlock()
}

// ResetStats clears accumulated per-op timings.
func (m *Metal) ResetStats() {
	m.mu.Lock()
	m.opStats = make(map[string]*opStat)
	m.mu.Unlock()
}

// Stats returns a copy of accumulated per-op timings since ResetStats.
// With deferred encoding, per-op entries measure CPU-side encode time;
// "sync_wait" carries the actual GPU wait.
func (m *Metal) Stats() map[string]opStat {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make(map[string]opStat, len(m.opStats))
	for k, v := range m.opStats {
		out[k] = *v
	}
	return out
}

// ref wraps a whole Buffer as an offset-0 BufRef.
func ref(b *Buffer) BufRef { return BufRef{Buf: b} }

// Add computes a + b elementwise on the GPU.
func (m *Metal) Add(a, b tensor.Tensor) tensor.Tensor {
	defer m.trackOp("add", time.Now())
	n := len(a.Data) / 4
	if len(b.Data)/4 != n {
		panic(fmt.Sprintf("metal: Add: shape mismatch a=%v b=%v", a.Shape, b.Shape))
	}
	refA := m.inputRef(a)
	refB := m.inputRef(b)
	refOut, out := m.outputTensor(a.Name+".add", a.Shape, n*4)

	m.encode1D(m.mustPipeline("add_f32"), []BufRef{refA, refB, refOut}, n, 256)
	return out
}

// AddBias broadcasts bias (shape [outFeatures]) across every row of x
// (shape [seq, outFeatures]) on the GPU (kernels/elementwise.metal's
// add_bias_f32).
func (m *Metal) AddBias(x, bias tensor.Tensor) tensor.Tensor {
	defer m.trackOp("add_bias", time.Now())
	outFeatures := x.Shape[len(x.Shape)-1]
	n := len(x.Data) / 4
	if len(bias.Data)/4 != outFeatures {
		panic(fmt.Sprintf("metal: AddBias: shape mismatch x=%v bias=%v", x.Shape, bias.Shape))
	}
	refX := m.inputRef(x)
	refBias := m.bufferForWeight(bias)
	refOut, out := m.outputTensor(x.Name+".bias", x.Shape, n*4)

	bufParams := m.paramsBuffer(uint32(outFeatures))

	m.encode1D(m.mustPipeline("add_bias_f32"), []BufRef{refX, refBias, refOut, ref(bufParams)}, n, 256)
	return out
}

// Mul computes a * b elementwise on the GPU.
func (m *Metal) Mul(a, b tensor.Tensor) tensor.Tensor {
	defer m.trackOp("mul", time.Now())
	n := len(a.Data) / 4
	if len(b.Data)/4 != n {
		panic(fmt.Sprintf("metal: Mul: shape mismatch a=%v b=%v", a.Shape, b.Shape))
	}
	refA := m.inputRef(a)
	refB := m.inputRef(b)
	refOut, out := m.outputTensor(a.Name+".mul", a.Shape, n*4)

	m.encode1D(m.mustPipeline("mul_f32"), []BufRef{refA, refB, refOut}, n, 256)
	return out
}

// SiLU computes x * sigmoid(x) elementwise on the GPU.
func (m *Metal) SiLU(x tensor.Tensor) tensor.Tensor {
	defer m.trackOp("silu", time.Now())
	n := len(x.Data) / 4
	refX := m.inputRef(x)
	refOut, out := m.outputTensor(x.Name+".silu", x.Shape, n*4)

	m.encode1D(m.mustPipeline("silu_f32"), []BufRef{refX, refOut}, n, 256)
	return out
}

// SiLUMul computes silu(gate) * up elementwise in one fused dispatch
// (kernels/silu_mul.metal) — used by transformer.go's SwiGLU via optional
// interface (cpuref composes SiLU+Mul instead).
func (m *Metal) SiLUMul(gate, up tensor.Tensor) tensor.Tensor {
	defer m.trackOp("silu_mul", time.Now())
	n := len(gate.Data) / 4
	if len(up.Data)/4 != n {
		panic(fmt.Sprintf("metal: SiLUMul: shape mismatch gate=%v up=%v", gate.Shape, up.Shape))
	}
	refG := m.inputRef(gate)
	refU := m.inputRef(up)
	refOut, out := m.outputTensor(gate.Name+".silumul", gate.Shape, n*4)

	m.encode1D(m.mustPipeline("silu_mul_f32"), []BufRef{refG, refU, refOut}, n, 256)
	return out
}

// RMSNorm normalizes each row of x (shape [seq, hidden]) by its
// root-mean-square, then scales by weight (shape [hidden]). One 256-thread
// threadgroup per row (kernels/rmsnorm_reduce.metal).
func (m *Metal) RMSNorm(x, weight tensor.Tensor, eps float32) tensor.Tensor {
	defer m.trackOp("rmsnorm", time.Now())
	seq, hidden := x.Shape[0], x.Shape[1]
	refX := m.inputRef(x)
	refW := m.bufferForWeight(weight)
	refOut, out := m.outputTensor(x.Name+".norm", x.Shape, seq*hidden*4)

	bufParams := m.paramsBuffer(uint32(hidden), f32bits(eps))

	m.encodeTG2D(m.mustPipeline("rmsnorm_reduce_f32"), []BufRef{refX, refW, refOut, ref(bufParams)}, seq, 1, 256, 1)
	return out
}

// RoPE applies rotary position embeddings to x (shape [seq, heads,
// headDim]) using the HF "rotate_half" convention, matching
// internal/backend/cpuref.RoPE.
func (m *Metal) RoPE(x tensor.Tensor, positions []int, theta float32) tensor.Tensor {
	defer m.trackOp("rope", time.Now())
	seq, heads, headDim := x.Shape[0], x.Shape[1], x.Shape[2]
	refX := m.inputRef(x)
	refOut, out := m.outputTensor(x.Name+".rope", x.Shape, seq*heads*headDim*4)

	posI32 := make([]int32, len(positions))
	for i, p := range positions {
		posI32[i] = int32(p)
	}
	bufPos := m.getBuffer(len(posI32) * 4)
	if len(posI32) > 0 {
		dst := bufPos.Contents()
		src := unsafe.Slice((*byte)(unsafe.Pointer(&posI32[0])), len(posI32)*4)
		copy(dst, src)
	}

	bufParams := m.paramsBuffer(uint32(heads), uint32(headDim), f32bits(theta))

	m.encode1D(m.mustPipeline("rope_f32"), []BufRef{refX, ref(bufPos), refOut, ref(bufParams)}, seq*heads, 64)
	return out
}

// matmulTile matches kernels/matmul_tiled.metal's TILE constant.
const matmulTile = 16

// MatMul computes y = x @ w^T: x is [seq, in], w is [out, in], y is [seq,
// out]. Weight dtypes: F32 (vectorized tiled GEMM), Q8_0 (register-blocked
// in-kernel dequant), Q8_0T (block-transposed, hardware simdgroup-matrix
// MMA — the production path). Naive/superseded kernels stay in the
// sources as measured correctness baselines.
func (m *Metal) MatMul(x, w tensor.Tensor) tensor.Tensor {
	seq, in := x.Shape[0], x.Shape[1]
	outF, inW := w.Shape[0], w.Shape[1]
	defer m.trackOp(fmt.Sprintf("matmul_%s_%dx%d", gguf.TypeName(w.DType), outF, inW), time.Now())
	if inW != in {
		panic(fmt.Sprintf("metal: MatMul: shape mismatch x=%v w=%v", x.Shape, w.Shape))
	}
	refX := m.inputRef(x)
	refW := m.bufferForWeight(w)
	refOut, out := m.outputTensor(x.Name+".matmul", []int{seq, outF}, seq*outF*4)

	bufParams := m.paramsBuffer(uint32(in), uint32(outF), uint32(seq))

	switch w.DType {
	case gguf.TypeF32:
		tgX := (outF + matmulTile - 1) / matmulTile
		tgY := (seq + matmulTile - 1) / matmulTile
		m.encodeTG2D(m.mustPipeline("matmul_tiled_f32"), []BufRef{refX, refW, refOut, ref(bufParams)}, tgX, tgY, matmulTile, matmulTile)
	case gguf.TypeQ8_0:
		bTGX := (outF + 31) / 32
		bTGY := (seq + 31) / 32
		kernel := "matmul_q8_0_blocked_v2_f32"
		if in%32 != 0 {
			kernel = "matmul_q8_0_blocked_f32"
		}
		m.encodeTG2D(m.mustPipeline(kernel), []BufRef{refX, refW, refOut, ref(bufParams)}, bTGX, bTGY, 8, 8)
	case gguf.TypeQ8_0T:
		// Hardware simdgroup-matrix kernel (8x8 MMA units), 64-row
		// capacity tiles with 8-row-granular simdgroup idling
		// (kernels/matmul_q8_0t_simd.metal).
		bTGX := (outF + 31) / 32
		bTGY := (seq + 63) / 64
		// fp16 tiles + HALF accumulation (kernels/matmul_q8_0t_simd_h.metal;
		// quality-gated: cost ~3e-4 cosine vs fp32 accumulation, argmax
		// agreement unchanged). Four separate GEMM-tuning attempts on this
		// kernel have all regressed and were reverted — see
		// docs/architecture.md's "item 4" section: BK=64 deeper chunks
		// (~8% slower), BN=64 wide-N/8-accumulator (~11% slower),
		// double-buffered tiles (~15% slower, likely occupancy loss from
		// doubled threadgroup memory), and (in the ALU-kernel family,
		// pre-simdgroup_matrix) BM=64/TM=8 register blocking. Don't retry
		// any of these without new evidence (ideally real GPU
		// occupancy/register-spill profiling, not available in this
		// environment) — this kernel appears to be a genuine local
		// optimum for this hardware.
		m.encodeTG2D(m.mustPipeline("matmul_q8_0t_simd_h_f32"), []BufRef{refX, refW, refOut, ref(bufParams)}, bTGX, bTGY, 32, 8)
	default:
		panic(fmt.Sprintf("metal: MatMul: unsupported weight dtype %s", gguf.TypeName(w.DType)))
	}
	return out
}

// maxAttentionSeq matches kernels/attention.metal's MAX_SEQ constant (the
// naive fallback kernel's per-thread scores array size — which also drives
// its pipeline-compile time; see that file).
const maxAttentionSeq = 512

// Attention computes scaled dot-product attention with GQA head-grouping
// and mask-gated visibility, matching internal/backend/cpuref.Attention.
func (m *Metal) Attention(q, k, v tensor.Tensor, mask backend.AttentionMask) tensor.Tensor {
	defer m.trackOp("attention", time.Now())
	seq, qHeads, headDim := q.Shape[0], q.Shape[1], q.Shape[2]
	kvHeads := k.Shape[1]
	if seq > maxAttentionSeq {
		panic(fmt.Sprintf("metal: Attention: seq_len %d exceeds kernel limit %d (see kernels/attention.metal)", seq, maxAttentionSeq))
	}

	refQ := m.inputRef(q)
	refK := m.inputRef(k)
	refV := m.inputRef(v)

	maskFlat := make([]float32, seq*seq)
	for i := 0; i < seq; i++ {
		for j := 0; j < seq; j++ {
			if mask == nil || mask[i][j] {
				maskFlat[i*seq+j] = 1
			}
		}
	}
	bufMask := m.getBuffer(len(maskFlat) * 4)
	bufMask.WriteF32(maskFlat)

	refOut, out := m.outputTensor("attn", []int{seq, qHeads, headDim}, seq*qHeads*headDim*4)

	bufParams := m.paramsBuffer(uint32(seq), uint32(qHeads), uint32(kvHeads), uint32(headDim))

	if headDim == 128 && seq <= 512 {
		// One simdgroup per (query, head): register-only softmax, float4
		// dots (kernels/attention_simd.metal). headDim==128 covers both
		// LLaDA and Dream; the naive kernel is the general fallback.
		m.encode1D(m.mustPipeline("attention_simd_f32"), []BufRef{refQ, refK, refV, ref(bufMask), refOut, ref(bufParams)}, seq*qHeads*32, 32)
	} else {
		m.encode1D(m.mustPipeline("attention_f32"), []BufRef{refQ, refK, refV, ref(bufMask), refOut, ref(bufParams)}, seq*qHeads, 32)
	}
	return out
}

// LogitStats computes per-row softmax statistics (argmax, p1, p2, entropy)
// on the GPU for the given rows of a logits tensor produced THIS pass
// (kernels/logit_stats.metal) — the sampler's fast path, replacing Go-side
// full-vocab scans (~126K exp calls per masked position). Syncs before
// returning: results are immediately readable.
func (m *Metal) LogitStats(logits tensor.Tensor, rows []int) []backend.LogitStat {
	defer m.trackOp("logit_stats", time.Now())
	if len(rows) == 0 {
		return nil
	}
	vocab := logits.Shape[len(logits.Shape)-1]

	refL := m.inputRef(logits)

	rowsI32 := make([]int32, len(rows))
	for i, r := range rows {
		rowsI32[i] = int32(r)
	}
	bufRows := m.getBuffer(len(rowsI32) * 4)
	copy(bufRows.Contents(), unsafe.Slice((*byte)(unsafe.Pointer(&rowsI32[0])), len(rowsI32)*4))

	bufOut := m.getBuffer(len(rows) * 16) // {uint32, float32 x3} per row
	bufParams := m.paramsBuffer(uint32(vocab))

	m.encodeTG2D(m.mustPipeline("logit_stats_f32"), []BufRef{refL, ref(bufRows), ref(bufOut), ref(bufParams)}, len(rows), 1, 256, 1)
	m.Sync()

	raw := bufOut.Contents()
	stats := make([]backend.LogitStat, len(rows))
	for i := range stats {
		o := raw[i*16:]
		stats[i] = backend.LogitStat{
			Argmax:  int(binary.LittleEndian.Uint32(o)),
			P1:      math.Float32frombits(binary.LittleEndian.Uint32(o[4:])),
			P2:      math.Float32frombits(binary.LittleEndian.Uint32(o[8:])),
			Entropy: math.Float32frombits(binary.LittleEndian.Uint32(o[12:])),
		}
	}
	return stats
}

// GatherRows extracts len(indices) arbitrary rows from src (row length
// rowFloats floats) into a compact tensor, entirely on-device (deferred,
// no Sync) — see kernels/gather_rows.metal. Used by model.ForwardRows'
// optional fast path (gatherBackend) to avoid the mid-pass CPU sync a
// plain Go-slice gather needs.
func (m *Metal) GatherRows(src tensor.Tensor, indices []int, rowFloats int) tensor.Tensor {
	defer m.trackOp("gather_rows", time.Now())
	refSrc := m.inputRef(src)

	idx32 := make([]int32, len(indices))
	for i, v := range indices {
		idx32[i] = int32(v)
	}
	bufIdx := m.getBuffer(len(idx32) * 4)
	if len(idx32) > 0 {
		copy(bufIdx.Contents(), unsafe.Slice((*byte)(unsafe.Pointer(&idx32[0])), len(idx32)*4))
	}

	refOut, out := m.outputTensor("gathered", []int{len(indices), rowFloats}, len(indices)*rowFloats*4)
	bufParams := m.paramsBuffer(uint32(rowFloats), uint32(len(indices)))

	m.encode1D(m.mustPipeline("gather_rows_f32"), []BufRef{refSrc, ref(bufIdx), refOut, ref(bufParams)}, len(indices)*rowFloats, 256)
	return out
}
