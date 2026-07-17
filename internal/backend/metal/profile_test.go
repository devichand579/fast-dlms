//go:build darwin && arm64

package metal

import (
	"fmt"
	"testing"
	"time"

	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// Real GSAI-ML/LLaDA-8B-Instruct dimensions (see docs/architecture.md /
// config.json, fetched 2026-07-14).
const (
	profHidden  = 4096
	profFFN     = 12288
	profHeads   = 32
	profKVHeads = 32
	profHeadDim = 128
	profSeq     = 28
	profVocab   = 126464
	profReps    = 5
)

func randF32(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32((i%211)-105) * 0.01
	}
	return out
}

func timeIt(f func()) time.Duration {
	t0 := time.Now()
	f()
	return time.Since(t0)
}

// avgColdMatMul times MatMul against profReps DISTINCT freshly-generated
// weight tensors (never reused across reps), matching how every layer in
// a real forward pass uploads its own never-before-seen weights — a
// benchmark that reused one weight tensor across reps would only pay the
// upload cost once and badly understate real per-layer cost. Weight
// generation (and Q8_0 encoding) happens before timing starts, so only the
// MatMul call itself is measured.
func avgColdMatMul(m *Metal, x tensor.Tensor, outF, inF int, quantized bool) time.Duration {
	weights := make([]tensor.Tensor, profReps)
	for i := range weights {
		wf := randF32(outF * inF)
		if quantized {
			weights[i] = tensor.New(fmt.Sprintf("w%d", i), []int{outF, inF}, gguf.TypeQ8_0, gguf.EncodeQ8_0(wf))
		} else {
			weights[i] = tensor.NewF32(fmt.Sprintf("w%d", i), []int{outF, inF}, wf)
		}
	}
	var total time.Duration
	for _, w := range weights {
		total += timeIt(func() { m.MatMul(x, w) })
	}
	return total / profReps
}

// warmMatMul times profReps calls reusing the SAME weight tensor — the
// weightCache hit path, matching sampler.Generate()'s later Forward()
// calls in a multi-step denoising loop reusing one model.Weights.
func warmMatMul(m *Metal, x, w tensor.Tensor) time.Duration {
	var total time.Duration
	for i := 0; i < profReps; i++ {
		total += timeIt(func() { m.MatMul(x, w) })
	}
	return total / profReps
}

// TestProfileRealModelShapes times each backend op in isolation at the
// real LLaDA-8B's actual tensor sizes, to find which op actually dominates
// a forward pass's wall time instead of guessing at further optimizations.
// Reports both cold (fresh weight, matching every layer within one pass)
// and warm (cached weight, matching later calls in a multi-step generation
// loop) where relevant, then projects a full-pass total from the per-op
// costs and compares it to previously-measured real forward-pass times
// (docs/architecture.md's benchmark log / recent conversation history).
func TestProfileRealModelShapes(t *testing.T) {
	m := newTestMetal(t)

	x := tensor.NewF32("x", []int{profSeq, profHidden}, randF32(profSeq*profHidden))
	xFFN := tensor.NewF32("xffn", []int{profSeq, profFFN}, randF32(profSeq*profFFN))

	// RMSNorm (2 per layer + 1 final = 65 calls in a 32-layer pass)
	rmsW := tensor.NewF32("rmsW", []int{profHidden}, randF32(profHidden))
	rmsCold := timeIt(func() { m.RMSNorm(x, rmsW, 1e-5) })
	rmsWarm := warmMatMulLikeRMSNorm(m, x, rmsW)
	t.Logf("RMSNorm         cold(1st)=%-12s warm(cached)=%-12s", rmsCold, rmsWarm)

	// MatMul F32, attn-sized [hidden,hidden] (4 per layer: q,k,v,out = 128 calls)
	attnCold := avgColdMatMul(m, x, profHidden, profHidden, false)
	attnWarmW := tensor.NewF32("attnWarmW", []int{profHidden, profHidden}, randF32(profHidden*profHidden))
	attnWarm := warmMatMul(m, x, attnWarmW)
	t.Logf("MatMul attn F32 cold(avg)=%-12s warm(avg)=%-12s", attnCold, attnWarm)

	// MatMul F32, ffn up-sized [ffn,hidden] (2 per layer: gate,up = 64 calls)
	ffnUpCold := avgColdMatMul(m, x, profFFN, profHidden, false)
	ffnUpWarmW := tensor.NewF32("ffnUpWarmW", []int{profFFN, profHidden}, randF32(profFFN*profHidden))
	ffnUpWarm := warmMatMul(m, x, ffnUpWarmW)
	t.Logf("MatMul ffnUp F32 cold(avg)=%-12s warm(avg)=%-12s", ffnUpCold, ffnUpWarm)

	// MatMul F32, ffn down-sized [hidden,ffn] (1 per layer = 32 calls)
	ffnDownCold := avgColdMatMul(m, xFFN, profHidden, profFFN, false)
	ffnDownWarmW := tensor.NewF32("ffnDownWarmW", []int{profHidden, profFFN}, randF32(profHidden*profFFN))
	ffnDownWarm := warmMatMul(m, xFFN, ffnDownWarmW)
	t.Logf("MatMul ffnDown F32 cold(avg)=%-12s warm(avg)=%-12s", ffnDownCold, ffnDownWarm)

	// MatMul F32, output projection [vocab,hidden] (1 per pass)
	outW := tensor.NewF32("outW", []int{profVocab, profHidden}, randF32(profVocab*profHidden))
	outCold := timeIt(func() { m.MatMul(x, outW) })
	t.Logf("MatMul output F32 cold(1st)=%-12s", outCold)

	// MatMul Q8_0, attn-sized
	attnQ8Cold := avgColdMatMul(m, x, profHidden, profHidden, true)
	attnQ8WarmW := tensor.New("attnQ8WarmW", []int{profHidden, profHidden}, gguf.TypeQ8_0, gguf.EncodeQ8_0(randF32(profHidden*profHidden)))
	attnQ8Warm := warmMatMul(m, x, attnQ8WarmW)
	t.Logf("MatMul attn Q8_0 cold(avg)=%-12s warm(avg)=%-12s", attnQ8Cold, attnQ8Warm)

	// MatMul Q8_0, ffn up-sized
	ffnUpQ8Cold := avgColdMatMul(m, x, profFFN, profHidden, true)
	ffnUpQ8WarmW := tensor.New("ffnUpQ8WarmW", []int{profFFN, profHidden}, gguf.TypeQ8_0, gguf.EncodeQ8_0(randF32(profFFN*profHidden)))
	ffnUpQ8Warm := warmMatMul(m, x, ffnUpQ8WarmW)
	t.Logf("MatMul ffnUp Q8_0 cold(avg)=%-12s warm(avg)=%-12s", ffnUpQ8Cold, ffnUpQ8Warm)

	// MatMul Q8_0, ffn down-sized
	ffnDownQ8Cold := avgColdMatMul(m, xFFN, profHidden, profFFN, true)
	ffnDownQ8WarmW := tensor.New("ffnDownQ8WarmW", []int{profHidden, profFFN}, gguf.TypeQ8_0, gguf.EncodeQ8_0(randF32(profHidden*profFFN)))
	ffnDownQ8Warm := warmMatMul(m, xFFN, ffnDownQ8WarmW)
	t.Logf("MatMul ffnDown Q8_0 cold(avg)=%-12s warm(avg)=%-12s", ffnDownQ8Cold, ffnDownQ8Warm)

	// RoPE (2 per layer = 64 calls) — no weight parameter, only pipeline
	// compile is a one-time cost.
	xh := tensor.NewF32("xh", []int{profSeq, profHeads, profHeadDim}, randF32(profSeq*profHeads*profHeadDim))
	positions := make([]int, profSeq)
	for i := range positions {
		positions[i] = i
	}
	ropeCold := timeIt(func() { m.RoPE(xh, positions, 500000) })
	var ropeWarm time.Duration
	for i := 0; i < profReps; i++ {
		ropeWarm += timeIt(func() { m.RoPE(xh, positions, 500000) })
	}
	ropeWarm /= profReps
	t.Logf("RoPE            cold(1st)=%-12s steady(avg)=%-12s", ropeCold, ropeWarm)

	// Attention (1 per layer = 32 calls)
	q := tensor.NewF32("q", []int{profSeq, profHeads, profHeadDim}, randF32(profSeq*profHeads*profHeadDim))
	k := tensor.NewF32("k", []int{profSeq, profKVHeads, profHeadDim}, randF32(profSeq*profKVHeads*profHeadDim))
	v := tensor.NewF32("v", []int{profSeq, profKVHeads, profHeadDim}, randF32(profSeq*profKVHeads*profHeadDim))
	attnOpCold := timeIt(func() { m.Attention(q, k, v, nil) })
	var attnOpWarm time.Duration
	for i := 0; i < profReps; i++ {
		attnOpWarm += timeIt(func() { m.Attention(q, k, v, nil) })
	}
	attnOpWarm /= profReps
	t.Logf("Attention       cold(1st)=%-12s steady(avg)=%-12s", attnOpCold, attnOpWarm)

	// SiLU (1 per layer = 32 calls)
	siluCold := timeIt(func() { m.SiLU(xFFN) })
	var siluWarm time.Duration
	for i := 0; i < profReps; i++ {
		siluWarm += timeIt(func() { m.SiLU(xFFN) })
	}
	siluWarm /= profReps
	t.Logf("SiLU            cold(1st)=%-12s steady(avg)=%-12s", siluCold, siluWarm)

	// Mul (1 per layer = 32 calls)
	mulA := tensor.NewF32("mulA", []int{profSeq, profFFN}, randF32(profSeq*profFFN))
	mulB := tensor.NewF32("mulB", []int{profSeq, profFFN}, randF32(profSeq*profFFN))
	mulCold := timeIt(func() { m.Mul(mulA, mulB) })
	var mulWarm time.Duration
	for i := 0; i < profReps; i++ {
		mulWarm += timeIt(func() { m.Mul(mulA, mulB) })
	}
	mulWarm /= profReps
	t.Logf("Mul             cold(1st)=%-12s steady(avg)=%-12s", mulCold, mulWarm)

	// Add (2 per layer = 64 calls)
	addA := tensor.NewF32("addA", []int{profSeq, profHidden}, randF32(profSeq*profHidden))
	addB := tensor.NewF32("addB", []int{profSeq, profHidden}, randF32(profSeq*profHidden))
	addCold := timeIt(func() { m.Add(addA, addB) })
	var addWarm time.Duration
	for i := 0; i < profReps; i++ {
		addWarm += timeIt(func() { m.Add(addA, addB) })
	}
	addWarm /= profReps
	t.Logf("Add             cold(1st)=%-12s steady(avg)=%-12s", addCold, addWarm)

	// Project a full 32-layer pass using steady-state ("warm pipeline,
	// cold weight" for MatMul/RMSNorm, "steady" for the rest) per-op costs
	// -- this is what every layer past the first actually pays.
	projected := 32*(2*rmsWarm+4*attnWarm+2*ropeWarm+attnOpWarm+2*ffnUpWarm+ffnDownWarm+siluWarm+mulWarm+2*addWarm) + rmsWarm + outCold
	t.Logf("PROJECTED F32 total (32 layers, steady-state per-op costs): %s", projected)

	projectedQ8 := 32*(2*rmsWarm+4*attnQ8Warm+2*ropeWarm+attnOpWarm+2*ffnUpQ8Warm+ffnDownQ8Warm+siluWarm+mulWarm+2*addWarm) + rmsWarm + outCold
	t.Logf("PROJECTED Q8_0 total (32 layers, steady-state per-op costs): %s", projectedQ8)
}

func warmMatMulLikeRMSNorm(m *Metal, x, w tensor.Tensor) time.Duration {
	var total time.Duration
	for i := 0; i < profReps; i++ {
		total += timeIt(func() { m.RMSNorm(x, w, 1e-5) })
	}
	return total / profReps
}
