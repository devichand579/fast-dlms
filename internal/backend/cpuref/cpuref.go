// Package cpuref implements backend.Backend in pure, unoptimized Go fp32.
// It is the Phase 1 correctness reference: every other backend (Metal,
// quantized) is validated by diffing against this one (see
// docs/architecture.md). Nothing here needs to be fast — clarity and
// obvious correctness matter more.
package cpuref

import (
	"fmt"
	"math"

	"github.com/devichand579/fast-dlms/internal/backend"
	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/tensor"
)

// CPURef is a stateless backend.Backend implementation.
type CPURef struct{}

var _ backend.Backend = CPURef{}

// RMSNorm normalizes each row of x (shape [seq, hidden]) by its root-mean-
// square, then scales by weight (shape [hidden]).
func (CPURef) RMSNorm(x, weight tensor.Tensor, eps float32) tensor.Tensor {
	seq, hidden := x.Shape[0], x.Shape[1]
	xd, wd := x.F32(), weight.F32()
	out := make([]float32, seq*hidden)
	for s := 0; s < seq; s++ {
		base := s * hidden
		var sumSq float32
		for h := 0; h < hidden; h++ {
			v := xd[base+h]
			sumSq += v * v
		}
		meanSq := sumSq / float32(hidden)
		inv := float32(1.0 / math.Sqrt(float64(meanSq+eps)))
		for h := 0; h < hidden; h++ {
			out[base+h] = xd[base+h] * inv * wd[h]
		}
	}
	return tensor.NewF32(x.Name+".norm", x.Shape, out)
}

// MatMul computes y = x @ w^T: x is [seq, in], w is [out, in] (PyTorch
// nn.Linear.weight / GGUF convention), y is [seq, out]. w may be F32 or
// Q8_0 (dequantized on the fly) — this keeps cpuref usable as the
// correctness reference for Metal's quantized matmul kernel too (see
// docs/architecture.md Phase 4), not just the F32 path.
func (CPURef) MatMul(x, w tensor.Tensor) tensor.Tensor {
	seq, in := x.Shape[0], x.Shape[1]
	outF, inW := w.Shape[0], w.Shape[1]
	if inW != in {
		panic(fmt.Sprintf("cpuref: MatMul shape mismatch: x=%v w=%v", x.Shape, w.Shape))
	}
	xd := x.F32()
	var wd []float32
	switch w.DType {
	case gguf.TypeF32:
		wd = w.F32()
	case gguf.TypeQ8_0:
		wd = gguf.DecodeQ8_0(w.Data)
	case gguf.TypeQ8_0T:
		wd = gguf.DecodeQ8_0T(w.Data, outF, inW)
	default:
		panic(fmt.Sprintf("cpuref: MatMul: unsupported weight dtype %s", gguf.TypeName(w.DType)))
	}
	out := make([]float32, seq*outF)
	for s := 0; s < seq; s++ {
		xBase := s * in
		for o := 0; o < outF; o++ {
			wBase := o * in
			var acc float32
			for i := 0; i < in; i++ {
				acc += xd[xBase+i] * wd[wBase+i]
			}
			out[s*outF+o] = acc
		}
	}
	return tensor.NewF32(x.Name+".matmul", []int{seq, outF}, out)
}

// RoPE applies rotary position embeddings to x (shape [seq, heads,
// headDim]) using the HF "rotate_half" convention (split-half, not
// interleaved pairs) — the convention Llama/Qwen2.5 reference
// implementations use, which is what LLaDA/Dream's golden-reference dumps
// will be validated against (docs/architecture.md Phase 1).
func (CPURef) RoPE(x tensor.Tensor, positions []int, theta float32) tensor.Tensor {
	seq, heads, headDim := x.Shape[0], x.Shape[1], x.Shape[2]
	half := headDim / 2
	in := x.F32()
	out := make([]float32, len(in))

	freqs := make([]float64, half)
	for i := 0; i < half; i++ {
		freqs[i] = math.Pow(float64(theta), -2*float64(i)/float64(headDim))
	}

	for s := 0; s < seq; s++ {
		pos := float64(positions[s])
		for h := 0; h < heads; h++ {
			base := (s*heads + h) * headDim
			for i := 0; i < half; i++ {
				angle := pos * freqs[i]
				cosA := float32(math.Cos(angle))
				sinA := float32(math.Sin(angle))
				x1 := in[base+i]
				x2 := in[base+half+i]
				out[base+i] = x1*cosA - x2*sinA
				out[base+half+i] = x2*cosA + x1*sinA
			}
		}
	}
	return tensor.NewF32(x.Name+".rope", x.Shape, out)
}

// Attention computes scaled dot-product attention. q is [seq, qHeads,
// headDim]; k, v are [seq, kvHeads, headDim] with qHeads a multiple of
// kvHeads (GQA — query head h reads kv head h/(qHeads/kvHeads)). mask[i][j]
// gates whether query i may attend to key j; nil means unrestricted.
func (CPURef) Attention(q, k, v tensor.Tensor, mask backend.AttentionMask) tensor.Tensor {
	seq, qHeads, headDim := q.Shape[0], q.Shape[1], q.Shape[2]
	kvHeads := k.Shape[1]
	group := qHeads / kvHeads
	qd, kd, vd := q.F32(), k.F32(), v.F32()
	out := make([]float32, seq*qHeads*headDim)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	scores := make([]float32, seq)
	allowed := make([]bool, seq)

	for h := 0; h < qHeads; h++ {
		kvh := h / group
		for i := 0; i < seq; i++ {
			qBase := (i*qHeads + h) * headDim
			maxScore := float32(math.Inf(-1))
			for j := 0; j < seq; j++ {
				ok := mask == nil || mask[i][j]
				allowed[j] = ok
				if !ok {
					continue
				}
				kBase := (j*kvHeads + kvh) * headDim
				var dot float32
				for d := 0; d < headDim; d++ {
					dot += qd[qBase+d] * kd[kBase+d]
				}
				dot *= scale
				scores[j] = dot
				if dot > maxScore {
					maxScore = dot
				}
			}

			var sum float32
			for j := 0; j < seq; j++ {
				if !allowed[j] {
					continue
				}
				e := float32(math.Exp(float64(scores[j] - maxScore)))
				scores[j] = e
				sum += e
			}

			oBase := (i*qHeads + h) * headDim
			for d := 0; d < headDim; d++ {
				var acc float32
				for j := 0; j < seq; j++ {
					if !allowed[j] {
						continue
					}
					vBase := (j*kvHeads + kvh) * headDim
					acc += scores[j] * vd[vBase+d]
				}
				out[oBase+d] = acc / sum
			}
		}
	}
	return tensor.NewF32("attn", []int{seq, qHeads, headDim}, out)
}

// SiLU computes x * sigmoid(x) elementwise.
func (CPURef) SiLU(x tensor.Tensor) tensor.Tensor {
	in := x.F32()
	out := make([]float32, len(in))
	for i, v := range in {
		out[i] = v / (1 + float32(math.Exp(float64(-v))))
	}
	return tensor.NewF32(x.Name+".silu", x.Shape, out)
}

// Add computes a + b elementwise.
func (CPURef) Add(a, b tensor.Tensor) tensor.Tensor {
	ad, bd := a.F32(), b.F32()
	out := make([]float32, len(ad))
	for i := range ad {
		out[i] = ad[i] + bd[i]
	}
	return tensor.NewF32(a.Name+".add", a.Shape, out)
}

// AddBias broadcasts bias (shape [outFeatures]) across every row of x
// (shape [seq, outFeatures]).
func (CPURef) AddBias(x, bias tensor.Tensor) tensor.Tensor {
	seq, outFeatures := x.Shape[0], x.Shape[1]
	xd, bd := x.F32(), bias.F32()
	out := make([]float32, seq*outFeatures)
	for s := 0; s < seq; s++ {
		base := s * outFeatures
		for f := 0; f < outFeatures; f++ {
			out[base+f] = xd[base+f] + bd[f]
		}
	}
	return tensor.NewF32(x.Name+".bias", x.Shape, out)
}

// Mul computes a * b elementwise.
func (CPURef) Mul(a, b tensor.Tensor) tensor.Tensor {
	ad, bd := a.F32(), b.F32()
	out := make([]float32, len(ad))
	for i := range ad {
		out[i] = ad[i] * bd[i]
	}
	return tensor.NewF32(a.Name+".mul", a.Shape, out)
}
