package gguf

import "testing"

func TestFloat16RoundTrip(t *testing.T) {
	vals := []float32{1.0, 0.5, 2.25, 100.0, 0.0009765625, 65504, 0}
	for _, v := range vals {
		bits := float32ToFloat16Bits(v)
		got := float16BitsToFloat32(bits)
		// fp16 has ~3 decimal digits of precision; allow proportionate error.
		tol := v * 1e-3
		if tol < 1e-6 {
			tol = 1e-6
		}
		d := got - v
		if d < 0 {
			d = -d
		}
		if d > tol {
			t.Errorf("float16 round trip: %v -> bits 0x%04x -> %v (diff %v > tol %v)", v, bits, got, d, tol)
		}
	}
}

func TestEncodeDecodeQ8_0RoundTrip(t *testing.T) {
	values := make([]float32, 64) // 2 blocks
	for i := range values {
		values[i] = float32(i%17-8) * 0.37
	}

	packed := EncodeQ8_0(values)
	if len(packed) != 2*34 {
		t.Fatalf("len(packed) = %d, want %d", len(packed), 2*34)
	}

	decoded := DecodeQ8_0(packed)
	if len(decoded) != len(values) {
		t.Fatalf("len(decoded) = %d, want %d", len(decoded), len(values))
	}

	// Q8_0 quantizes to 127 levels per block scaled by that block's max
	// absolute value, so expect small but nonzero error proportional to
	// each block's own scale.
	for b := 0; b < 2; b++ {
		var maxAbs float32
		for _, v := range values[b*32 : (b+1)*32] {
			a := v
			if a < 0 {
				a = -a
			}
			if a > maxAbs {
				maxAbs = a
			}
		}
		tol := maxAbs / 127.0 * 1.01 // one quantization step, plus fp16 slack
		for i := b * 32; i < (b+1)*32; i++ {
			d := decoded[i] - values[i]
			if d < 0 {
				d = -d
			}
			if d > tol {
				t.Errorf("decoded[%d] = %v, want ~%v (diff %v > tol %v)", i, decoded[i], values[i], d, tol)
			}
		}
	}
}

func TestEncodeQ8_0AllZeroBlock(t *testing.T) {
	values := make([]float32, 32)
	packed := EncodeQ8_0(values)
	decoded := DecodeQ8_0(packed)
	for i, v := range decoded {
		if v != 0 {
			t.Errorf("decoded[%d] = %v, want 0", i, v)
		}
	}
}

func TestEncodeQ8_0PanicsOnBadLength(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Error("EncodeQ8_0(non-multiple-of-32) did not panic")
		}
	}()
	EncodeQ8_0(make([]float32, 31))
}

func TestEncodeDecodeQ8_0TMatchesQ8_0(t *testing.T) {
	const rows, cols = 5, 96
	values := make([]float32, rows*cols)
	for i := range values {
		values[i] = float32(i%31-15) * 0.21
	}
	// Same quantization, different block order: decoding each layout must
	// give identical values.
	viaT := DecodeQ8_0T(EncodeQ8_0T(values, rows, cols), rows, cols)
	via0 := DecodeQ8_0(EncodeQ8_0(values))
	for i := range via0 {
		if viaT[i] != via0[i] {
			t.Fatalf("[%d]: Q8_0T=%v Q8_0=%v (must be identical)", i, viaT[i], via0[i])
		}
	}
}
