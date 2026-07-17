package gguf

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

// decoder is a bounds-checked little-endian cursor over a GGUF byte buffer.
type decoder struct {
	data []byte
	off  int
}

func (d *decoder) need(n int) error {
	if n < 0 || d.off+n > len(d.data) {
		return io.ErrUnexpectedEOF
	}
	return nil
}

func (d *decoder) u8() (uint8, error) {
	if err := d.need(1); err != nil {
		return 0, err
	}
	v := d.data[d.off]
	d.off++
	return v, nil
}

func (d *decoder) u16() (uint16, error) {
	if err := d.need(2); err != nil {
		return 0, err
	}
	v := binary.LittleEndian.Uint16(d.data[d.off:])
	d.off += 2
	return v, nil
}

func (d *decoder) u32() (uint32, error) {
	if err := d.need(4); err != nil {
		return 0, err
	}
	v := binary.LittleEndian.Uint32(d.data[d.off:])
	d.off += 4
	return v, nil
}

func (d *decoder) u64() (uint64, error) {
	if err := d.need(8); err != nil {
		return 0, err
	}
	v := binary.LittleEndian.Uint64(d.data[d.off:])
	d.off += 8
	return v, nil
}

func (d *decoder) i8() (int8, error)   { v, err := d.u8(); return int8(v), err }
func (d *decoder) i16() (int16, error) { v, err := d.u16(); return int16(v), err }
func (d *decoder) i32() (int32, error) { v, err := d.u32(); return int32(v), err }
func (d *decoder) i64() (int64, error) { v, err := d.u64(); return int64(v), err }

func (d *decoder) f32() (float32, error) {
	v, err := d.u32()
	return math.Float32frombits(v), err
}

func (d *decoder) f64() (float64, error) {
	v, err := d.u64()
	return math.Float64frombits(v), err
}

func (d *decoder) str() (string, error) {
	n, err := d.u64()
	if err != nil {
		return "", err
	}
	if err := d.need(int(n)); err != nil {
		return "", err
	}
	s := string(d.data[d.off : d.off+int(n)])
	d.off += int(n)
	return s, nil
}

// readValue decodes a single metadata value of the given wire type. Array
// values recurse, since GGUF permits (rarely used) nested arrays.
func (d *decoder) readValue(vt ValueType) (any, error) {
	switch vt {
	case ValueUint8:
		return d.u8()
	case ValueInt8:
		return d.i8()
	case ValueUint16:
		return d.u16()
	case ValueInt16:
		return d.i16()
	case ValueUint32:
		return d.u32()
	case ValueInt32:
		return d.i32()
	case ValueFloat32:
		return d.f32()
	case ValueBool:
		v, err := d.u8()
		return v != 0, err
	case ValueString:
		return d.str()
	case ValueUint64:
		return d.u64()
	case ValueInt64:
		return d.i64()
	case ValueFloat64:
		return d.f64()
	case ValueArray:
		elemType, err := d.u32()
		if err != nil {
			return nil, err
		}
		n, err := d.u64()
		if err != nil {
			return nil, err
		}
		arr := make([]any, n)
		for i := range arr {
			v, err := d.readValue(ValueType(elemType))
			if err != nil {
				return nil, fmt.Errorf("array elem %d: %w", i, err)
			}
			arr[i] = v
		}
		return arr, nil
	default:
		return nil, fmt.Errorf("unknown gguf value type %d", vt)
	}
}

// toUint64 coerces any of GGUF's integer/float KV value types to uint64,
// since different writers use different integer widths for the same
// logically-integer field (e.g. general.alignment as uint32 vs uint64).
func toUint64(v any) uint64 {
	switch x := v.(type) {
	case uint8:
		return uint64(x)
	case int8:
		return uint64(x)
	case uint16:
		return uint64(x)
	case int16:
		return uint64(x)
	case uint32:
		return uint64(x)
	case int32:
		return uint64(x)
	case uint64:
		return x
	case int64:
		return uint64(x)
	case float32:
		return uint64(x)
	case float64:
		return uint64(x)
	default:
		return 0
	}
}
