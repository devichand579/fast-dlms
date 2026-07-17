package model

import "github.com/devichand579/fast-dlms/internal/backend"

// FullBidirectional returns a mask where every position may attend to every
// other position.
//
// Confirmed against GSAI-ML/LLaDA-8B-Instruct's actual modeling_llada.py
// (see docs/architecture.md): every attention call hardcodes
// `is_causal=False` ("Modify: MDM set causal to False"), and the model
// explicitly asserts it does not support any KV cache. LLaDA's block-based
// generation schedule controls commit *order* only — attention itself is
// unconditionally full bidirectional every step, with no block-causal
// masking at all. This is the correct mask for both LLaDA and Dream, not a
// placeholder pending verification.
func FullBidirectional(seq int) backend.AttentionMask {
	m := make(backend.AttentionMask, seq)
	for i := range m {
		row := make([]bool, seq)
		for j := range row {
			row[j] = true
		}
		m[i] = row
	}
	return m
}
