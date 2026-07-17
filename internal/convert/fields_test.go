package convert

import "testing"

func TestLLaDAGGUFName(t *testing.T) {
	cases := map[string]string{
		"model.transformer.wte.weight":                "token_embd.weight",
		"model.transformer.ln_f.weight":               "output_norm.weight",
		"model.transformer.ff_out.weight":             "output.weight",
		"model.transformer.blocks.0.attn_norm.weight": "blk.0.attn_norm.weight",
		"model.transformer.blocks.5.q_proj.weight":    "blk.5.attn_q.weight",
		"model.transformer.blocks.31.ff_proj.weight":  "blk.31.ffn_gate.weight",
		"model.transformer.blocks.31.up_proj.weight":  "blk.31.ffn_up.weight",
		"model.transformer.blocks.31.ff_out.weight":   "blk.31.ffn_down.weight",
	}
	for hf, want := range cases {
		got, err := lladaGGUFName(hf)
		if err != nil {
			t.Errorf("lladaGGUFName(%q) error: %v", hf, err)
			continue
		}
		if got != want {
			t.Errorf("lladaGGUFName(%q) = %q, want %q", hf, got, want)
		}
	}
}

func TestLLaDAGGUFNameRejectsUnknown(t *testing.T) {
	if _, err := lladaGGUFName("model.transformer.blocks.0.mystery_field.weight"); err == nil {
		t.Error("expected error for unknown field")
	}
	if _, err := lladaGGUFName("totally.unrelated.tensor"); err == nil {
		t.Error("expected error for unrecognized tensor name")
	}
}

func TestDreamGGUFName(t *testing.T) {
	cases := map[string]string{
		"model.embed_tokens.weight":                       "token_embd.weight",
		"model.norm.weight":                               "output_norm.weight",
		"lm_head.weight":                                  "output.weight",
		"model.layers.0.input_layernorm.weight":           "blk.0.attn_norm.weight",
		"model.layers.0.self_attn.q_proj.weight":          "blk.0.attn_q.weight",
		"model.layers.0.self_attn.q_proj.bias":            "blk.0.attn_q.bias",
		"model.layers.0.self_attn.k_proj.weight":          "blk.0.attn_k.weight",
		"model.layers.0.self_attn.k_proj.bias":            "blk.0.attn_k.bias",
		"model.layers.0.self_attn.v_proj.weight":          "blk.0.attn_v.weight",
		"model.layers.0.self_attn.v_proj.bias":            "blk.0.attn_v.bias",
		"model.layers.0.self_attn.o_proj.weight":          "blk.0.attn_output.weight",
		"model.layers.27.post_attention_layernorm.weight": "blk.27.ffn_norm.weight",
		"model.layers.27.mlp.gate_proj.weight":            "blk.27.ffn_gate.weight",
		"model.layers.27.mlp.up_proj.weight":              "blk.27.ffn_up.weight",
		"model.layers.27.mlp.down_proj.weight":            "blk.27.ffn_down.weight",
	}
	for hf, want := range cases {
		got, err := dreamGGUFName(hf)
		if err != nil {
			t.Errorf("dreamGGUFName(%q) error: %v", hf, err)
			continue
		}
		if got != want {
			t.Errorf("dreamGGUFName(%q) = %q, want %q", hf, got, want)
		}
	}
}

func TestDreamGGUFNameRejectsUnknown(t *testing.T) {
	if _, err := dreamGGUFName("model.layers.0.mystery.weight"); err == nil {
		t.Error("expected error for unknown field")
	}
	if _, err := dreamGGUFName("model.layers.0.self_attn.q_proj.mystery_suffix"); err == nil {
		t.Error("expected error for unexpected suffix")
	}
	if _, err := dreamGGUFName("totally.unrelated.tensor"); err == nil {
		t.Error("expected error for unrecognized tensor name")
	}
}
