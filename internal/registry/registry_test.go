package registry

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/devichand579/fast-dlms/internal/model"
)

func TestResolveCanonicalName(t *testing.T) {
	f, ok := Resolve("llada")
	if !ok {
		t.Fatal("Resolve(llada) not found")
	}
	if f.Arch != model.ArchLLaDA || f.KeyPrefix != "llama" {
		t.Errorf("Resolve(llada) = %+v", f)
	}
}

func TestResolveAliasCaseInsensitive(t *testing.T) {
	f, ok := Resolve("LLaDA-8B")
	if !ok {
		t.Fatal("Resolve(LLaDA-8B) not found")
	}
	if f.Name != "llada" {
		t.Errorf("Resolve(LLaDA-8B).Name = %q, want llada", f.Name)
	}
}

func TestResolveDream(t *testing.T) {
	f, ok := Resolve("dream")
	if !ok {
		t.Fatal("Resolve(dream) not found")
	}
	if f.Arch != model.ArchDream || f.KeyPrefix != "qwen2" || f.BlockLength != 32 {
		t.Errorf("Resolve(dream) = %+v", f)
	}
	if f.EOSID != 151643 {
		t.Errorf("Resolve(dream).EOSID = %d, want 151643 (confirmed via generation_config.json)", f.EOSID)
	}
}

func TestResolveUnknown(t *testing.T) {
	if _, ok := Resolve("not-a-real-model"); ok {
		t.Error("Resolve(not-a-real-model) unexpectedly found")
	}
}

func TestLoadManifestMissingFileReturnsEmpty(t *testing.T) {
	dir := t.TempDir()
	m, err := LoadManifest(dir)
	if err != nil {
		t.Fatalf("LoadManifest: %v", err)
	}
	if len(m.Entries) != 0 {
		t.Errorf("len(m.Entries) = %d, want 0", len(m.Entries))
	}
}

func TestManifestSaveAndLoadRoundTrip(t *testing.T) {
	dir := t.TempDir()
	m, err := LoadManifest(dir)
	if err != nil {
		t.Fatalf("LoadManifest: %v", err)
	}
	m.Entries["llada"] = Entry{
		Family: "llada", GGUFPath: filepath.Join(dir, "llada", "model.gguf"),
		QuantType: "q8_0t", SizeBytes: 10_000_000_000, PulledAt: time.Now().Truncate(time.Second),
	}
	if err := m.Save(); err != nil {
		t.Fatalf("Save: %v", err)
	}

	reloaded, err := LoadManifest(dir)
	if err != nil {
		t.Fatalf("LoadManifest (reload): %v", err)
	}
	got, ok := reloaded.Entries["llada"]
	if !ok {
		t.Fatal("reloaded manifest missing llada entry")
	}
	want := m.Entries["llada"]
	if got.Family != want.Family || got.GGUFPath != want.GGUFPath || got.QuantType != want.QuantType || got.SizeBytes != want.SizeBytes {
		t.Errorf("reloaded entry = %+v, want %+v", got, want)
	}
	if !got.PulledAt.Equal(want.PulledAt) {
		t.Errorf("PulledAt = %v, want %v", got.PulledAt, want.PulledAt)
	}
}

func TestManifestSaveWithoutLoadErrors(t *testing.T) {
	m := &Manifest{Entries: make(map[string]Entry)}
	if err := m.Save(); err == nil {
		t.Error("expected error saving a Manifest not obtained via LoadManifest")
	}
}
