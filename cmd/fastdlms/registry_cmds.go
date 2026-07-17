package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/devichand579/fast-dlms/internal/gguf"
	"github.com/devichand579/fast-dlms/internal/registry"
)

// loadManifestOrExit is the common "open the local registry" step shared by
// list/show/rm.
func loadManifestOrExit() (*registry.Manifest, string) {
	dir, err := registry.DefaultDir()
	fatalIf(err)
	m, err := registry.LoadManifest(dir)
	fatalIf(err)
	return m, dir
}

func cmdList(args []string) {
	fs := flag.NewFlagSet("list", flag.ExitOnError)
	fs.Parse(args)

	m, _ := loadManifestOrExit()
	if len(m.Entries) == 0 {
		fmt.Println("no models pulled yet — try `fastdlms pull llada` or `fastdlms pull dream`")
		return
	}
	fmt.Printf("%-10s %-10s %10s  %s\n", "NAME", "QUANT", "SIZE", "PULLED")
	for name, e := range m.Entries {
		fmt.Printf("%-10s %-10s %8.2fGB  %s\n", name, e.QuantType, float64(e.SizeBytes)/1e9, e.PulledAt.Format("2006-01-02 15:04"))
	}
}

func cmdShow(args []string) {
	fs := flag.NewFlagSet("show", flag.ExitOnError)
	fs.Parse(args)
	if fs.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: fastdlms show <model>")
		os.Exit(2)
	}
	name := fs.Arg(0)

	fam, ok := registry.Resolve(name)
	if !ok {
		fmt.Fprintf(os.Stderr, "fastdlms: unknown model %q (known: llada, dream)\n", name)
		os.Exit(1)
	}
	m, _ := loadManifestOrExit()
	e, pulled := m.Entries[fam.Name]

	fmt.Printf("name:          %s\n", fam.Name)
	fmt.Printf("aliases:       %v\n", fam.Aliases)
	fmt.Printf("architecture:  %s\n", fam.Arch)
	fmt.Printf("source repo:   %s\n", fam.HFRepo)
	fmt.Printf("eos id:        %d\n", fam.EOSID)
	fmt.Printf("mask token id: %d\n", fam.MaskTokenID)
	if fam.BlockLength == 0 {
		fmt.Printf("schedule:      full-sequence (non-block)\n")
	} else {
		fmt.Printf("schedule:      block (length %d)\n", fam.BlockLength)
	}
	if !pulled {
		fmt.Println("status:        not pulled")
		return
	}
	fmt.Printf("status:        pulled (%s)\n", e.PulledAt.Format("2006-01-02 15:04"))
	fmt.Printf("path:          %s\n", e.GGUFPath)
	fmt.Printf("quant:         %s\n", e.QuantType)
	fmt.Printf("size:          %.2f GB\n", float64(e.SizeBytes)/1e9)

	if f, err := gguf.Open(e.GGUFPath); err == nil {
		defer f.Close()
		fmt.Printf("tensors:       %d\n", len(f.Tensors))
	}
}

func cmdRm(args []string) {
	fs := flag.NewFlagSet("rm", flag.ExitOnError)
	fs.Parse(args)
	if fs.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: fastdlms rm <model>")
		os.Exit(2)
	}
	name := fs.Arg(0)

	fam, ok := registry.Resolve(name)
	if !ok {
		fmt.Fprintf(os.Stderr, "fastdlms: unknown model %q\n", name)
		os.Exit(1)
	}
	m, dir := loadManifestOrExit()
	_, pulled := m.Entries[fam.Name]
	if !pulled {
		fmt.Printf("%s is not pulled\n", fam.Name)
		return
	}
	// Every pulled model's files live under dir/<name>/ (see pull.go);
	// removing that whole directory is simpler and more robust than trying
	// to enumerate individual files (F32 intermediate, GGUF, tokenizer
	// files) that may or may not still be present.
	fatalIf(os.RemoveAll(filepath.Join(dir, fam.Name)))
	delete(m.Entries, fam.Name)
	fatalIf(m.Save())
	fmt.Printf("removed %s\n", fam.Name)
}

func fatalIf(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "fastdlms:", err)
		os.Exit(1)
	}
}
