// Command gguf-inspect dumps a GGUF file's metadata and tensor list, for
// sanity-checking the parser against real or fixture files during
// development.
package main

import (
	"flag"
	"fmt"
	"os"
	"sort"

	"github.com/devichand579/fast-dlms/internal/gguf"
)

func main() {
	flag.Parse()
	if flag.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: gguf-inspect <file.gguf>")
		os.Exit(2)
	}
	path := flag.Arg(0)

	f, err := gguf.Open(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "gguf-inspect: %v\n", err)
		os.Exit(1)
	}
	defer f.Close()

	fmt.Printf("version:    %d\n", f.Version)
	fmt.Printf("alignment:  %d\n", f.Alignment)
	fmt.Printf("tensors:    %d\n", len(f.Tensors))
	fmt.Printf("metadata:   %d keys\n\n", len(f.KV))

	keys := make([]string, 0, len(f.KV))
	for k := range f.KV {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	fmt.Println("-- metadata --")
	for _, k := range keys {
		fmt.Printf("  %-40s %s\n", k, formatValue(f.KV[k]))
	}

	fmt.Println("\n-- tensors --")
	for _, t := range f.Tensors {
		n := uint64(1)
		for _, d := range t.Shape {
			n *= d
		}
		size := "?"
		if data, err := f.TensorData(t.Name); err == nil {
			size = fmt.Sprintf("%d bytes", len(data))
		}
		fmt.Printf("  %-40s shape=%-16v type=%-8s elems=%-10d %s\n",
			t.Name, t.Shape, gguf.TypeName(t.Type), n, size)
	}
}

func formatValue(v any) string {
	if arr, ok := v.([]any); ok {
		if len(arr) > 6 {
			return fmt.Sprintf("[%v ... +%d more] (len %d)", arr[:6], len(arr)-6, len(arr))
		}
		return fmt.Sprintf("%v", arr)
	}
	s := fmt.Sprintf("%v", v)
	if len(s) > 80 {
		s = s[:80] + "..."
	}
	return s
}
