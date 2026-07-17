//go:build !(darwin && arm64)

package main

import (
	"fmt"
	"os"
)

// cmdRun on non-Apple-Silicon platforms: the Metal backend
// (internal/backend/metal) is darwin/arm64-only, and the pure-Go cpuref
// backend is real but far too slow at 7-8B parameters (minutes per forward
// pass, per docs/architecture.md's benchmark log) to offer as a usable
// fallback here.
func cmdRun(args []string) {
	fmt.Fprintln(os.Stderr, "fastdlms run: requires Apple Silicon (darwin/arm64) — the Metal backend is not available on this platform")
	os.Exit(1)
}
