//go:build darwin && arm64

package metal

import _ "embed"

// kernelsLib is the compiled MSL kernel library, built by `make shaders`
// (xcrun metal + metallib) from kernels/*.metal. It must exist before `go
// build`/`go test` can succeed on this package — that's a deliberate build
// dependency, not an accident: there is no meaningful way to run this
// package without the shaders already compiled.
//
//go:embed build/kernels.metallib
var kernelsLib []byte
