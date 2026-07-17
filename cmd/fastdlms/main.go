// Command fastdlms is an ollama-style CLI over the fast-dlms engine:
// pull/run/list/show/rm subcommands, a local model registry
// (internal/registry), and — on darwin/arm64 — an interactive REPL with
// streaming output. list/show/rm/pull have no platform dependency; run
// requires the Metal backend (see run_darwin_arm64.go/run_other.go).
package main

import (
	"fmt"
	"os"
)

// version is stamped by goreleaser at release time (-X main.version=...);
// "dev" for local builds.
var version = "dev"

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "version", "-v", "--version":
		fmt.Printf("fastdlms %s\n", version)
		return
	case "pull":
		cmdPull(os.Args[2:])
	case "run":
		cmdRun(os.Args[2:])
	case "list", "ls":
		cmdList(os.Args[2:])
	case "show":
		cmdShow(os.Args[2:])
	case "rm":
		cmdRm(os.Args[2:])
	case "-h", "--help", "help":
		usage()
	default:
		fmt.Fprintf(os.Stderr, "fastdlms: unknown command %q\n\n", os.Args[1])
		usage()
		os.Exit(2)
	}
}

func usage() {
	fmt.Fprint(os.Stderr, `usage: fastdlms <command> [arguments]

commands:
  pull <model>          download, convert, and quantize a model
  run <model> [prompt]  generate from a model (interactive REPL if prompt omitted)
  list                  list locally available models
  show <model>          show a local model's details
  rm <model>            remove a local model

models: llada (llada-8b), dream (dream-7b)
`)
}
