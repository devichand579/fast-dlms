.PHONY: build test shaders bench golden clean

build:
	go build ./...

test:
	go test ./...

shaders:
	@xcrun -f metal >/dev/null 2>&1 || { \
		echo "Full Xcode.app required (CLT alone lacks the Metal compiler)."; \
		echo "Install from the App Store, then run:"; \
		echo "  sudo xcode-select -s /Applications/Xcode.app/Contents/Developer"; \
		exit 1; \
	}
	mkdir -p internal/backend/metal/build
	@for f in internal/backend/metal/kernels/*.metal; do \
		name=$$(basename $$f .metal); \
		xcrun metal -c $$f -o internal/backend/metal/build/$$name.air || exit 1; \
	done
	xcrun metallib internal/backend/metal/build/*.air -o internal/backend/metal/build/kernels.metallib

bench:
	go run ./cmd/bench

golden:
	python3 tools/goldenref/dump_logits.py

clean:
	rm -rf bin internal/backend/metal/build
