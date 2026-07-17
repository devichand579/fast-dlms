"""Decodes generated token ids (testdata/golden/generated_*.json, written
by TestGenerateRealLLaDAQ8_0) back to text with the cached HF tokenizer, so
generation coherence can be judged by reading actual text — the on-disk
GGUF has no tokenizer metadata yet, so the Go side reports raw ids only.

Usage: .venv/bin/python tools/goldenref/decode_ids.py [file.json ...]
Offline: uses only the already-downloaded HF cache (local_files_only).
"""

import json
import pathlib
import sys

from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    files = [pathlib.Path(a) for a in sys.argv[1:]] or sorted(
        (ROOT / "testdata" / "golden").glob("generated_*.json")
    )
    tok = AutoTokenizer.from_pretrained(
        "GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True, local_files_only=True
    )
    for path in files:
        rec = json.loads(path.read_text())
        print(f"== {path.name} ({rec.get('tok_per_sec', '?')} tok/s, {rec.get('elapsed', '?')}) ==")
        print(f"prompt:    {tok.decode(rec['prompt_ids'])!r}")
        print(f"generated: {tok.decode(rec['generated_ids'])!r}")
        print()


if __name__ == "__main__":
    main()
