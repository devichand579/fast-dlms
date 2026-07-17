"""Tokenizes the diffuse-cpp benchmark prompt set (their README's 8
prompts) with the LLaDA chat template, writing one JSON per prompt to
testdata/bench/ — the SAME ids feed both engines (`--tokens` for
diffuse-cpp, prompt_ids for cmd/bench), so prompt parity is exact.

Offline: uses only the cached HF tokenizer (local_files_only).
"""

import json
import pathlib

from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "testdata" / "bench"

# diffuse-cpp README benchmark prompts (worded fully; their table abbreviates).
PROMPTS = [
    ("capital", "What is the capital of France?"),
    ("translate_fr", "Translate to French: 'Hello, how are you?'"),
    ("math", "What is 15 multiplied by 23?"),
    ("translate_es", "Translate to Spanish: 'The weather is nice today.'"),
    ("code_prime", "Write a Python function is_prime(n) that checks if a number is prime."),
    ("sky", "Why is the sky blue?"),
    ("planets", "List the planets of the solar system."),
    ("poem", "Write a short poem about the ocean."),
]


def main():
    tok = AutoTokenizer.from_pretrained(
        "GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True, local_files_only=True
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for name, prompt in PROMPTS:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
        )
        rec = {"name": name, "prompt": prompt, "prompt_ids": ids}
        (OUT / f"{name}.json").write_text(json.dumps(rec, indent=2))
        print(f"{name}: {len(ids)} tokens")


if __name__ == "__main__":
    main()
