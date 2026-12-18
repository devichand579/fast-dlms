"""Private guarded child; model logs go to stderr, answers to stdout."""
from contextlib import redirect_stdout
from pathlib import Path
import json
import sys


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    with redirect_stdout(sys.stderr):
        from .runtime import Engine
        engine = Engine(request["model"], request["bits"], request.get("model_dir"))
        result = engine.generate_messages(request["messages"], request["max_tokens"], request["stops"])
    if request["json"]:
        print(json.dumps(result, allow_nan=False))
    else:
        print(result["text"])
        print(f"{result['output_tokens']} tokens in {result['seconds']:.3f}s "
              f"({result['tok_per_sec']:.2f} tok/s; all candidate work included)", file=sys.stderr)


if __name__ == "__main__":
    main()
