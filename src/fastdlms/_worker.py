"""Private guarded child; model logs go to stderr, answers to stdout."""
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import json
import os
import sys
import tempfile

from .ui import Console


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    output, errors = sys.stdout, sys.stderr
    verbose = request.get("verbose", False)
    streamed = request.get("stream", True) and not request["json"]
    with Console(request["model"], request["bits"], request.get("memory_gib", 16),
                 stdout=output, stderr=errors, verbose=verbose or request["json"]) as console:
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as diagnostics:
            try:
                target = errors if verbose else diagnostics
                with redirect_stdout(target), redirect_stderr(target):
                    from .runtime import Engine
                    engine = Engine(request["model"], request["bits"], request.get("model_dir"),
                                    on_status=console.stage if console.tty else None)
                    result = engine.generate_messages(request["messages"], request["max_tokens"], request["stops"],
                                                      on_text=console.text if streamed else None)
            except BrokenPipeError:
                # Prevent a second flush error during interpreter shutdown.
                try:
                    null = os.open(os.devnull, os.O_WRONLY)
                    try:
                        os.dup2(null, output.fileno())
                    finally:
                        os.close(null)
                except (AttributeError, OSError, ValueError):
                    pass
                return 1
            except Exception as error:
                console._halt()
                if verbose:
                    raise
                errors.write(f"fastdlms: {error}\n")
                diagnostics.flush()
                size = diagnostics.buffer.seek(0, 2)
                diagnostics.buffer.seek(max(0, size - 4096))
                detail = diagnostics.buffer.read().decode("utf-8", errors="replace")
                if detail:
                    errors.write(detail)
                return 1
        if request["json"]:
            output.write(json.dumps(result, allow_nan=False) + "\n")
            output.flush()
        else:
            console.finish(result, streamed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
