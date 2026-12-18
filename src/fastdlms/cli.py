"""Single-input CLI for the evaluated method and its three model adapters."""
import argparse
from contextlib import contextmanager
import json
import math
import os
import signal
from pathlib import Path
import subprocess
import sys
import tempfile

from .models.registry import MODELS, checkpoint_path


@contextmanager
def model_lock():
    import fcntl
    folder = Path.home() / ".fastdlms"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "inference.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another fastdlms run is active; only one model process is allowed.") from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def parser():
    result = argparse.ArgumentParser(prog="fastdlms", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="Show pinned models and local checkpoint availability")
    pull = commands.add_parser("pull", help="Download and content-verify a pinned checkpoint")
    pull.add_argument("model", choices=MODELS)
    pull.add_argument("--model-dir", type=Path, help="Override the checkpoint destination")
    run = commands.add_parser("run", help="Generate one answer using proxy search and fast continuation")
    run.add_argument("model", choices=MODELS)
    run.add_argument("prompt", nargs="?", help="One input prompt; read stdin when omitted")
    run.add_argument("--bits", type=int, choices=(4, 6, 8), default=4)
    run.add_argument("-n", "--max-tokens", type=int, default=256)
    run.add_argument("--model-dir", type=Path, help="Override the model's local checkpoint directory")
    run.add_argument("--stop", action="append", default=[], help="Stop string; may be repeated")
    run.add_argument("--memory-gib", type=float, default=16, help="Sampled process guard, at most 16 GiB")
    run.add_argument("--memory-report", type=Path, help="Save the sampled process-memory report")
    run.add_argument("--json", action="store_true", help="Return answer, timing, token IDs and search telemetry")
    run.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True,
                     help="Stream selected stable text (default); --no-stream buffers the answer")
    run.add_argument("--verbose", action="store_true", help="Show model-loading and decoder diagnostics")
    return result


def run_guarded(command):
    """Forward controller cancellation before releasing the one-model lock."""
    process = subprocess.Popen(command)
    previous = {}

    def terminate():
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def interrupted(signum, frame):
        # Unwind Popen.wait() before cleanup: waiting inside the signal
        # handler can deadlock on Popen's non-reentrant waitpid lock.
        raise SystemExit(128 + signum)

    try:
        for signum in (signal.SIGTERM, signal.SIGHUP):
            previous[signum] = signal.signal(signum, interrupted)
        return process.wait()
    except BaseException:
        terminate()
        raise
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    try:
        if args.command == "models":
            for name, spec in MODELS.items():
                try:
                    path = checkpoint_path(name)
                    status = "ready"
                except (ValueError, OSError, json.JSONDecodeError):
                    path, status = spec.path(), "not verified locally"
                print(f"{name:9} {status:20} {path}")
            return 0
        if args.command == "pull":
            from .models.download import pull
            with model_lock():
                print(pull(args.model, args.model_dir))
            return 0
        if not math.isfinite(args.memory_gib) or not 0 < args.memory_gib <= 16:
            arguments.error("--memory-gib must be positive and at most 16")
        if args.max_tokens < 1 or (args.model == "nemotron" and args.max_tokens < 32):
            arguments.error("positive token budget required; Nemotron's fixed prefix needs at least 32")
        if any(not stop for stop in args.stop):
            arguments.error("--stop must be nonempty")
        if sys.platform != "darwin" or os.uname().machine != "arm64":
            arguments.error("generation requires macOS on Apple Silicon")
        prompt = args.prompt if args.prompt is not None else sys.stdin.read()
        if not prompt.strip():
            arguments.error("provide one nonempty prompt or pipe it on stdin")
        model_dir = checkpoint_path(args.model, args.model_dir)
        with model_lock(), tempfile.TemporaryDirectory(prefix="fastdlms-") as temporary:
            folder = Path(temporary)
            request = folder / "request.json"
            request.write_text(json.dumps(dict(model=args.model, model_dir=str(model_dir), bits=args.bits,
                max_tokens=args.max_tokens, messages=[dict(role="user", content=prompt)], stops=args.stop,
                json=args.json, stream=args.stream and not args.json, verbose=args.verbose,
                memory_gib=args.memory_gib)))
            report = args.memory_report.expanduser().resolve() if args.memory_report else folder / "memory.json"
            report.parent.mkdir(parents=True, exist_ok=True)
            return run_guarded([sys.executable, "-m", "fastdlms.memory", "--memory-gib", str(args.memory_gib),
                "--report", str(report), "--", sys.executable, "-m", "fastdlms._worker", str(request)])
    except (ValueError, OSError, json.JSONDecodeError, subprocess.CalledProcessError) as error:
        print(f"fastdlms: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
