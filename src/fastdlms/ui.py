"""Small terminal presentation; stdout remains the answer-only stream."""
import os
import shutil
import sys
import threading
import time


class Console:
    def __init__(self, family, bits, memory_gib, stdout=None, stderr=None, verbose=False):
        self.stdout = stdout if stdout is not None else sys.stdout
        self.stderr = stderr if stderr is not None else sys.stderr
        self.tty = (self.stdout.isatty() and self.stderr.isatty()
                    and os.environ.get("TERM") != "dumb" and not verbose)
        self.color = self.tty and "NO_COLOR" not in os.environ
        self.family, self.bits, self.memory_gib = family, bits, memory_gib
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._status = "Loading checkpoint"
        self._stage_started = time.monotonic()
        self._writing = False

    def _paint(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def __enter__(self):
        if self.tty:
            self.stderr.write(self._paint("fast-dlms", "1;36") +
                              f"  /  {self.family}  /  Q{self.bits}\n")
            self.stderr.write(self._paint(f"one input · {self.memory_gib:g} GiB guard\n\n", "2"))
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()
        return self

    def _spin(self):
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        step = 0
        while not self._stop.is_set():
            with self._lock:
                label = f"{frames[step % len(frames)]} {self._status}  {time.monotonic()-self._stage_started:.1f}s"
                width = max(1, shutil.get_terminal_size((80, 24)).columns - 1)
                self.stderr.write("\r\033[2K" + self._paint(label[:width], "2"))
                self.stderr.flush()
            step += 1
            self._stop.wait(.12)

    def stage(self, text):
        with self._lock:
            self._status = text
            self._stage_started = time.monotonic()

    def _halt(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
            self._thread = None
            self.stderr.write("\r\033[2K")
            self.stderr.flush()

    def text(self, delta):
        if not self._writing:
            self._halt()
            self._writing = True
        self.stdout.write(delta)
        self.stdout.flush()

    def finish(self, result, streamed):
        self._halt()
        if not streamed:
            self.text(result["text"])
        self.stdout.write("\n")
        self.stdout.flush()
        first = result.get("time_to_first_text_seconds")
        if self.tty:
            details = (f"{result['output_tokens']} tokens  ·  {result['seconds']:.2f}s  ·  "
                       f"{result['tok_per_sec']:.2f} tok/s")
            if first is not None:
                details += f"  ·  first text {first:.2f}s"
            self.stderr.write("\n" + self._paint(details, "2") + "\n")
        else:
            self.stderr.write(f"{result['output_tokens']} tokens in {result['seconds']:.3f}s "
                              f"({result['tok_per_sec']:.2f} tok/s; all candidate work included)\n")
        self.stderr.flush()

    def __exit__(self, *error):
        self._halt()
