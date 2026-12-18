"""Append-only text emission from a selected, resolved model prefix."""
from .method.stops import first_stop


class TextStream:
    """Hold incomplete words, UTF-8 fragments and potential stop delimiters.

    Full-prefix decoding avoids token-by-token byte decoding errors. Keeping
    the trailing word also protects tokenizer whitespace/punctuation cleanup.
    Only the selected candidate may feed this stream.
    """

    def __init__(self, callback, stops=()):
        self.callback = callback
        self.stops = tuple(stops)
        self.emitted = ""
        self.chunks = 0

    def _visible(self, text):
        end = first_stop(text, self.stops)
        if end is not None:
            return text[:end]
        hold = 0
        for stop in self.stops:
            for size in range(1, min(len(text), len(stop) - 1) + 1):
                if text.endswith(stop[:size]):
                    hold = max(hold, size)
        return text[:-hold] if hold else text

    def _emit(self, text):
        if not text.startswith(self.emitted):
            raise RuntimeError("The selected text changed behind the streaming boundary.")
        delta = text[len(self.emitted):]
        if delta:
            self.callback(delta)
            self.emitted = text
            self.chunks += 1

    def feed(self, text):
        text = self._visible(text)
        # A byte-level decoder may use U+FFFD until a code point is complete.
        # A literal replacement character is safely released at finalization.
        if "\ufffd" in text:
            text = text[:text.index("\ufffd")]
        cjk = bool(text) and any(low <= ord(text[-1]) <= high for low, high in
            ((0x3400, 0x9fff), (0x20000, 0x2fa1f), (0x3040, 0x30ff), (0xac00, 0xd7af)))
        if text.endswith(("\n", "\r")) or cjk:
            stable = text
        else:
            stripped = text.rstrip()
            boundary = max(stripped.rfind(" "), stripped.rfind("\n"), stripped.rfind("\t"), stripped.rfind("\r"))
            stable = text[:boundary + 1]
        # Stop-prefix withholding may temporarily expose a shorter safe view.
        if len(stable) >= len(self.emitted):
            self._emit(stable)

    def finish(self, final_text):
        self._emit(final_text)
