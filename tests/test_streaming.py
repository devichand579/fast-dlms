"""Public streaming contract: stable text, stop boundaries and clean stdout."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastdlms.streaming import TextStream
from fastdlms.ui import Console


class TextStreamTests(unittest.TestCase):
    def test_cjk_text_streams_without_waiting_for_spaces(self):
        chunks=[]
        stream=TextStream(chunks.append)
        stream.feed('你好')
        self.assertEqual(''.join(chunks),'你好')
        stream.feed('你好世界')
        stream.finish('你好世界')
        self.assertEqual(chunks,['你好','世界'])

    def test_unicode_fragments_and_cleanup_do_not_escape_or_retract(self):
        chunks = []
        stream = TextStream(chunks.append)
        for prefix in ("That is ", "That is a \ufffd", "That is a café", "That is a café.\n"):
            stream.feed(prefix)
        stream.finish("That is a café.\n")
        self.assertEqual("".join(chunks), "That is a café.\n")
        self.assertTrue(all("\ufffd" not in chunk for chunk in chunks))
        self.assertGreater(len(chunks), 1)

    def test_split_stop_marker_is_never_exposed(self):
        chunks = []
        stream = TextStream(chunks.append, ("\nSTOP", "\nEND"))
        for prefix in ("hello world\n", "hello world\nS", "hello world\nST", "hello world\nSTOP hidden"):
            stream.feed(prefix)
        stream.finish("hello world")
        self.assertEqual("".join(chunks), "hello world")
        self.assertFalse(any("\n" in chunk for chunk in chunks))

    def test_partial_marker_at_budget_end_is_returned_as_final_text(self):
        chunks = []
        stream = TextStream(chunks.append, ("END",))
        stream.feed("one two E")
        stream.finish("one two E")
        self.assertEqual("".join(chunks), "one two E")

    def test_duplicate_prefixes_are_idempotent_and_final_tail_is_flushed(self):
        chunks = []
        stream = TextStream(chunks.append)
        for prefix in ("def f():\n", "def f():\n", "def f():\n    return 4"):
            stream.feed(prefix)
        stream.finish("def f():\n    return 4")
        self.assertEqual("".join(chunks), "def f():\n    return 4")
        self.assertEqual(stream.chunks, len(chunks))

    def test_retraction_after_emission_fails_explicitly(self):
        stream = TextStream(lambda value: None)
        stream.feed("safe prefix\n")
        with self.assertRaises(RuntimeError):
            stream.finish("different answer")


class WorkerTests(unittest.TestCase):
    def worker(self, *, json_mode=False, stream=True):
        from fastdlms import _worker
        output, errors = io.StringIO(), io.StringIO()
        observed = []

        class FakeEngine:
            def __init__(self, *args, **kwargs):
                print("private loader diagnostic")

            def generate_messages(self, *args, on_text=None, **kwargs):
                if on_text:
                    on_text("hello ")
                    observed.append(output.getvalue())
                    on_text("world")
                return dict(text="hello world", output_tokens=2, seconds=1.0, tok_per_sec=2.0,
                            time_to_first_text_seconds=.25 if on_text else None)

        with tempfile.TemporaryDirectory() as temporary:
            request = Path(temporary) / "request.json"
            request.write_text(json.dumps(dict(model="dream", bits=4, messages=[], max_tokens=64,
                                               stops=[], json=json_mode, stream=stream)))
            with patch.object(sys, "argv", ["worker", str(request)]), \
                 patch("fastdlms.runtime.Engine", FakeEngine), redirect_stdout(output), redirect_stderr(errors):
                self.assertEqual(_worker.main(), 0)
        return output.getvalue(), errors.getvalue(), observed

    def test_default_stream_flushes_before_generation_returns(self):
        output, errors, observed = self.worker()
        self.assertEqual(observed, ["hello "])
        self.assertEqual(output, "hello world\n")
        self.assertNotIn("private loader", errors)
        self.assertNotIn("\033", output + errors)

    def test_json_is_one_final_document_without_streamed_prefix(self):
        output, errors, observed = self.worker(json_mode=True)
        self.assertEqual(json.loads(output)["text"], "hello world")
        self.assertEqual(observed, [])
        self.assertEqual(errors, "")

    def test_buffered_option_prints_one_complete_answer(self):
        output, errors, observed = self.worker(stream=False)
        self.assertEqual(output, "hello world\n")
        self.assertEqual(observed, [])

    def test_terminal_ui_keeps_decorations_off_answer_stdout(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        output, errors = Terminal(), Terminal()
        with patch.dict(os.environ, {"TERM": "xterm-256color"}), Console("dream", 4, 16, output, errors) as console:
            console.stage("Exploring eight candidates")
            console.text("answer")
            console.finish(dict(text="answer", output_tokens=1, seconds=1., tok_per_sec=1.,
                                time_to_first_text_seconds=.2), streamed=True)
        self.assertEqual(output.getvalue(), "answer\n")
        self.assertIn("first text 0.20s", errors.getvalue())
        self.assertIn("dream", errors.getvalue())
        self.assertIn("\033", errors.getvalue())
