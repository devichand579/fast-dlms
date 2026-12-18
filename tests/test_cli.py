"""CLI validation, lightweight listing and concurrency protection."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from fastdlms.cli import main, model_lock


class CLITests(unittest.TestCase):
    def test_listing_does_not_load_model_runtime(self):
        run = subprocess.run([sys.executable, "-c",
            "import sys; from fastdlms.cli import main; main(['models']); assert 'mlx.core' not in sys.modules"],
            capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        for family in ("dream", "nemotron", "llada"):
            self.assertIn(family, run.stdout)

    def test_invalid_budgets_are_rejected_before_model_loading(self):
        for option in (["--memory-gib", "17"], ["--memory-gib", "nan"], ["-n", "0"]):
            with self.subTest(option=option), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as raised:
                main(["run", "dream", "hello", *option])
            self.assertEqual(raised.exception.code, 2)

    def test_second_model_run_is_rejected_while_lock_is_held(self):
        with tempfile.TemporaryDirectory() as temporary, patch("pathlib.Path.home", return_value=Path(temporary)):
            with model_lock():
                with self.assertRaisesRegex(ValueError, "Another fastdlms run"):
                    with model_lock():
                        self.fail("second process lock acquired")
            with model_lock():
                pass

    @unittest.skipUnless(sys.platform == "darwin", "physical-footprint guard uses macOS libproc")
    def test_controller_cancellation_stops_supervised_child(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pidfile, report = folder / "child.pid", folder / "memory.json"
            worker = "import os,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(10)"
            command = [sys.executable, "-m", "fastdlms.memory", "--memory-gib", ".125", "--report", str(report),
                       "--", sys.executable, "-c", worker, str(pidfile)]
            controller = subprocess.Popen([sys.executable, "-c",
                "from fastdlms.cli import run_guarded; import json,sys; raise SystemExit(run_guarded(json.loads(sys.argv[1])))",
                __import__('json').dumps(command)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                for _ in range(200):
                    if pidfile.exists():
                        break
                    time.sleep(.01)
                self.assertTrue(pidfile.exists())
                child = int(pidfile.read_text())
                controller.terminate()
                controller.communicate(timeout=8)
                self.assertEqual(controller.returncode, 143)
                with self.assertRaises(ProcessLookupError):
                    os.kill(child, 0)
            finally:
                if controller.poll() is None:
                    controller.kill()
                    controller.communicate()


if __name__ == "__main__":
    unittest.main()
