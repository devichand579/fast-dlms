"""Opt-in real-checkpoint parity against one saved study answer per model."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("FASTDLMS_INTEGRATION") == "1", "set FASTDLMS_INTEGRATION=1 for local model parity")
class SavedAnswerTests(unittest.TestCase):
    def test_all_three_models_preserve_saved_token_ids_text_and_winner(self):
        cases = json.loads((Path(__file__).parent / "fixtures/answers.json").read_text())
        with tempfile.TemporaryDirectory(prefix="fastdlms-parity-") as temporary:
            folder = Path(temporary)
            for family, case in cases.items():
                with self.subTest(model=family):
                    request = folder / f"{family}-request.json"
                    report = folder / f"{family}-memory.json"
                    request.write_text(json.dumps({key: value for key, value in case.items() if not key.startswith("expected_")}))
                    # Exercise the streaming API while keeping one machine-readable
                    # result on stdout, independently of the terminal presentation.
                    worker = '''
from contextlib import redirect_stdout
import json, sys
from pathlib import Path
request=json.loads(Path(sys.argv[1]).read_text())
with redirect_stdout(sys.stderr):
    from fastdlms.runtime import Engine
    engine=Engine(request['model'],request['bits'])
    chunks=[]
    result=engine.generate_messages(request['messages'],request['max_tokens'],request['stops'],on_text=chunks.append)
result['captured_stream']=''.join(chunks)
print(json.dumps(result,allow_nan=False))
'''
                    command = [sys.executable, "-m", "fastdlms.memory", "--memory-gib", "16",
                        "--report", str(report), "--", sys.executable, "-c", worker, str(request)]
                    # Terminate the supervisor gracefully so its separately grouped
                    # model child is also stopped on a test timeout/cancellation.
                    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    try:
                        stdout, stderr = process.communicate(timeout=180)
                    except BaseException:
                        process.terminate()
                        try:
                            process.communicate(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.communicate()
                        raise
                    self.assertEqual(process.returncode, 0, stderr[-6000:])
                    result = json.loads(stdout)
                    self.assertEqual(result["generated_ids"], case["expected_ids"])
                    self.assertEqual(result["text"], case["expected_text"])
                    self.assertEqual(result["captured_stream"], case["expected_text"])
                    self.assertGreater(result["streamed_chunks"], 0)
                    self.assertEqual(result.get("winner", result.get("selection", {}).get("winner")), case["expected_winner"])
                    memory = json.loads(report.read_text())
                    self.assertEqual(memory["reason"], "completed")
                    print(f"{family}: exact IDs/text/winner + stream; {result['streamed_chunks']} chunks; peak {memory['peak_physical_bytes']/2**30:.2f} GiB")


if __name__ == "__main__":
    unittest.main()
