"""Small CPU-only integration tests for the memory-budget supervisor."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import os
import time
from fastdlms.memory import reader

assert reader()(__import__('os').getpid()) > 0
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    for name, code, budget, exit_code, reason in [
        ('normal', 'import time; time.sleep(.15)', .125, 0, 'completed'),
        ('failed', 'raise SystemExit(7)', .125, 7, 'command_failed'),
        ('limited', 'import time; x=bytearray(64*1024**2); time.sleep(5)', .032, 137, 'memory_budget_exceeded')]:
        report = root / (name + '.json')
        run = subprocess.run([sys.executable, '-m', 'fastdlms.memory',
                              '--memory-gib', str(budget), '--report', str(report),
                              '--', sys.executable, '-c', code], capture_output=True, text=True, timeout=10)
        assert run.returncode == exit_code, (name, run.stderr, run.returncode)
        data = json.loads(report.read_text())
        assert data['reason'] == reason, data
        if name == 'limited':
            assert data['peak_physical_bytes'] > data['limit_bytes']
            assert data['wall_seconds'] < 4
        print(name, reason, 'peak MiB', round(data['peak_physical_bytes'] / 1024**2, 2))
print('Kernel footprint reader, ordinary exit, failed command, and automatic budget termination passed')

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    pidfile, report = root / 'child.pid', root / 'interrupted.json'
    worker = 'import os,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(10)'
    supervisor = subprocess.Popen([sys.executable, '-m', 'fastdlms.memory',
                                    '--memory-gib', '.125', '--report', str(report), '--',
                                    sys.executable, '-c', worker, str(pidfile)])
    try:
        for _ in range(200):
            if pidfile.exists():
                break
            time.sleep(.01)
        assert pidfile.exists()
        child_pid = int(pidfile.read_text())
        supervisor.terminate()
        assert supervisor.wait(timeout=5) == 143
        assert json.loads(report.read_text())['reason'] == 'interrupted'
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise AssertionError('cancelled supervisor left an unmonitored child running')
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
            supervisor.wait()
print('Supervisor termination cleans up the benchmark process group and records interruption')
