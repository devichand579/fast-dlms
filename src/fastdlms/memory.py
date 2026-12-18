#!/usr/bin/env python3
"""Run one macOS benchmark with a sampled physical-memory budget (16 GiB by default).

Uses the kernel's physical-footprint counter rather than virtual size or RSS.
Stops the launched process group if the budget is crossed or monitoring fails.
Sampling is not a hard allocation cap: a brief overshoot can occur between polls.
MLX's allocator guideline is set separately and its free cache is restricted.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


class Usage(ctypes.Structure):
    _fields_ = [('uuid', ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in
        ('user_time', 'system_time', 'idle', 'interrupt', 'pageins', 'wired',
         'resident', 'footprint', 'started', 'exited')]


def reader():
    if sys.platform != 'darwin':
        raise RuntimeError('physical-footprint monitoring currently requires macOS')
    lib = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
    call = lib.proc_pid_rusage
    call.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    call.restype = ctypes.c_int

    def footprint(pid):
        info = Usage()
        if call(pid, 0, ctypes.byref(info)):
            raise OSError(ctypes.get_errno(), 'proc_pid_rusage failed')
        return int(info.footprint)
    return footprint


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--memory-gib', type=float, default=16.)
    p.add_argument('--poll-seconds', type=float, default=.05)
    p.add_argument('--mlx-cache-mib', type=int, default=128,
                   help='MLX free-allocation cache; total physical-memory guard remains unchanged')
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    if not math.isfinite(args.memory_gib) or not 0 < args.memory_gib <= 16:
        p.error('memory budget must be positive, finite and at most 16 GiB')
    if not .01 <= args.poll_seconds <= .25:
        p.error('poll interval must be between 0.01 and 0.25 seconds')
    if args.mlx_cache_mib < 0:
        p.error('MLX cache budget must be nonnegative')
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        p.error('a benchmark command is required after --')
    footprint = reader()
    footprint(os.getpid())  # Fail before launching if the counter is unavailable.
    limit = int(args.memory_gib * 1024**3)
    cache_bytes = min(args.mlx_cache_mib * 1024**2, limit)
    env = dict(os.environ, FASTDLMS_MLX_MEMORY_GIB=str(args.memory_gib * .9),
               FASTDLMS_MLX_CACHE_MIB=str(cache_bytes / 1024**2), FASTDLMS_MEMORY_GUARDED='1')
    started = time.monotonic()
    process = subprocess.Popen(command, env=env, start_new_session=True)
    report = dict(command=command, limit_bytes=limit, peak_physical_bytes=0,
                  mlx_cache_limit_bytes=cache_bytes, mlx_memory_guideline_bytes=int(limit * .9),
                  poll_seconds=args.poll_seconds, metric='macOS ri_phys_footprint',
                  reason='running', samples=0, scope='Launched benchmark process; use one model process, no worker subprocesses')
    report['supervisor_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    def interrupted(signum, frame):
        # A cancelled supervisor must not leave its separately grouped child
        # running without memory monitoring. The exception enters cleanup below.
        raise SystemExit(128 + signum)
    try:
        for signum in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, interrupted)
        while process.poll() is None:
            try:
                used = footprint(process.pid)
            except OSError:
                if process.poll() is not None:
                    break
                report['reason'] = 'monitor_failed'
                stop(process)
                break
            report['samples'] += 1
            report['peak_physical_bytes'] = max(used, report['peak_physical_bytes'])
            if used > limit:
                report['reason'] = 'memory_budget_exceeded'
                print(f'Memory budget exceeded: {used / 1024**3:.3f} > {args.memory_gib:.3f} GiB; stopping benchmark', file=sys.stderr, flush=True)
                stop(process)
                break
            time.sleep(args.poll_seconds)
        process.wait()
        if report['reason'] == 'running':
            report['reason'] = 'completed' if process.returncode == 0 else 'command_failed'
    except BaseException:
        report['reason'] = 'interrupted'
        stop(process)
        raise
    finally:
        report.update(exit_code=process.returncode, wall_seconds=time.monotonic() - started)
        args.report.write_text(json.dumps(report, indent=2) + '\n')
    return 137 if report['reason'] == 'memory_budget_exceeded' else (1 if report['reason'] == 'monitor_failed' else process.returncode)


if __name__ == '__main__':
    sys.exit(main())
