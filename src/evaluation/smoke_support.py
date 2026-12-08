"""Local process evidence shared by cloud smoke launchers; no cloud lifecycle calls."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import signal
import threading
from contextlib import contextmanager


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gpu_snapshot():
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
        return {'time': time.time(), 'csv': result.stdout.strip(), 'error': result.stderr.strip(),
                'returncode': result.returncode}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'time': time.time(), 'error': str(error)}


@contextmanager
def sample_gpu(path):
    """Host-wide samples, including in-process context probes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    def collect():
        with path.open('w') as handle:
            while not stop.is_set():
                handle.write(json.dumps(gpu_snapshot()) + '\n')
                handle.flush()
                stop.wait(1)
    worker = threading.Thread(target=collect, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=6)


def run_logged(command, directory, *, cwd=None, timeout=7200):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    write_json(directory / 'command.json', {'argv': list(map(str, command)), 'cwd': str(cwd or Path.cwd())})
    expired = False
    with (directory / 'command.log').open('w') as log, (directory / 'gpu.jsonl').open('w') as samples:
        process = subprocess.Popen(list(map(str, command)), cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        write_json(directory / 'process.json', {'state': 'running', 'pid': process.pid, 'started_unix': time.time()})
        try:
            while process.poll() is None:
                samples.write(json.dumps(gpu_snapshot()) + '\n')
                samples.flush()
                if time.monotonic() - start > timeout:
                    expired = True
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                    break
                time.sleep(1)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    result = {'state': 'finished', 'pid': process.pid, 'returncode': process.returncode, 'timed_out': expired,
              'wall_seconds': time.monotonic() - start, 'gpu_measurement': 'host-wide samples, not allocated GPU hours'}
    write_json(directory / 'process.json', result)
    return result
