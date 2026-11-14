"""Bound an entire subprocess tree and keep stdout/stderr in a durable log."""

import json
import os
from pathlib import Path
import signal
import subprocess
import time


class Commands:
    def __init__(self, directory: Path, timeout: float):
        self.directory = directory
        self.deadline = time.monotonic() + timeout
        self.number = 0

    def run(self, argv: list[str], cwd: Path, env: dict | None = None) -> Path:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Stage deadline exhausted")
        self.number += 1
        log = self.directory / f"command-{self.number:02d}.log"
        (self.directory / f"command-{self.number:02d}.json").write_text(json.dumps(argv) + "\n")
        print(f"Running {argv[0]} — log: {log}", flush=True)
        with log.open("w") as output:
            process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                result = process.wait(timeout=remaining)
            except BaseException:
                # Also clean up on Ctrl-C; grandchildren share this process group.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                except ProcessLookupError:
                    pass
                raise
        if result:
            raise RuntimeError(f"Exit {result}: inspect {log}")
        return log
