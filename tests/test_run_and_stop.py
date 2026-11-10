from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_and_stop.sh"


def _run(args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=merged,
        check=False,
    )


def test_no_stop_preserves_command_exit_code():
    proc = _run(["--no-stop", "--", "bash", "-c", "echo ran; exit 3"])
    assert proc.returncode == 3
    assert "ran" in proc.stdout
    assert "skipping instance stop" in proc.stdout


def test_refuses_to_shutdown_when_not_ec2():
    marker = Path("/tmp/role-swe-would-stop")
    marker.unlink(missing_ok=True)
    proc = _run(
        ["--delay", "0", "--", "true"],
        env={"STOP_COMMAND": f"touch {marker}"},
    )
    assert proc.returncode == 0
    assert "not an EC2 host; refusing to shutdown" in proc.stderr
    assert not marker.exists()


def test_assumed_ec2_invokes_stop_command():
    marker = Path("/tmp/role-swe-would-stop")
    marker.unlink(missing_ok=True)
    proc = _run(
        ["--delay", "0", "--", "true"],
        env={
            "ASSUME_EC2": "1",
            "STOP_COMMAND": f"touch {marker}",
        },
    )
    assert proc.returncode == 0
    assert "Stop (not Terminate)" in proc.stdout
    assert marker.exists()
    marker.unlink()
