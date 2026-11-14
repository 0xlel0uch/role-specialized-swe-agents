"""A failed repair must never replace the harness's existing image tag."""

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


SPEC = importlib.util.spec_from_file_location(
    "matplotlib_repair",
    Path(__file__).resolve().parents[1] / "scripts/aws_eval/08_repair_matplotlib_image.py",
)
repair = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(repair)


def test_dockerfile_rejects_bare_image_id():
    with pytest.raises(ValueError, match="local image tag"):
        repair.dockerfile("sha256:" + "a" * 64)


@pytest.mark.parametrize("versions", [
    {"numpy": "2.0.2", "pandas": "3.1.0"},
    {"numpy": "1.25.2", "pandas": "2.0.3"},
])
def test_refuses_unobserved_environment(versions):
    with pytest.raises(RuntimeError, match="Expected the observed"):
        repair.validate_versions(versions)


@pytest.mark.parametrize("failure", [None, "build", "verify"])
def test_canonical_tag_moves_only_after_verified_build(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("WORK", str(tmp_path))
    original = "sha256:" + "a" * 64
    fixed = "sha256:" + "b" * 64
    monkeypatch.setattr(repair, "image_info", lambda image: {
        "Id": original if image == repair.IMAGE or "-original:" in image else fixed,
        "Config": {"Labels": {}},
    })
    monkeypatch.setattr(repair.subprocess, "check_output", lambda *a, **kw:
                        json.dumps({"numpy": "1.25.2", "pandas": "3.1.0"}))
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[:3] == ["docker", "buildx", "build"]:
            text = (Path(command[-1]) / "Dockerfile").read_text()
            backup = commands[0][-1]
            assert text.startswith(f"FROM {backup}\n")
            assert not text.startswith("FROM sha256:")
            assert "--pull=false" in command
            assert "--no-deps --only-binary=:all: pandas==1.5.3" in text
            if failure == "build":
                raise subprocess.CalledProcessError(1, command)

    def verify(image):
        assert image.startswith("role-specialized/matplotlib-24026-pandas153:")
        if failure == "verify":
            raise RuntimeError("Import check failed")
        commands.append(["verified", image])

    monkeypatch.setattr(repair.subprocess, "run", run)
    monkeypatch.setattr(repair, "verify", verify)
    if failure:
        with pytest.raises((RuntimeError, subprocess.CalledProcessError)):
            repair.repair()
        assert ["docker", "tag", fixed, repair.IMAGE] not in commands
    else:
        assert repair.repair() == fixed
        assert commands[-1] == ["docker", "tag", fixed, repair.IMAGE]
        assert commands[-2][0] == "verified"
    assert commands[0][0:3] == ["docker", "tag", original]
    record = json.loads(next((tmp_path / "harness_repairs").glob("*/repair.json")).read_text())
    assert record["source_image_id"] == original
    assert record["status"] == ("FAIL" if failure else "REPAIRED_NOT_YET_CONTROL_VALIDATED")
