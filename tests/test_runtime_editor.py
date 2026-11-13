"""Regression checks for starting-symlink traversal in the editor's find command."""

import importlib.util
from pathlib import Path
import subprocess

import pytest


SPEC = importlib.util.spec_from_file_location(
    "patch_runtime_editor",
    Path(__file__).resolve().parents[1] / "scripts/aws_eval/patch_runtime_editor.py",
)
patch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(patch)


def test_directory_listing_follows_starting_symlink_only(tmp_path):
    source = "def command(path):\n    return " + patch.OLD + "\n"
    namespace = {}
    exec(patch.patch_source(source), namespace)
    repo = tmp_path / "testbed"
    repo.mkdir()
    (repo / "visible.py").touch()
    (repo / ".hidden").touch()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "external.py").touch()
    (repo / "nested").symlink_to(outside, target_is_directory=True)
    workspace = tmp_path / "workspace"
    workspace.symlink_to(repo, target_is_directory=True)
    before = subprocess.check_output(["find", str(workspace), "-maxdepth", "2"], text=True)
    assert "visible.py" not in before
    after = subprocess.check_output(namespace["command"](workspace), shell=True, text=True)
    assert "visible.py" in after
    assert ".hidden" not in after
    assert "external.py" not in after


def test_patch_is_idempotent():
    source = "def command(path):\n    return " + patch.OLD + "\n"
    fixed = patch.patch_source(source)
    assert patch.patch_source(fixed) == fixed


@pytest.mark.parametrize("source", ["", patch.OLD + "\n" + patch.OLD, patch.OLD + "\n" + patch.NEW])
def test_unknown_or_ambiguous_source_is_rejected(source):
    with pytest.raises(ValueError, match="Unexpected editor"):
        patch.patch_source(source)
