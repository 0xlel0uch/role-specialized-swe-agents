"""Exercise build-context isolation and failure handling without Docker."""

import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from test_openhands_deps import lock


@pytest.fixture
def runtime_setup(monkeypatch, tmp_path, lock):
    scripts = Path(__file__).resolve().parents[1] / "scripts/aws_eval"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("prepare_runtime_image", scripts / "prepare_runtime_image.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    original = tmp_path / "poetry.lock"
    original.write_text(lock)
    calls = []
    contexts = []

    def prep(context, base, mode, extra):
        contexts.append(context)
        (context / "code").mkdir()
        (context / "code/poetry.lock").write_bytes(original.read_bytes())
        (context / "Dockerfile").write_text(
            "FROM " + base + "\nRUN poetry cache clear --all . && "
            "/openhands/micromamba/bin/micromamba clean --all\n"
        )

    runtime = SimpleNamespace(
        get_runtime_image_repo=lambda: helper.IMAGE_REPO,
        oh_version="0.13.1",
        get_hash_for_lock_files=lambda base: "lockhash",
        get_hash_for_source_files=lambda: "sourcehash",
        prep_build_folder=prep,
        BuildFromImageType=SimpleNamespace(SCRATCH="scratch"),
    )
    builder = SimpleNamespace(image_exists=lambda *a, **kw: False)
    monkeypatch.setitem(sys.modules, "docker", SimpleNamespace(from_env=lambda: None))
    monkeypatch.setitem(sys.modules, "openhands.runtime.builder", SimpleNamespace(DockerRuntimeBuilder=lambda client: builder))
    monkeypatch.setitem(sys.modules, "openhands.runtime.utils", SimpleNamespace(runtime_build=runtime))

    def run(command, **kwargs):
        context = Path(command[-1])
        assert (context / "code/poetry.lock").read_text() == helper.overlay_lock(lock)
        dockerfile = (context / "Dockerfile").read_text()
        assert "poetry --no-interaction cache clear --all ." in dockerfile
        assert "micromamba clean --all --yes" in dockerfile
        assert "poetry run python /tmp/gate3-patch-runtime-editor.py" in dockerfile
        assert (context / "patch_runtime_editor.py").is_file()
        assert original.read_text() == lock
        assert kwargs == {"check": True}
        calls.append(command)

    monkeypatch.setattr(helper.subprocess, "run", run)
    return helper, original, builder, calls, contexts


def test_build_patches_only_disposable_context(runtime_setup, lock):
    helper, original, builder, calls, contexts = runtime_setup
    image = helper.prepare("issue-image:latest")
    assert image == helper.IMAGE_REPO + ":oh_v0.13.1_lockhash_sourcehash"
    assert calls[0][calls[0].index("--tag") + 1] == image
    assert "--label=gate3.litellm.version=1.53.1" in calls[0]
    assert "--label=gate3.editor.symlink_listing=find-H-v1" in calls[0]
    assert not contexts[0].exists()
    assert original.read_text() == lock


def test_unexpected_cleanup_template_is_rejected(runtime_setup):
    helper, *_ = runtime_setup
    with pytest.raises(ValueError, match="upstream cleanup command"):
        helper.noninteractive_dockerfile("FROM issue-image:latest\n")


def test_cached_compatibility_image_skips_build(runtime_setup):
    helper, original, builder, calls, contexts = runtime_setup
    builder.image_exists = lambda *a, **kw: True
    helper.prepare("issue-image:latest")
    assert calls == contexts == []


def test_build_failure_propagates_and_preserves_source(runtime_setup, monkeypatch, lock):
    helper, original, builder, calls, contexts = runtime_setup

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(helper.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        helper.prepare("issue-image:latest")
    assert original.read_text() == lock
    assert not contexts[0].exists()
