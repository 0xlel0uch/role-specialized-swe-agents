"""Guard the dependency overlay against broad or accidental lock changes."""

import importlib.util
from pathlib import Path
import tomllib

import pytest


SPEC = importlib.util.spec_from_file_location(
    "install_openhands_deps",
    Path(__file__).resolve().parents[1] / "scripts/aws_eval/install_openhands_deps.py",
)
deps = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(deps)


@pytest.fixture
def lock():
    files = "\n".join(
        f'    {{file = "{name}", hash = "sha256:{hashes[0]}"}},'
        for name, hashes in deps.ARTIFACTS.items()
    )
    return '''[[package]]
name = "another-package"
version = "2.0.0"

[[package]]
name = "litellm"
version = "1.52.5"
files = [
''' + files + '''
]
[package.dependencies]
openai = ">=1.54.0"
[package.extras]
proxy = ["backoff"]

[[package]]
name = "swebench"
version = "2.0.12"
[package.source]
type = "git"
url = "https://github.com/SWE-Gym/SWE-bench"
resolved_reference = "e440817248cf29bee71ca9ab3c3a762177ab8f7c"

[metadata]
lock-version = "2.0"
content-hash = "unchanged"
'''


def test_overlay_preserves_other_packages_dependencies_and_metadata(lock):
    before = tomllib.loads(lock)
    after = tomllib.loads(deps.overlay_lock(lock))
    old_package = before["package"][1]
    new_package = after["package"][1]
    assert new_package["version"] == "1.53.1"
    assert new_package["files"] == [
        {"file": name.replace("1.52.5", "1.53.1"), "hash": f"sha256:{hashes[1]}"}
        for name, hashes in deps.ARTIFACTS.items()
    ]
    for field in ("version", "files"):
        new_package[field] = old_package[field]
    assert after == before


@pytest.mark.parametrize("change", ["version", "hash", "missing", "duplicate"])
def test_overlay_rejects_unexpected_lock(lock, change):
    if change == "version":
        lock = lock.replace('version = "1.52.5"', 'version = "1.52.6"')
    elif change == "hash":
        lock = lock.replace(next(iter(deps.ARTIFACTS.values()))[0], "wrong-hash")
    elif change == "missing":
        lock = lock.replace('name = "litellm"', 'name = "other"')
    else:
        lock += '\n[[package]]\nname = "litellm"\nversion = "1.52.5"\n'
    with pytest.raises(ValueError):
        deps.overlay_lock(lock)
