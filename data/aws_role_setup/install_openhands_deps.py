"""Install the pinned OpenHands dependencies with a LiteLLM availability fix.

PyPI no longer serves the locked 1.52.5 release. Install 1.53.1 using its
published hashes, keeping every other locked package and the upstream files
unchanged. Run after `poetry env use` from the OpenHands checkout.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib


VERSION = "1.53.1"
# Published PyPI artifact hashes, verified against /pypi/litellm/1.53.1/json.
ARTIFACTS = {
    "litellm-1.52.5-py3-none-any.whl": (
        "38c0f30a849b80c99cfc56f96c4c7563d5ced83f08fd7fc2129011ddc4414ac5",
        "7a0b480c0bd4f9236910a426d8d8f46a517af4daae2a61d57e42bff4b4daf9b0",
    ),
    "litellm-1.52.5.tar.gz": (
        "9708c02983c7ed22fc18c96e167bf1c4ed9672de397d413e7957c216dfc911e6",
        "20bb2f98a4613c4c7b86e9186df84c27d7166eca65a7b58584c1e061a29f7519",
    ),
}


def overlay_lock(text: str) -> str:
    """Replace only the known LiteLLM release and its artifact hashes."""
    pattern = r'(?ms)^\[\[package\]\]\nname = "litellm"\n.*?(?=^\[\[package\]\]|\Z)'
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError("Expected exactly one LiteLLM package in poetry.lock")
    match = matches[0]
    block = match.group()
    package = tomllib.loads(block)["package"][0]
    expected_files = [
        {"file": name, "hash": f"sha256:{hashes[0]}"}
        for name, hashes in ARTIFACTS.items()
    ]
    if package["version"] != "1.52.5" or package["files"] != expected_files:
        raise ValueError("Unexpected LiteLLM version/hashes; refusing to alter this lock")
    patched = block.replace('version = "1.52.5"', f'version = "{VERSION}"', 1)
    for name, (old_hash, new_hash) in ARTIFACTS.items():
        patched = patched.replace(name, name.replace("1.52.5", VERSION))
        patched = patched.replace(old_hash, new_hash)
    return text[:match.start()] + patched + text[match.end():]


def install(checkout: Path) -> None:
    project = checkout / "pyproject.toml"
    lock = checkout / "poetry.lock"
    # Refuse to hide prior dependency edits behind our compatibility overlay.
    for name in ("pyproject.toml", "poetry.lock"):
        result = subprocess.run(
            ["git", "diff", "HEAD", "--exit-code", "--", name], cwd=checkout,
            stdout=subprocess.DEVNULL, check=False,
        )
        if result.returncode:
            raise RuntimeError(f"{name} has local changes; review them before setup")
    patched = overlay_lock(lock.read_text())
    venv = Path(subprocess.check_output(
        ["poetry", "env", "info", "--path"], cwd=checkout, text=True,
    ).strip()).resolve()
    env = dict(os.environ, VIRTUAL_ENV=str(venv),
               PATH=str(venv / "bin") + os.pathsep + os.environ.get("PATH", ""),
               POETRY_VIRTUALENVS_CREATE="false")
    # Poetry ignores VIRTUAL_ENV when an inherited Conda "base" flag is set.
    env.pop("CONDA_DEFAULT_ENV", None)
    env.pop("CONDA_PREFIX", None)
    with tempfile.TemporaryDirectory(prefix="openhands-deps-") as directory:
        overlay = Path(directory)
        (overlay / "pyproject.toml").write_bytes(project.read_bytes())
        (overlay / "poetry.lock").write_text(patched)
        # Verify Poetry selected the existing OpenHands env, not a temporary one.
        selected = Path(subprocess.check_output(
            ["poetry", "env", "info", "--path"], cwd=overlay, env=env, text=True,
        ).strip()).resolve()
        if selected != venv:
            raise RuntimeError(f"Poetry selected {selected}; expected {venv}")
        print(f"Installing LiteLLM {VERSION}; all other upstream pins retained", flush=True)
        subprocess.run(
            ["poetry", "install", "--no-root", "--without", "llama-index,dev,test"],
            cwd=overlay, env=env, check=True,
        )
    # Editable project install from its real path; no dependency installation.
    subprocess.run(["poetry", "install", "--only-root"], cwd=checkout, check=True)
    subprocess.run([
        str(venv / "bin/python"), "-c",
        "from importlib.metadata import version; "
        f"assert version('litellm') == '{VERSION}'; "
        "from openhands.llm.llm import LLM; "
        "print('PASS: OpenHands LLM imports with LiteLLM ' + version('litellm'))",
    ], cwd=checkout, check=True)


if __name__ == "__main__":
    install(Path.cwd())
