"""Build the issue's OpenHands runtime with the LiteLLM compatibility overlay.

Run in OpenHands' Poetry environment. Only the disposable Docker build context
is patched; upstream files remain unchanged. The separate image repository is
also exported to OpenHands by 06_run_one.sh, so it reuses this exact image.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import tempfile

from install_openhands_deps import VERSION, overlay_lock


IMAGE_REPO = "role-specialized/openhands-runtime-litellm1531-v3"


def noninteractive_dockerfile(text: str) -> str:
    """Suppress cleanup prompts in the pinned upstream Dockerfile."""
    replacements = {
        "poetry cache clear --all .": "poetry --no-interaction cache clear --all .",
        "micromamba clean --all": "micromamba clean --all --yes",
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise ValueError(f"Expected exactly one upstream cleanup command: {old}")
        text = text.replace(old, new, 1)
    return text


def prepare(base_image: str) -> str:
    import docker
    from openhands.runtime.builder import DockerRuntimeBuilder
    from openhands.runtime.utils import runtime_build as runtime

    if runtime.get_runtime_image_repo() != IMAGE_REPO:
        raise RuntimeError(f"Set OH_RUNTIME_RUNTIME_IMAGE_REPO={IMAGE_REPO}")
    # Match the pinned fork's lookup exactly, in our compatibility namespace.
    image = (
        f"{IMAGE_REPO}:oh_v{runtime.oh_version}_"
        f"{runtime.get_hash_for_lock_files(base_image)}_"
        f"{runtime.get_hash_for_source_files()}"
    )
    builder = DockerRuntimeBuilder(docker.from_env())
    if builder.image_exists(image, pull_from_repo=False):
        print(f"Reusing compatibility runtime: {image}", flush=True)
        return image

    with tempfile.TemporaryDirectory(prefix="gate3-runtime-") as directory:
        context = Path(directory)
        runtime.prep_build_folder(
            context, base_image, runtime.BuildFromImageType.SCRATCH, None,
        )
        lock = context / "code" / "poetry.lock"
        lock.write_text(overlay_lock(lock.read_text()))
        dockerfile = context / "Dockerfile"
        shutil.copy2(Path(__file__).with_name("patch_runtime_editor.py"),
                     context / "patch_runtime_editor.py")
        dockerfile.write_text(
            noninteractive_dockerfile(dockerfile.read_text())
            + "\nCOPY patch_runtime_editor.py /tmp/gate3-patch-runtime-editor.py\n"
            + "RUN /openhands/micromamba/bin/micromamba run -n openhands "
            + "poetry run python /tmp/gate3-patch-runtime-editor.py "
            + "&& rm /tmp/gate3-patch-runtime-editor.py\n"
        )
        print(f"Building runtime with LiteLLM {VERSION}: {image}", flush=True)
        # Stream full build output, including the actual error if a layer fails.
        subprocess.run([
            "docker", "buildx", "build", "--progress=plain", "--load",
            "--platform=linux/amd64",
            f"--build-arg=OPENHANDS_RUNTIME_VERSION={runtime.oh_version}",
            f"--build-arg=OPENHANDS_RUNTIME_BUILD_TIME={datetime.now(timezone.utc).isoformat()}",
            f"--label=gate3.litellm.version={VERSION}",
            "--label=gate3.editor.symlink_listing=find-H-v1",
            "--tag", image, str(context),
        ], check=True)
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_image", help="the issue image already pulled by 05")
    args = parser.parse_args()
    print(prepare(args.base_image))
