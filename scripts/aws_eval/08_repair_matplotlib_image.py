"""Repair the observed pandas/NumPy mismatch in the Matplotlib 24026 test image.

Preserve the source image under a backup tag, build a derived image changing only
pandas, verify imports, then point the harness tag at the derived image. Model
outputs and agent runtime images are untouched. Requires the existing test image.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
import uuid


IMAGE = "sweb.eval.x86_64.matplotlib__matplotlib-24026:latest"
PYTHON = "/opt/miniconda3/envs/testbed/bin/python"
LABEL = "gate3.testenv.pandas"
PANDAS = "1.5.3"
PROBE = (
    "import json; from importlib.metadata import distributions; "
    "versions = {d.metadata['Name'].lower(): d.version for d in distributions()}; "
    "print(json.dumps({k: versions.get(k) for k in ('numpy', 'pandas', 'pytz')}))"
)
VERIFY = (
    "import numpy, pandas; "
    "assert numpy.__version__ == '1.25.2', numpy.__version__; "
    "assert pandas.__version__ == '1.5.3', pandas.__version__; "
    "print('PASS: pandas 1.5.3 imports with unchanged NumPy 1.25.2')"
)


def validate_versions(versions: dict) -> None:
    if {key: versions.get(key) for key in ("numpy", "pandas")} != {"numpy": "1.25.2", "pandas": "3.1.0"}:
        raise RuntimeError(f"Expected the observed NumPy 1.25.2/pandas 3.1.0 mismatch; got {versions}")


def dockerfile(source_tag: str, needs_pytz: bool = False) -> str:
    # A bare image ID is not a valid BuildKit FROM reference: sha256:... is
    # interpreted as a repository named "sha256" with a tag. Use our local tag.
    if source_tag.startswith("sha256:"):
        raise ValueError("Use a local image tag for FROM, not a bare image ID")
    # pandas 1.5 requires pytz, which pandas 3 may not have installed.
    packages = f"pandas=={PANDAS}" + (" pytz==2023.3" if needs_pytz else "")
    return (
        f"FROM {source_tag}\n"
        f"RUN {PYTHON} -m pip install --no-deps --only-binary=:all: {packages}\n"
    )


def image_info(image: str) -> dict:
    return json.loads(subprocess.check_output(["docker", "image", "inspect", image], text=True))[0]


def verify(image: str) -> None:
    subprocess.run(["docker", "run", "--rm", "--entrypoint", PYTHON,
                    image, "-c", VERIFY], check=True)


def repair() -> str:
    info = image_info(IMAGE)
    labels = info["Config"].get("Labels") or {}
    if labels.get(LABEL) == PANDAS:
        verify(IMAGE)
        print(f"Already repaired: {IMAGE} ({info['Id']})")
        return info["Id"]
    versions = json.loads(subprocess.check_output([
        "docker", "run", "--rm", "--entrypoint", PYTHON, IMAGE, "-c", PROBE,
    ], text=True))
    validate_versions(versions)
    source_id = info["Id"]
    suffix = source_id.removeprefix("sha256:")[:12]
    backup = f"role-specialized/matplotlib-24026-original:{suffix}"
    fixed = f"role-specialized/matplotlib-24026-pandas153:{suffix}"
    session = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    root = Path(os.environ.get("WORK", str(Path.home() / "work"))) / "harness_repairs" / session
    root.mkdir(parents=True, exist_ok=False)
    record = dict(status="building", instance_id="matplotlib__matplotlib-24026",
                  source_image_id=source_id, original_versions=versions,
                  backup_tag=backup, repaired_tag=fixed, harness_tag=IMAGE,
                  dependency_change={"pandas": {"from": "3.1.0", "to": PANDAS}},
                  numpy_preserved="1.25.2")
    needs_pytz = versions.get("pytz") is None
    if needs_pytz:
        record["dependency_change"]["pytz"] = {"from": None, "to": "2023.3"}
    evidence = root / "repair.json"
    evidence.write_text(json.dumps(record, indent=2) + "\n")
    # Retain the original image even after the harness tag moves.
    subprocess.run(["docker", "tag", source_id, backup], check=True)
    try:
        if image_info(backup)["Id"] != source_id:
            raise RuntimeError("Backup tag does not refer to the expected source image")
        with tempfile.TemporaryDirectory(prefix="gate3-pandas-") as directory:
            context = Path(directory)
            (context / "Dockerfile").write_text(dockerfile(backup, needs_pytz))
            subprocess.run([
                "docker", "buildx", "build", "--load", "--pull=false", "--progress=plain",
                "--label", f"{LABEL}={PANDAS}",
                "--label", f"gate3.testenv.source_image={source_id}",
                "--tag", fixed, str(context),
            ], check=True)
        verify(fixed)
        fixed_info = image_info(fixed)
        # Move only after the derived image builds and passes the import check.
        subprocess.run(["docker", "tag", fixed_info["Id"], IMAGE], check=True)
        record.update(status="REPAIRED_NOT_YET_CONTROL_VALIDATED", repaired_image_id=fixed_info["Id"])
        evidence.write_text(json.dumps(record, indent=2) + "\n")
        print(f"Repair evidence: {evidence}")
        print("Next: rerun 07_check_harness.py matplotlib__matplotlib-24026 before trusting grades.")
        return fixed_info["Id"]
    except Exception as error:
        record.update(status="FAIL", error=str(error))
        evidence.write_text(json.dumps(record, indent=2) + "\n")
        raise


if __name__ == "__main__":
    repair()
