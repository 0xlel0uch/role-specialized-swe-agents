"""Patch and smoke-test openhands-aci 0.1.0 inside the runtime image.

Follow the starting workspace symlink when listing a directory, while keeping
GNU find's default behavior for symlinks encountered inside the repository.
"""

from importlib.metadata import distribution
from pathlib import Path
import tempfile


OLD = r'''rf"find {path} -maxdepth 2 -not -path '*/\.*'"'''
NEW = OLD.replace("find ", "find -H ", 1)


def patch_source(text: str) -> str:
    if text.count(OLD) == 0 and text.count(NEW) == 1:
        return text
    if text.count(OLD) != 1 or NEW in text:
        raise ValueError("Unexpected editor directory-listing implementation; refusing to patch")
    patched = text.replace(OLD, NEW, 1)
    compile(patched, "openhands_aci/editor/editor.py", "exec")
    return patched


def verify_listing(file_editor) -> None:
    """Exercise the actual public tool against a disposable repository symlink."""
    with tempfile.TemporaryDirectory(prefix="gate3-editor-") as directory:
        root = Path(directory)
        repo = root / "testbed"
        repo.mkdir()
        (repo / "visible.py").write_text("value = 1\n")
        (repo / "package").mkdir()
        (repo / "package/module.py").write_text("pass\n")
        (repo / ".hidden").write_text("hidden\n")
        outside = root / "outside"
        outside.mkdir()
        (outside / "external.py").write_text("pass\n")
        (repo / "nested_link").symlink_to(outside, target_is_directory=True)
        workspace = root / "workspace"
        workspace.symlink_to(repo, target_is_directory=True)
        for path in (repo, workspace):
            result = file_editor(command="view", path=str(path))
            for name in ("visible.py", "package/module.py"):
                if name not in result:
                    raise RuntimeError(f"Editor failed to list {name} through {path}: {result}")
            if ".hidden" in result or "external.py" in result:
                raise RuntimeError(f"Directory listing exposed unexpected contents: {result}")
        result = file_editor(command="view", path=str(workspace / "visible.py"))
        if "value = 1" not in result:
            raise RuntimeError(f"Editor failed to read a file through the symlink: {result}")


def main() -> None:
    installed = distribution("openhands-aci")
    if installed.version != "0.1.0":
        raise RuntimeError(f"Expected openhands-aci 0.1.0, found {installed.version}")
    source = Path(installed.locate_file("openhands_aci/editor/editor.py"))
    source.write_text(patch_source(source.read_text()))
    # Import only after patching, so the check exercises the corrected source.
    from openhands_aci.editor import file_editor

    verify_listing(file_editor)
    print("PASS: editor lists workspace symlink contents; hidden and nested-link contents excluded")


if __name__ == "__main__":
    main()
