"""Execute an upstream Python entrypoint with the frozen dataset revision enforced."""

import argparse
import json
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--entry", required=True, help="Python file or module:qualified.name")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from src.evaluation.experiment import load_plan, verify_rows

    plan = load_plan(args.experiment)
    import datasets

    original = datasets.load_dataset

    def pinned(path, *positional, **keywords):
        if path == plan["dataset"]["name"]:
            requested = keywords.get("revision", plan["dataset"]["revision"])
            if requested != plan["dataset"]["revision"]:
                raise ValueError("Attempt to use a different dataset revision")
            if positional or keywords.get("split") != plan["dataset"]["split"]:
                raise ValueError("Unexpected dataset configuration/split")
            keywords["revision"] = requested
            loaded = original(path, **keywords)
            verify_rows(list(loaded), plan)
            return loaded
        return original(path, *positional, **keywords)

    datasets.load_dataset = pinned
    sys.path.insert(0, str(Path.cwd()))
    sys.argv = [args.entry] + (args.args[1:] if args.args[:1] == ["--"] else args.args)
    if args.entry.startswith("module:"):
        runpy.run_module(args.entry.removeprefix("module:"), run_name="__main__")
    else:
        runpy.run_path(args.entry, run_name="__main__")


if __name__ == "__main__":
    main()
