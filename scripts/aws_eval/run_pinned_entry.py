"""Execute an upstream Python entrypoint with the frozen dataset revision enforced."""

import argparse
import json
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--entry", required=True, help="Python file or module:qualified.name")
    parser.add_argument("--argv-json", help="Target argv encoded as JSON; safe across Poetry and colliding flag names")
    # Poetry consumes the first '--' separator. Preserve target flags even when
    # its first argument is an option, rather than a positional filename.
    args, forwarded = parser.parse_known_args()
    if args.argv_json is not None:
        if forwarded:
            parser.error("Do not mix --argv-json with unencoded target arguments")
        try:
            forwarded = json.loads(args.argv_json)
        except json.JSONDecodeError:
            parser.error("--argv-json must be a JSON array of strings")
        if not isinstance(forwarded, list) or not all(isinstance(value, str) for value in forwarded):
            parser.error("--argv-json must be a JSON array of strings")
    elif forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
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
    sys.argv = [args.entry] + forwarded
    if args.entry.startswith("module:"):
        runpy.run_module(args.entry.removeprefix("module:"), run_name="__main__")
    else:
        runpy.run_path(args.entry, run_name="__main__")


if __name__ == "__main__":
    main()
