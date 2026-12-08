"""Replay the pinned OpenHands detector locally; never modify run artifacts.

Only standard-library dependencies are needed. Upstream dataclass definitions
and detector methods are executed unchanged, with imports replaced by a small
namespace. This avoids importing OpenHands' model/runtime dependencies.
"""

import argparse
import ast
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import hashlib
import json
import logging
from pathlib import Path
import re
import sys
import tarfile
from types import ModuleType, SimpleNamespace
from typing import ClassVar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agents.two_phase import parse_one


def load_detector(root):
    """Use original event equality and detector code, without dependency imports."""
    module = ModuleType("_r3_upstream_loop_audit")
    sys.modules[module.__name__] = module
    ns = module.__dict__
    ns.update(dataclass=dataclass, Enum=Enum, ClassVar=ClassVar, datetime=datetime,
              logger=logging.getLogger("r3-loop-audit"))
    hashes = {}
    for name in ("action", "observation"):
        path = root / f"openhands/core/schema/{name}.py"
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        values = {n.target.id: ast.literal_eval(n.value.keywords[0].value)
                  for n in cls.body if isinstance(n, ast.AnnAssign)}
        ns[name.title() + "Type"] = SimpleNamespace(**values)
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    files = ["events/event.py", "events/action/action.py",
             "events/action/commands.py", "events/action/message.py",
             "events/action/empty.py", "events/observation/observation.py",
             "events/observation/commands.py", "events/observation/error.py",
             "events/observation/empty.py", "controller/stuck.py"]
    for relative in files:
        path = root / "openhands" / relative
        source = path.read_text()
        tree = ast.parse(source)
        tree.body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + [
            n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
        exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), ns)
        hashes["openhands/" + relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Only the sensitivity analysis uses this surrogate for unparseable actions.
    exec("@dataclass\nclass RejectedAction(Action):\n    content: str\n", ns)
    return SimpleNamespace(**ns), hashes


def action_event(api, parsed):
    if parsed.fn == "execute_bash":
        action = api.CmdRunAction(command=parsed.params["command"])
        action.timeout = 300
        return action
    if parsed.fn == "str_replace_editor":
        params = dict(parsed.params)
        for field in ("view_range", "insert_line"):
            if field in params:
                params[field] = json.loads(params[field])
        return api.IPythonRunCellAction(code=f"print(file_editor(**{params!r}))", include_extra=False)
    raise ValueError("No upstream equivalent for custom/terminal tool")


def reconstruct(api, content, observation, event, *, map_errors):
    """Return a pair, or an explicit history boundary for unknown native events."""
    try:
        parsed = parse_one(content)
        action = action_event(api, parsed)
    except (ValueError, KeyError, TypeError):
        action = api.RejectedAction(content=content)
    if event.get("error"):
        if map_errors:
            return (action, api.ErrorObservation(content=event["error"])), "mapped-controller-error"
        return None, "controller-error"
    if isinstance(action, api.RejectedAction):
        return None, "custom-or-terminal-action"
    prefix = f"EXECUTION RESULT of [{parsed.fn}]:\n"
    if observation is None or not observation.startswith(prefix):
        return None, "missing-observation"
    output = observation[len(prefix):]
    if isinstance(action, api.CmdRunAction):
        match = re.search(r"\n\[Command finished with exit code (-?\d+)\]$", output)
        if not match:
            return None, "missing-exit-code"
        obs = api.CmdOutputObservation(content=output[:match.start()], command_id=0,
                                       command=action.command, exit_code=int(match[1]))
    else:
        # The stored editor output is truncated at 30,000 chars. Equality of
        # two such outputs cannot establish equality of the native events.
        if len(output) >= 30000:
            return None, "possibly-truncated-editor-output"
        obs = api.IPythonRunCellObservation(content=output, code=action.code)
    return (action, obs), "executed"


def replay(api, result, *, map_errors=False):
    state = SimpleNamespace(history=[], almost_stuck=0)
    detector = api.StuckDetector(state)
    messages = result["messages"]
    turns = []
    for i, message in enumerate(messages):
        if message["role"] == "assistant":
            following = messages[i + 1] if i + 1 < len(messages) else None
            turns.append((message["content"], following["content"] if following and following["role"] == "user" else None))
    if len(turns) != len(result["events"]):
        raise ValueError("Assistant/event alignment mismatch")
    first = None
    boundaries = Counter()
    for (content, observation), event in zip(turns, result["events"]):
        pair, kind = reconstruct(api, content, observation, event, map_errors=map_errors)
        if pair is None:
            boundaries[kind] += 1
            state.history.clear()
            continue
        state.history.extend(pair)
        if detector.is_stuck() and first is None:
            # Upstream checks at the start of the NEXT controller iteration.
            first = {"after_turn": event["turn"], "phase": event["phase"],
                     "next_turn_exists": event["turn"] < result["turns"],
                     "last_event_kind": kind}
    tail = result["events"][first["after_turn"]:] if first else []
    return {"first_flag": first, "unmapped_boundaries": dict(boundaries),
            "recorded_turns_after_flag": len(tail),
            "recorded_prompt_tokens_after_flag": sum((e.get("usage", {}).get("prompt_tokens") or 0) for e in tail),
            "recorded_completion_tokens_after_flag": sum((e.get("usage", {}).get("completion_tokens") or 0) for e in tail),
            "recorded_model_seconds_after_flag": sum(e.get("model_seconds", 0) for e in tail)}


def audit(archive, api):
    states, traces = {}, {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if "/episodes/R3/" not in member.name or not member.isfile():
                continue
            if member.name.endswith("/state.json"):
                states[member.name.split("/episodes/R3/")[1].split("/")[0]] = json.load(tar.extractfile(member))
            elif member.name.endswith("/episode/result.json"):
                traces[member.name] = json.load(tar.extractfile(member))
    rows = []
    for issue, state in sorted(states.items()):
        infer = state.get("stages", {}).get("infer", {})
        directory = infer.get("directory", "")
        suffix = "/episodes/" + directory.split("/episodes/", 1)[-1] + "/episode/result.json"
        candidates = [r for p, r in traces.items() if p.endswith(suffix)]
        if not candidates:
            continue
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous trace for {issue}")
        result = candidates[0]
        rows.append({"instance_id": issue, "status": state["status"],
                     "eligible": state["status"] not in {"control-invalid", "infrastructure-failed"},
                     "actual_stop": result["status"], "turns": result["turns"],
                     "handoffs": result["handoffs"], "conservative": replay(api, result),
                     "controller_errors_mapped": replay(api, result, map_errors=True)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/aws_role_evidence/R3-django230-strict-v2-20261127.tar.gz")
    parser.add_argument("--openhands", type=Path, default=ROOT / "replication/OpenHands")
    parser.add_argument("--output", type=Path, default=ROOT / "data/aws_role_evidence/R3-loop-audit-20261127.json")
    args = parser.parse_args()
    logging.getLogger("r3-loop-audit").setLevel(logging.CRITICAL)
    api, hashes = load_detector(args.openhands)
    rows = audit(args.archive, api)
    eligible = [r for r in rows if r["eligible"]]
    summary = {"eligible_episodes": len(eligible), "archived_traces": len(rows)}
    for mode in ("conservative", "controller_errors_mapped"):
        flagged = [r for r in eligible if r[mode]["first_flag"]]
        summary[mode] = {"flagged": len(flagged), "percent": 100 * len(flagged) / len(eligible),
                         "flags_with_subsequent_turns": sum(r[mode]["first_flag"]["next_turn_exists"] for r in flagged),
                         "average_first_flag_turn": sum(r[mode]["first_flag"]["after_turn"] for r in flagged) / len(flagged) if flagged else None,
                         "actual_stops": dict(Counter(r["actual_stop"] for r in flagged))}
        for key in ("recorded_turns_after_flag", "recorded_prompt_tokens_after_flag",
                    "recorded_completion_tokens_after_flag", "recorded_model_seconds_after_flag"):
            summary[mode][key] = sum(r[mode][key] for r in eligible)
    summary["resolved_episode"] = next(r for r in rows if r["instance_id"] == "django__django-16527")
    report = {"archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
              "upstream_commit": "e644a2ca45c3623b27a7e6c169e3d479f0a87fbc",
              "upstream_source_sha256": hashes,
              "method": "Unchanged pinned detector and event dataclasses, AST-loaded without imports; reconstructed executed tool events. Check after each observation, before the next model call.",
              "limitations": [
                  "Post-hoc flags are not actual stopping reasons or revised resolution scores.",
                  "Conservative mode resets history at controller errors, handoffs, finish, or unreconstructable observations; it can miss loops spanning these boundaries.",
                  "Sensitivity mode maps custom controller errors to ErrorObservation and intended tool actions, or a raw-text surrogate if parsing fails. This mapping is not an original OpenHands event trace.",
                  "Shell observation.command is reconstructed from the submitted command; exit code is recorded in the saved observation. Shell output itself is ignored by the original detector.",
                  "Editor outputs below the runtime truncation threshold are reconstructed; longer ones are history boundaries.",
                  "Recorded post-flag token/time totals describe observed tails, not measured savings from a rerun. Earlier patches cannot be recovered from final patches.",
                  "This replays recorded histories only. It does not simulate prompts, runtime scheduling, or model responses under the original controller."],
              "summary": summary, "episodes": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["instance_id", "status", "eligible", "turns", "conservative_first_flag", "mapped_errors_first_flag"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in ("instance_id", "status", "eligible", "turns")} |
                            {"conservative_first_flag": (row["conservative"]["first_flag"] or {}).get("after_turn"),
                             "mapped_errors_first_flag": (row["controller_errors_mapped"]["first_flag"] or {}).get("after_turn")})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
