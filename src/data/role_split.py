"""Phase split: turn SWE-Gym OpenHands trajectories into navigator and coder training rows.

Each trajectory is cut once, at its first source-file edit. Before the cut the agent is the
navigator; at the cut a constructed ``handoff_to_coder`` call is inserted; from the cut on the
agent is the coder and continues the same conversation. See docs/role_split.md.

Rows (one JSON object per line, readable by src/training/dataset.py):
  role=navigator  messages up to and including the handoff call; every assistant turn supervised
  role=coder      the full conversation; only assistant turns after the handoff supervised
                  (earlier turns carry "train": false)

Handoff locations:
  successful runs  files the teacher edits after the cut that the navigator had viewed,
                   with edited line ranges and enclosing functions
  failed runs      gold-patch files (SWE-Gym training tasks only), all of which the navigator
                   must have viewed; navigator row only

Usage:
  python -m src.data.role_split --trajectories data/openhands_sft.jsonl --source success \
      --out data/role_split_v1
  python -m src.data.role_split --trajectories data/sampled.jsonl --source failure \
      --tasks data/swegym_tasks.jsonl --reference-sft data/openhands_sft.jsonl \
      --out data/nav_from_failures_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_PROTOCOL = Path(__file__).resolve().parents[2] / "configs" / "roles" / "role_protocol_v2.json"

# --------------------------------------------------------------------------- action parsing

FN_RE = re.compile(r"<function=([\w\-]+)>(.*?)(?:</function>|\Z)", re.DOTALL)
PARAM_RE = re.compile(r"<parameter=([\w\-]+)>(.*?)</parameter>", re.DOTALL)
REPO_PATH_RE = re.compile(r"^/(?:workspace|testbed)(?:/[^/]+)?/(.+)$")
SCRATCH_NAME_RE = re.compile(r"(reproduce|repro|debug|scratch|test_issue|check_|tmp_|temp_)", re.I)
OBS_PREFIX = "EXECUTION RESULT of ["

EDIT, VIEW, SEARCH, RUN, SCRATCH, FINISH, OTHER = (
    "EDIT", "VIEW", "SEARCH", "RUN", "SCRATCH", "FINISH", "OTHER")


@dataclass
class Action:
    fn: str | None
    params: dict[str, str] = field(default_factory=dict)


def parse_action(text: str) -> Action:
    m = FN_RE.search(text or "")
    if not m:
        return Action(None)
    params = {k: v.strip("\n") for k, v in PARAM_RE.findall(m.group(2))}
    return Action(m.group(1), params)


def repo_rel(path: str, root: str | None = None) -> str | None:
    """Repo-relative path, or None for paths outside the repository."""
    path = path.strip().strip("'\"")
    if not path or path.startswith("&"):
        return None
    if ".." in PurePosixPath(path).parts:
        return None
    if path.startswith("/"):
        if root:
            try:
                return str(PurePosixPath(path).relative_to(root))
            except ValueError:
                return None
        if path.startswith("/testbed/"):
            return path.removeprefix("/testbed/")
        m = REPO_PATH_RE.match(path)
        return m.group(1) if m else None
    while path.startswith("./"):
        path = path[2:]
    return path or None


def is_scratch(rel: str | None, *, creating: bool = True) -> bool:
    """New files at the repo root or with reproduction-style names are not fixes."""
    if rel is None:
        return True
    p = PurePosixPath(rel)
    name = p.name
    if any(part in {"tests", "test", "__pycache__"} for part in p.parts):
        return True
    if re.match(r"(?:reproduce|debug_|scratch|test_issue|check_|tmp_|temp_)", name, re.I):
        return True
    if len(p.parts) == 1:
        return bool(SCRATCH_NAME_RE.search(name)) or (creating and p.suffix not in {".toml", ".cfg", ".ini", ".yaml", ".yml"})
    return False


_BASH_WRITE_TARGETS = (
    re.compile(r"\bsed\s+-i\S*\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s+([^\s;&|]+)"),
    re.compile(r"(?<![<>0-9&])>>?\s*([^\s;&|<>]+)"),
    re.compile(r"\btee\s+(?:-a\s+)?([^\s;&|]+)"),
)
_BASH_PATCH = re.compile(r"\b(git\s+apply|patch\s+-p\d)\b")
_BASH_VIEW = re.compile(r"^\s*(cat|head|tail|nl|less|sed\s+-n)\b")
_BASH_SEARCH = re.compile(r"\b(grep|rg|find|ls|git\s+grep|git\s+log|tree)\b")
_BASH_RUN = re.compile(r"\b(python3?|pytest|tox|mypy|bash\s+\S+\.sh|make)\b")
_HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?\n.*?\n\1[ \t]*$", re.DOTALL | re.M)
_CD_PREFIX = re.compile(r"^\s*cd\s+\S+\s*&&\s*")


def classify(action: Action, *, root: str | None = None, scratch_paths: set[str] | None = None) -> tuple[str, str | None]:
    """(label, repo-relative path or None) for one assistant action."""
    fn, p = action.fn, action.params
    if fn is None:
        return OTHER, None
    if fn == "finish":
        return FINISH, None
    if fn == "str_replace_editor":
        cmd, rel = p.get("command", ""), repo_rel(p.get("path", ""), root)
        if cmd == "view":
            return VIEW, rel
        if cmd in ("str_replace", "insert", "undo_edit"):
            return (SCRATCH, rel) if rel in (scratch_paths or set()) or is_scratch(rel, creating=False) else (EDIT, rel)
        if cmd == "create":
            return (SCRATCH, rel) if is_scratch(rel) else (EDIT, rel)
        return OTHER, rel
    if fn == "execute_bash":
        cmd = _CD_PREFIX.sub("", _HEREDOC.sub("", p.get("command", "")))
        if _BASH_PATCH.search(cmd):
            return EDIT, None
        wrote_scratch = False
        for pattern in _BASH_WRITE_TARGETS:
            for target in pattern.findall(cmd):
                rel = repo_rel(target, root)
                if rel and not is_scratch(rel):
                    return EDIT, rel
                if rel and _BASH_RUN.search(cmd) is None:
                    wrote_scratch = True
        if wrote_scratch:
            return SCRATCH, None
        if _BASH_VIEW.search(cmd):
            first = re.split(r"[|;]|&&", cmd)[0].split()[1:]
            files = [t for t in first if not t.startswith("-") and ("/" in t or "." in t)
                     and not t[0].isdigit()]
            return VIEW, repo_rel(files[-1], root) if files else None
        if _BASH_SEARCH.search(cmd):
            return SEARCH, None
        if _BASH_RUN.search(cmd):
            return RUN, None
        return OTHER, None
    return OTHER, None


# --------------------------------------------------------------------------- trajectory

# `cat -n` output: right-aligned number, a tab, the line. Also accept the tab expanded to the
# next 8-column stop (exactly two spaces after a 6-wide number), as seen in exported dumps.
NUMBERED_LINE = re.compile(r"^\s*(\d+)\t(.*)$")
NUMBERED_LINE_EXPANDED = re.compile(r"^ *(\d+)  (.*)$")
DEF_LINE = re.compile(r"^(\s*)(?:async\s+)?(?:def|class)\s+(\w+)")


@dataclass
class Turn:
    msg_index: int
    action: Action
    label: str
    path: str | None
    observation: str


def content_text(msg: dict[str, Any]) -> str:
    c = msg.get("content", "")
    if isinstance(c, list):
        return "".join(part.get("text", "") for part in c if isinstance(part, dict))
    return "" if c is None else str(c)


def parse_turns(messages: list[dict[str, Any]]) -> list[Turn]:
    turns = []
    first_user = next((content_text(m) for m in messages if m.get("role") == "user"), "")
    root_match = re.search(r"<uploaded_files>\s*(/[^\n<]+)\s*</uploaded_files>", first_user)
    root = root_match[1].strip() if root_match else None
    scratch_paths: set[str] = set()
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        action = parse_action(content_text(msg))
        label, path = classify(action, root=root, scratch_paths=scratch_paths)
        if label == SCRATCH and path and action.params.get("command") == "create":
            scratch_paths.add(path)
        nxt = messages[i + 1] if i + 1 < len(messages) else None
        obs = content_text(nxt) if nxt and nxt.get("role") == "user" \
            and content_text(nxt).startswith(OBS_PREFIX) else ""
        turns.append(Turn(i, action, label, path, obs))
    return turns


def numbered_lines(observation: str) -> dict[int, str]:
    out = {}
    for line in observation.splitlines():
        m = NUMBERED_LINE.match(line) or (
            NUMBERED_LINE_EXPANDED.match(line) if len(line) >= 6 and line[:6].strip().isdigit() else None)
        if m:
            out[int(m.group(1))] = m.group(2)
    return out


def enclosing_function(lines: dict[int, str], line_no: int) -> dict[str, Any] | None:
    """Nearest def/class above line_no that encloses it (lower indentation)."""
    target = lines.get(line_no, "")
    target_indent = len(target) - len(target.lstrip()) if target.strip() else None
    for n in sorted((k for k in lines if k <= line_no), reverse=True):
        m = DEF_LINE.match(lines[n])
        if m and (target_indent is None or len(m.group(1)) < target_indent or n == line_no):
            return {"name": m.group(2), "line": n}
    return None


def edit_range(turn: Turn, seen: dict[int, str]) -> tuple[int, int] | None:
    """Old-file line range an edit touches, from what the agent had seen."""
    p = turn.action.params
    cmd = p.get("command")
    if cmd == "str_replace":
        old = p.get("old_str", "").strip("\n").splitlines()
        hits = [n for n in sorted(seen) if old and all(n + offset in seen and seen[n + offset].strip() == line.strip() for offset, line in enumerate(old))]
        if len(hits) == 1:
            return hits[0], hits[0] + len(old) - 1
    elif cmd == "insert" and p.get("insert_line", "").strip().isdigit():
        n = int(p["insert_line"])
        return (n, n) if n in seen else None
    # Never fall back to post-edit observations or invent unseen ranges.
    return None


# --------------------------------------------------------------------------- gold patch

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@ ?(.*)$")


def gold_locations(patch: str) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    current = None
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            current = line.split(" b/", 1)[-1].strip()
            files[current] = {"path": current, "functions": [], "line_ranges": []}
        elif current and (m := HUNK_RE.match(line)):
            start, length = int(m.group(1)), int(m.group(2) or 1)
            files[current]["line_ranges"].append([start, start + max(length, 1) - 1])
            name = re.search(r"(?:def|class)\s+(\w+)", m.group(3))
            if name and name.group(1) not in [f["name"] for f in files[current]["functions"]]:
                files[current]["functions"].append({"name": name.group(1), "line": start})
    return files


# --------------------------------------------------------------------------- protocol + rows

def load_protocol(path: Path) -> dict[str, str]:
    return json.loads(path.read_text())


def augment_system(system: str, protocol: dict[str, str]) -> str:
    """Add the handoff tool in the fork's function-list format, then the role note."""
    fn, param = protocol["handoff_function"], protocol["handoff_parameter"]
    numbers = [int(n) for n in re.findall(r"---- END FUNCTION #(\d+) ----", system)]
    k = (max(numbers) + 1) if numbers else 1
    block = (f"\n---- BEGIN FUNCTION #{k}: {fn} ----\n"
             f"Description: {protocol['handoff_tool_description']}\n"
             f"Parameters:\n  (1) {param} (string, required): {protocol['handoff_parameter_description']}\n"
             f"---- END FUNCTION #{k} ----\n")
    if numbers:
        end = f"---- END FUNCTION #{max(numbers)} ----\n"
        pos = system.rfind(end)
        if pos >= 0:
            pos += len(end)
            system = system[:pos] + block + system[pos:]
        else:
            system += block
    else:
        system += block
    return system + protocol["system_role_note"]


def handoff_message(locations: list[dict[str, Any]], protocol: dict[str, str]) -> str:
    payload = json.dumps({"files": locations}, sort_keys=True)
    return (f"<function={protocol['handoff_function']}>\n"
            f"<parameter={protocol['handoff_parameter']}>{payload}</parameter>\n</function>")


def handoff_observation(protocol: dict[str, str]) -> str:
    return f"EXECUTION RESULT of [{protocol['handoff_function']}]:\n{protocol['handoff_observation']}"


def success_locations(nav: list[Turn], coder: list[Turn]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Files the teacher edits after the cut, restricted to files the navigator viewed."""
    seen: dict[str, dict[int, str]] = {}
    for t in nav:
        if t.label == VIEW and t.path:
            seen.setdefault(t.path, {}).update(numbered_lines(t.observation))
    viewed = {path for path, lines in seen.items() if lines}
    by_file: dict[str, dict[str, Any]] = {}
    edited_unviewed = []
    for t in coder:
        if t.label != EDIT or not t.path:
            continue
        if t.path not in viewed:
            if t.path not in edited_unviewed:
                edited_unviewed.append(t.path)
            continue
        loc = by_file.setdefault(t.path, {"path": t.path, "functions": [], "line_ranges": []})
        rng = edit_range(t, seen.get(t.path, {}))
        if rng and list(rng) not in loc["line_ranges"]:
            loc["line_ranges"].append(list(rng))
            fn = enclosing_function(seen.get(t.path, {}), rng[0])
            if fn and fn["name"] not in [f["name"] for f in loc["functions"]]:
                loc["functions"].append(fn)
        # Later edit results show the file's new state; keep the pre-edit view for the
        # navigator's handoff, so only navigator views feed `seen`.
    return list(by_file.values()), {"edited_files_not_viewed": edited_unviewed}


def split_trajectory(messages: list[dict[str, Any]], protocol: dict[str, str], *,
                     source: str, gold_patch: str | None = None) -> tuple[list[dict], dict]:
    turns = parse_turns(messages)
    stats: dict[str, Any] = {"n_turns": len(turns), "dropped": None}
    cut = next((k for k, t in enumerate(turns) if t.label == EDIT), None)
    if cut is None:
        stats["dropped"] = "no_edit_found"
        return [], stats
    if cut == 0:
        stats["dropped"] = "edit_before_any_exploration"
        return [], stats
    nav, coder = turns[:cut], turns[cut:]
    first_edit = coder[0]
    stats.update({
        "cut_turn": cut,
        "cut_trigger": first_edit.action.params.get("command", "bash")
        if first_edit.action.fn == "str_replace_editor" else "bash",
        "nav_turns": len(nav),
        "coder_turns": len(coder),
        "coder_inspection_turns": sum(t.label in (VIEW, SEARCH) for t in coder),
        "first_edit_file": first_edit.path,
    })

    if source == "success":
        locations, extra = success_locations(nav, coder)
        stats.update(extra)
        if first_edit.path is None:
            stats["dropped"] = "first_edit_path_unknown"
            return [], stats
        if first_edit.path not in {loc["path"] for loc in locations}:
            stats["dropped"] = "first_edit_file_not_viewed"
            return [], stats
    else:
        gold = gold_locations(gold_patch or "")
        viewed = [t.path for t in nav if t.label == VIEW and t.path]
        locations = [gold[f] for f in dict.fromkeys(viewed) if f in gold]
        stats["gold_files"] = len(gold)
        if not gold or len(locations) < len(gold):
            stats["dropped"] = "navigator_missed_gold_files"
            return [], stats
    stats["handoff_files"] = len(locations)

    system = {"role": "system", "content": augment_system(content_text(messages[0]), protocol)}
    prefix = [{"role": m["role"], "content": content_text(m)} for m in messages[1:first_edit.msg_index]]
    handoff = {"role": "assistant", "content": handoff_message(locations, protocol)}
    rows = [{"role": "navigator", "messages": [system, *prefix, handoff]}]

    if source == "success":
        masked = [dict(m, train=False) if m["role"] == "assistant" else m for m in prefix]
        rest = [{"role": m["role"], "content": content_text(m)} for m in messages[first_edit.msg_index:]]
        rows.append({"role": "coder", "messages": [
            system, *masked, dict(handoff, train=False),
            {"role": "user", "content": handoff_observation(protocol)}, *rest]})
    return rows, stats


# --------------------------------------------------------------------------- native tool calls

def to_text_format(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI tool_calls / role=tool messages to the fork's text format."""
    out = []
    names: dict[str, str] = {}
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            text = content_text(m)
            for call in m["tool_calls"]:
                fn = call["function"]["name"]
                names[call.get("id", "")] = fn
                args = call["function"].get("arguments") or "{}"
                args = json.loads(args) if isinstance(args, str) else args
                params = "".join(f"<parameter={k}>{v}</parameter>\n" for k, v in args.items())
                text += f"\n<function={fn}>\n{params}</function>"
            out.append({"role": "assistant", "content": text.strip()})
        elif role == "tool":
            fn = names.get(m.get("tool_call_id", ""), m.get("name", "tool"))
            out.append({"role": "user", "content": f"{OBS_PREFIX}{fn}]:\n{content_text(m)}"})
        else:
            out.append({"role": role, "content": content_text(m)})
    return out


# --------------------------------------------------------------------------- dataset

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def match_task(issue_text: str, tasks: list[dict[str, Any]]) -> dict[str, Any] | None:
    description = re.search(r"<pr_description>(.*?)</pr_description>", issue_text, re.S)
    text = description[1].strip() if description else issue_text.strip()
    root = re.search(r"<uploaded_files>\s*(/[^\n<]+)\s*</uploaded_files>", issue_text)
    hits = [t for t in tasks if t.get("problem_statement", "").strip() == text]
    if root:
        hits = [t for t in hits if "repo" not in t or PurePosixPath(root[1].strip()).name == t["repo"].replace("/", "__") + "__" + str(t["version"])]
    return hits[0] if len(hits) == 1 else None


def run(trajectories: list[dict[str, Any]], protocol: dict[str, str], *, source: str,
        tasks: list[dict[str, Any]] | None = None, reference_system: str | None = None,
        require_task_ids: bool = False
        ) -> tuple[list[dict], list[dict]]:
    tasks = tasks or []
    by_id = {t["instance_id"]: t for t in tasks}
    rows, stats = [], []
    for n, traj in enumerate(trajectories):
        if source == "failure" and traj.get("resolved"):
            continue
        messages = traj["messages"]
        converted = any(m.get("role") == "tool" or m.get("tool_calls") for m in messages)
        if converted:
            messages = to_text_format(messages)
        if reference_system and "---- END FUNCTION #" not in content_text(messages[0]):
            messages = [{"role": "system", "content": reference_system}, *messages[1:]]
        task = by_id.get(traj.get("instance_id", "")) or (
            match_task(content_text(messages[1]), tasks) if tasks else None)
        record: dict[str, Any] = {"row": n, "source": source, "converted_from_tool_calls": converted,
                                  "instance_id": task["instance_id"] if task else traj.get("instance_id")}
        if (source == "failure" or require_task_ids) and task is None:
            record["dropped"] = "task_not_matched"
            stats.append(record)
            continue
        out, s = split_trajectory(messages, protocol, source=source,
                                  gold_patch=task["patch"] if task else None)
        record.update(s)
        stats.append(record)
        for row in out:
            row.update({"id": f"{record['instance_id'] or 'row'}/{n}/{row['role']}",
                        "instance_id": record["instance_id"], "source": source,
                        "protocol": protocol["version"]})
            rows.append(row)
    return rows, stats


def summarize(rows: list[dict], stats: list[dict]) -> str:
    kept = [s for s in stats if not s.get("dropped")]
    drops: dict[str, int] = {}
    for s in stats:
        if s.get("dropped"):
            drops[s["dropped"]] = drops.get(s["dropped"], 0) + 1
    lines = [f"trajectories: {len(stats)}   kept: {len(kept)}   rows: {len(rows)} "
             f"(navigator {sum(r['role'] == 'navigator' for r in rows)}, "
             f"coder {sum(r['role'] == 'coder' for r in rows)})"]
    lines += [f"  dropped {k}: {v}" for k, v in sorted(drops.items(), key=lambda kv: -kv[1])]
    if kept:
        mean = lambda key: sum(s[key] for s in kept) / len(kept)
        lines.append(f"  mean cut turn {mean('cut_turn'):.1f} of {mean('n_turns'):.1f}")
        if "coder_turns" in kept[0]:
            lines.append(f"  coder inspection turns {mean('coder_inspection_turns'):.1f} "
                         f"of {mean('coder_turns'):.1f}")
        bash = sum(s.get("cut_trigger") == "bash" for s in kept)
        lines.append(f"  cuts triggered by bash edits: {bash}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectories", type=Path, required=True)
    ap.add_argument("--source", choices=("success", "failure"), required=True)
    ap.add_argument("--out", type=Path, required=True, help="output prefix")
    ap.add_argument("--tasks", type=Path, help="SWE-Gym tasks JSONL (instance_id, problem_statement, patch)")
    ap.add_argument("--reference-sft", type=Path,
                    help="SFT JSONL whose first system prompt replaces tool-less system prompts")
    ap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = ap.parse_args(argv)
    if args.source == "failure" and not args.tasks:
        ap.error("--source failure needs --tasks for gold patches")

    protocol = load_protocol(args.protocol)
    tasks = load_jsonl(args.tasks) if args.tasks else None
    reference_system = None
    if args.reference_sft:
        first = load_jsonl(args.reference_sft)[0]
        reference_system = content_text(first["messages"][0])
    rows, stats = run(load_jsonl(args.trajectories), protocol, source=args.source,
                      tasks=tasks, reference_system=reference_system)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    data_path = args.out.with_suffix(".jsonl")
    with data_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with args.out.with_suffix(".stats.jsonl").open("w") as f:
        for s in stats:
            f.write(json.dumps(s) + "\n")
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    print(summarize(rows, stats))
    print(f"wrote {data_path} (sha256 {digest[:16]}) and {args.out.with_suffix('.stats.jsonl')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
