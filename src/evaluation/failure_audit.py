"""Offline failure evidence. Never execute traces or alter benchmark outcomes.

Reference-patch overlap is a review signal, not proof of the only correct fix.
Labels describe observed artifacts; causal navigation/edit judgments need review.
"""

import ast
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import PurePosixPath
import re
import shlex

from src.agents.two_phase import parse_one
from src.data.role_split import numbered_lines


@dataclass
class Interaction:
    turn: int
    tool: str
    params: dict
    observation: str
    phase: str | None = None
    error: str | None = None
    exit_code: int | None = None


def patch_files(patch):
    files, added = set(), set()
    old, in_hunk = None, False
    for line in patch.replace("\r\n", "\n").splitlines():
        if line.startswith("diff --git "):
            old, in_hunk = None, False
        elif line.startswith("@@"):
            in_hunk = True
        if in_hunk: continue
        if line.startswith("--- "):
            old = line[4:].split("\t", 1)[0]
            if old.startswith('"'):
                try: old = json.loads(old)
                except json.JSONDecodeError: pass
            if old.startswith("a/"):
                files.add(old[2:])
        elif line.startswith("+++ "):
            new = line[4:].split("\t", 1)[0]
            if new.startswith('"'):
                try: new = json.loads(new)
                except json.JSONDecodeError: pass
            if new.startswith("b/"):
                files.add(new[2:])
                if old == "/dev/null": added.add(new[2:])
    return files, added


def focused_patch_excerpt(patch, preferred, limit=3500):
    """Keep source hunks ahead of potentially huge scratch/venv additions."""
    blocks = re.split(r"(?=^diff --git )", patch, flags=re.M)
    selected = [block for block in blocks if patch_files(block)[0] & preferred]
    if not selected: selected = [block for block in blocks if block.strip()][:2]
    return "\n".join("\n".join(block.splitlines()[:65]) for block in selected)[:limit]


def normalize_path(path, root):
    if not isinstance(path, str): return None
    path = path.strip().strip("'\"")
    if not path or ".." in PurePosixPath(path).parts: return None
    if path == "/testbed": return "."
    if path.startswith("/testbed/"): return path[len("/testbed/"):]
    if path == root: return "."
    if path.startswith(root.rstrip("/") + "/"): return path[len(root.rstrip("/")) + 1:]
    if path.startswith("/"): return None
    return path.removeprefix("./")


def auxiliary_path(path, added, reference):
    if path in reference: return False
    parts = PurePosixPath(path).parts
    if any(p in {"venv", ".venv", "env", "__pycache__", "site-packages"} for p in parts): return True
    if any(p in {"tests", "test"} for p in parts): return True
    if re.match(r"(?:repro|reproduce|debug|scratch|check_|tmp_|temp_|test_issue)", parts[-1], re.I): return True
    return path in added and len(parts) == 1 and PurePosixPath(path).suffix not in {".toml", ".cfg", ".ini", ".yaml", ".yml"}


def editor_from_python(code):
    """Read literal editor arguments, without running agent-generated Python."""
    try: tree = ast.parse(code)
    except (SyntaxError, ValueError): return None
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "file_editor"]
    if len(calls) != 1: return None
    try:
        result = {}
        for item in calls[0].keywords:
            value = ast.literal_eval(item.value)
            if item.arg is None: result.update(value)
            else: result[item.arg] = value
        return result
    except (ValueError, TypeError, SyntaxError): return None


def role_interactions(result):
    messages = result.get("messages", [])
    assistants = [(i, m) for i, m in enumerate(messages) if m["role"] == "assistant"]
    if len(assistants) != len(result.get("events", [])):
        raise ValueError("Role trace assistant/event alignment differs")
    interactions = []
    for (index, message), event in zip(assistants, result["events"]):
        observation = messages[index + 1]["content"] if index + 1 < len(messages) and messages[index + 1]["role"] == "user" else ""
        try:
            action = parse_one(message["content"])
            tool, params = action.fn, action.params
        except (ValueError, TypeError): tool, params = "unparsed", {}
        exit_match = re.search(r"\[Command finished with exit code (-?\d+)\]\s*$", observation)
        interactions.append(Interaction(event["turn"], tool, params, observation,
            event.get("phase"), event.get("error"), int(exit_match[1]) if exit_match else None))
    return interactions


def native_interactions(row):
    history = row.get("history", [])
    observations = {}
    for i, event in enumerate(history):
        if event.get("observation"):
            observations[event.get("cause", ("unlinked", i))] = event
    interactions = []
    for i, event in enumerate(history):
        if event.get("source") != "agent" or not event.get("action"): continue
        obs = observations.get(event.get("id"))
        if obs is None and i + 1 < len(history) and history[i + 1].get("observation"):
            obs = history[i + 1]
        obs = obs or {}
        action, args = event["action"], event.get("args", {})
        tool, params = action, args
        if action == "run": tool = "execute_bash"
        elif action == "run_ipython":
            params = editor_from_python(args.get("code", ""))
            tool = "str_replace_editor" if params is not None else "unparsed_python"
            params = params or {}
        interactions.append(Interaction(len(interactions) + 1, tool, params, obs.get("content", ""),
            error=obs.get("content") if obs.get("observation") == "error" else None,
            exit_code=obs.get("extras", {}).get("exit_code")))
    return interactions


def inspection_evidence(interactions, root, reference):
    viewed, nav_viewed, searched, attempts = set(), set(), set(), set()
    evidence, uncertainties, error_counts = [], Counter(), Counter()
    for action in interactions:
        content = action.observation
        if action.error: error_counts[action.error[:180]] += 1
        failed = bool(action.error) or bool(re.search(r"(?:^|\n)(?:ERROR:|Tool error:)", content))
        if action.tool in {"unparsed", "unparsed_python"}:
            uncertainties["unparsed_action_or_python_cell"] += 1
        paths = []
        if action.tool == "str_replace_editor" and action.params.get("command") == "view":
            path = normalize_path(action.params.get("path"), root)
            if path: attempts.add(path)
            if path and not failed and numbered_lines(content): paths.append(path)
        elif action.tool == "execute_bash":
            command = action.params.get("command", "")
            try: tokens = shlex.split(command)
            except ValueError: tokens = []
            # Conservative direct file views only. Other Python/shell readers
            # remain unrecognized rather than being invented from path mentions.
            reader = next((i for i, token in enumerate(tokens) if token in {"cat", "head", "tail", "nl", "sed", "grep", "rg"}), None)
            if reader is not None:
                candidates = [t for t in tokens[reader + 1:] if not t.startswith("-") and re.search(r"\.(?:py|js|ts|html|txt|rst|md|cfg|toml|json|yml|yaml)$", t)]
                for token in candidates:
                    path = normalize_path(token, root)
                    if not path: continue
                    if tokens[reader] in {"grep", "rg"}:
                        if not failed and action.exit_code == 0: searched.add(path)
                    else:
                        attempts.add(path)
                        if not failed and action.exit_code == 0 and content.strip(): paths.append(path)
            if re.search(r"\b(grep|rg|find|ls)\b", command) and not failed:
                for path in reference:
                    if path in content: searched.add(path)
            if reader is not None and any(not p.startswith("/") for p in candidates):
                uncertainties["relative_shell_path_assumed_repo_root"] += 1
        for path in paths:
            viewed.add(path)
            if action.phase == "navigator": nav_viewed.add(path)
            evidence.append({"turn": action.turn, "phase": action.phase, "tool": action.tool,
                "path": path, "reference_file": path in reference,
                "numbered_lines_observed": len(numbered_lines(content))})
    return {"confirmed_viewed_files": sorted(viewed), "pre_handoff_viewed_files": sorted(nav_viewed),
        "attempted_view_files": sorted(attempts), "search_path_evidence": sorted(searched),
        "reference_files_viewed": sorted(viewed & reference),
        "reference_files_seen_via_search": sorted(searched & reference),
        "view_evidence": evidence, "trace_uncertainties": dict(uncertainties),
        "controller_error_counts": dict(error_counts)}


def test_evidence(detail, task):
    evidence = {"patch_applied": None, "resolved": None, "coverage_complete": False,
        "f2p_passed": [], "f2p_failed": [], "p2p_passed": [], "p2p_failed": []}
    if not isinstance(detail, dict): return evidence
    evidence.update(patch_applied=detail.get("patch_successfully_applied"), resolved=detail.get("resolved"))
    complete = True
    for source, key in (("FAIL_TO_PASS", "f2p"), ("PASS_TO_PASS", "p2p")):
        expected = task.get(source, [])
        if isinstance(expected, str): expected = json.loads(expected)
        status = detail.get("tests_status", {}).get(source, {})
        passed, failed = set(status.get("success", [])), set(status.get("failure", []))
        complete &= set(expected).issubset(passed | failed) and not bool(passed & failed)
        if source == "FAIL_TO_PASS": complete &= bool(expected)
        evidence[key + "_passed"] = sorted(passed)
        evidence[key + "_failed"] = sorted(failed)
    evidence["coverage_complete"] = bool(complete)
    return evidence


def controls_valid(controls, task):
    if set(controls) != {"reference", "unrelated"}: return None, "Control reports unavailable"
    for label, detail in controls.items():
        value = test_evidence(detail, task)
        if value["patch_applied"] is not True or not value["coverage_complete"]:
            return False, label + " control did not apply or lacks required tests"
        if value["p2p_failed"]:
            return False, label + " control failed previously passing tests"
        if value["resolved"] is not (label == "reference"):
            return False, label + " control has wrong resolution verdict"
        if label == "reference" and value["f2p_failed"]:
            return False, "Reference control failed target tests"
    return True, None


def audit_episode(episode, task):
    """Return verifiable signatures plus explicitly noncausal review candidates."""
    reference, _ = patch_files(task["patch"])
    changed, added = patch_files(episode.get("patch", ""))
    auxiliary = {p for p in changed if auxiliary_path(p, added, reference)}
    substantive = changed - auxiliary
    tests = test_evidence(episode.get("detail"), task)
    valid_controls, control_note = controls_valid(episode.get("controls", {}), task)
    inspection = inspection_evidence(episode.get("interactions", []), episode["root"], reference)
    source_status = episode["status"]
    error = episode.get("error") or ""
    infrastructure = source_status == "infrastructure-failed" or bool(re.search(
        r"litellm\.Timeout|APITimeoutError|HTTPError|ConnectionError|Connection refused|ReadTimeout", error))
    if source_status == "control-invalid": exclusion = "control_invalid"
    elif infrastructure: exclusion = "infrastructure_failure"
    elif valid_controls is False: exclusion = "control_invalid_on_strict_reaudit"
    elif not episode.get("trace_present"): exclusion = "no_agent_trace_setup_or_control_failure"
    else: exclusion = None
    resolved = source_status == "resolved"
    primary = None
    if exclusion: primary = exclusion
    elif resolved: primary = "resolved"
    elif not episode.get("patch", "").strip(): primary = "empty_final_patch"
    elif tests["patch_applied"] is False: primary = "patch_application_failed"
    elif not changed: primary = "unparsed_patch_artifact"
    elif not substantive: primary = "auxiliary_only_patch_candidate"
    elif tests["patch_applied"] is True and tests["coverage_complete"]:
        if tests["f2p_failed"] and tests["p2p_failed"]: primary = "target_and_existing_tests_failed"
        elif tests["p2p_failed"]: primary = "existing_tests_failed"
        elif tests["f2p_failed"]: primary = "target_tests_failed"
        elif tests["resolved"] is True and source_status == "protocol-failed": primary = "test_passing_patch_protocol_violation"
        else: primary = "grading_and_protocol_need_review"
    else: primary = "insufficient_grading_evidence"
    # The following signatures intentionally overlap: a protocol failure can
    # still produce a patch, and a target-test failure can coexist with a miss.
    navigation_candidate = (not exclusion and not resolved and bool(inspection["confirmed_viewed_files"])
        and not inspection["reference_files_viewed"] and not inspection["reference_files_seen_via_search"])
    missing_inspection = not inspection["confirmed_viewed_files"]
    review = []
    if valid_controls is None: review.append("control_provenance_incomplete")
    if navigation_candidate: review.append("reference_overlap_is_not_ground_truth_for_alternative_fixes")
    if inspection["trace_uncertainties"]: review.append("inspection_extractor_has_unrecognized_or_ambiguous_actions")
    if primary == "auxiliary_only_patch_candidate": review.append("path_based_auxiliary_filter_requires_review")
    if primary in {"insufficient_grading_evidence", "grading_and_protocol_need_review", "unparsed_patch_artifact"}: review.append(primary)
    if resolved and (tests["resolved"] is not True or not tests["coverage_complete"]): review.append("resolved_grading_evidence_missing_or_conflicting")
    return {"run": episode["run"], "instance_id": task["instance_id"], "source_status": source_status,
        "eligible": exclusion is None, "unsuccessful": exclusion is None and not resolved,
        "primary_signature": primary, "causal_failure_label": "not_assigned",
        "accepted_handoffs": episode.get("handoffs"), "agent_stop": episode.get("agent_stop"),
        "reference_files": sorted(reference), "changed_files": sorted(changed),
        "substantive_changed_files": sorted(substantive), "auxiliary_changed_files": sorted(auxiliary),
        "reference_files_changed": sorted(changed & reference), **inspection,
        "candidate_navigation_miss": navigation_candidate,
        "no_confirmed_file_inspection": missing_inspection,
        "off_reference_source_edit": bool(substantive) and not bool(substantive & reference),
        "candidate_off_reference_source_edit": not exclusion and not resolved and bool(substantive) and not bool(substantive & reference),
        "patch_nonempty": bool(episode.get("patch", "").strip()),
        "test_evidence": tests, "controls_valid_under_strict_reaudit": valid_controls,
        "control_reaudit_note": control_note, "review_flags": review,
        "evidence_paths": episode.get("evidence_paths", {}),
        "patch_excerpt": focused_patch_excerpt(episode.get("patch", ""), substantive & reference or substantive),
        "problem_excerpt": task.get("problem_statement", "")[:450]}
