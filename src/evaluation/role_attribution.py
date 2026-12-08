"""Role-attribution evidence, with abstention when localization is uncertain."""

from collections import defaultdict
import json
import re

from src.data.role_split import numbered_lines
from src.evaluation.failure_audit import normalize_path, patch_files, role_interactions


def reference_regions(patch):
    """Old-file edit anchors and enclosing functions named by diff hunk headers."""
    regions = defaultdict(lambda: {"lines": set(), "functions": set()})
    path, old_line, function = None, None, None
    for line in patch.replace("\r\n", "\n").splitlines():
        if line.startswith("diff --git "):
            path, old_line, function = None, None, None
        elif line.startswith("--- a/"):
            path = line[6:]
        elif line.startswith("@@ "):
            match = re.match(r"@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@(.*)", line)
            if match:
                old_line = int(match[1])
                name = re.search(r"\bdef\s+(\w+)", match[2])
                function = name[1] if name else None
        elif path and old_line is not None:
            if line.startswith("-"):
                regions[path]["lines"].add(max(1, old_line))
                if function: regions[path]["functions"].add(function)
                old_line += 1
            elif line.startswith("+"):
                regions[path]["lines"].add(max(1, old_line - 1))
                if function: regions[path]["functions"].add(function)
            elif line.startswith(" "):
                old_line += 1
    return {p:{"lines": sorted(v["lines"]), "functions": sorted(v["functions"])} for p,v in regions.items()}


def localization_evidence(trace, task, root):
    interactions = role_interactions(trace)
    accepted = [i for i in interactions if i.tool == "handoff_to_coder" and not i.error
                and "Handoff accepted" in i.observation]
    if len(accepted) != trace.get("handoffs", 0):
        raise ValueError("Accepted handoff trace does not match recorded count")
    handoff = accepted[0] if accepted else None
    payload = json.loads(handoff.params["handoff"]) if handoff else {"files": []}
    functions, ranges = {}, {}
    for file in payload["files"]:
        functions[file["path"]] = {f["name"] for f in file["functions"]}
        ranges[file["path"]] = file["line_ranges"]
    refs, _ = patch_files(task["patch"])
    regions = reference_regions(task["patch"])
    # Only observations visible in the first coder request establish shared
    # context. Older views removed by request compaction cannot count as seen.
    first_coder = next((e for e in trace["events"] if e.get("phase") == "coder"), None)
    omitted = set(first_coder.get("omitted_message_indices", [])) if first_coder else set()
    assistant_indices = [i for i,m in enumerate(trace["messages"]) if m["role"] == "assistant"]
    viewed = defaultdict(set)
    prefix_actions, coder_actions = [], []
    for position, action in enumerate(interactions):
        entry = {"turn": action.turn, "tool": action.tool, "phase": action.phase,
                 "path": action.params.get("path"), "command": action.params.get("command", "")[:160],
                 "error": action.error, "observation_excerpt": action.observation[:180]}
        if action.phase == "navigator": prefix_actions.append(entry)
        elif action.phase == "coder": coder_actions.append(entry)
        if action.phase != "navigator" or action.error or re.search(r"(?:^|\n)ERROR:", action.observation): continue
        if action.tool != "str_replace_editor" or action.params.get("command") != "view": continue
        observation_index = assistant_indices[position] + 1
        if observation_index in omitted: continue
        path = normalize_path(action.params.get("path"), root)
        lines = numbered_lines(action.observation)
        if path and lines: viewed[path].update(lines)
    coverage = {}
    for path in sorted(refs):
        expected = set(regions.get(path, {}).get("lines", []))
        declared = {n for n in expected if any(lo <= n <= hi for lo,hi in ranges.get(path, []))}
        visible = viewed.get(path, set())
        function_match = bool(functions.get(path, set()) & set(regions.get(path, {}).get("functions", [])))
        # A matching named function is supporting information, not an automatic
        # substitute for evidence that all changed regions are localized.
        coverage[path] = {"reference_change_anchors": sorted(expected),
            "handoff_ranges": ranges.get(path, []), "handoff_functions": sorted(functions.get(path, [])),
            "matching_hunk_function": function_match,
            "anchors_in_handoff_ranges": sorted(expected & declared),
            "anchors_in_visible_navigator_views": sorted(expected & visible),
            "all_anchors_available": bool(expected) and expected <= (declared | visible),
            "file_named_in_handoff": path in ranges}
    return {"accepted_handoff": handoff is not None, "handoff_turn": handoff.turn if handoff else None,
        "handoff": payload, "first_coder_turn": first_coder.get("turn") if first_coder else None,
        "first_coder_omitted_message_indices": sorted(omitted),
        "reference_regions": coverage,
        "all_reference_regions_available": bool(coverage) and all(c["all_anchors_available"] for c in coverage.values()),
        "all_reference_files_named": refs <= set(ranges),
        "any_reference_file_named": bool(refs & set(ranges)),
        "visible_navigator_reference_files": sorted(refs & set(viewed)),
        "navigator_actions": prefix_actions, "coder_actions": coder_actions}


def attribute(audit, localization, review=None):
    """Separate role attribution from mechanical stopping phase and outcome."""
    if not audit["eligible"]:
        return {"category": "excluded", "reason": audit["primary_signature"], "basis": "recorded_infrastructure_or_control_failure"}
    if not audit["unsuccessful"]:
        return {"category": "resolved", "reason": "Recorded resolved outcome", "basis": "recorded_outcome"}
    if not localization["accepted_handoff"]:
        return {"category": "protocol_failure", "reason": "No accepted navigator-to-coder handoff",
            "basis": "observed_protocol_failure", "failure_stage": "navigator"}
    if review:
        if review["category"] not in {"navigator_failure", "coder_failure", "mixed_or_uncertain"}:
            raise ValueError("Invalid qualitative attribution override")
        return {**review, "basis": "qualitative_handoff_and_trace_review", "failure_stage": "coder"}
    if localization["all_reference_regions_available"]:
        return {"category": "coder_failure", "reason": "Accepted handoff plus visible navigator context localize all reference edit anchors; coder did not produce a resolving outcome",
            "basis": "reference_region_coverage_rule", "failure_stage": "coder"}
    return {"category": "mixed_or_uncertain", "reason": "Accepted handoff but localization adequacy is not established by the conservative reference-region rule",
        "basis": "conservative_abstention", "failure_stage": "coder"}
