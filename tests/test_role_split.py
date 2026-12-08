"""Tests for src/data/role_split.py (phase split into navigator and coder rows)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data import role_split as rs
from src.training.dataset import IGNORE_INDEX, tokenize_messages
from src.training.train import WhitespaceTokenizer

PROTOCOL = rs.load_protocol(rs.DEFAULT_PROTOCOL)
WS = "/workspace/python__mypy__0.820"

SYSTEM = (
    "You are OpenHands agent.\n\nYou have access to the following functions:\n\n"
    "---- BEGIN FUNCTION #1: execute_bash ----\nDescription: run a command\n---- END FUNCTION #1 ----\n"
    "---- BEGIN FUNCTION #2: finish ----\nDescription: finish\n---- END FUNCTION #2 ----\n"
    "---- BEGIN FUNCTION #3: str_replace_editor ----\nDescription: edit files\n---- END FUNCTION #3 ----\n"
    "\nIf you choose to call a function ONLY reply in the following format"
)


def call(fn: str, **params: str) -> str:
    body = "".join(f"<parameter={k}>{v}</parameter>\n" for k, v in params.items())
    return f"<function={fn}>\n{body}</function>"


def obs(tool: str, text: str) -> dict:
    return {"role": "user", "content": f"EXECUTION RESULT of [{tool}]:\n{text}"}


def cat_n(path: str, lines: dict[int, str]) -> str:
    body = "\n".join(f"{n:6}\t{t}" for n, t in sorted(lines.items()))
    return f"Here's the result of running `cat -n` on {WS}/{path}:\n{body}"


CONSTRAINTS = {
    425: "    def infer_constraints_from_protocol_members(self, res, instance, template,",
    426: "                                                subtype, protocol) -> None:",
    434: "        for member in protocol.type.protocol_members:",
    435: "            inst = mypy.subtypes.find_member(member, instance, subtype)",
    436: "            temp = mypy.subtypes.find_member(member, template, subtype)",
    437: "            assert inst is not None and temp is not None",
    440: "            res.extend(infer_constraints(temp, inst, self.direction))",
}
SUBTYPES = {503: "def is_protocol_implementation(left, right):", 586: "def find_member(name, itype, subtype):"}


def mypy_trajectory() -> list[dict]:
    """Shape of the teammate's mypy example: navigator views subtypes.py and constraints.py,
    writes a reproduction script, then the coder edits constraints.py."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "<uploaded_files>...</uploaded_files>\nINTERNAL ERROR with protocols"},
        {"role": "assistant", "content": call("execute_bash", command=f"grep -rn 'protocol_members' {WS}/mypy | head")},
        obs("execute_bash", "mypy/constraints.py:434: ..."),
        {"role": "assistant", "content": call("str_replace_editor", command="create",
                                              path=f"{WS}/reproduce_error.py", file_text="from typing import Protocol")},
        obs("str_replace_editor", f"File created successfully at: {WS}/reproduce_error.py"),
        {"role": "assistant", "content": call("execute_bash", command=f"mypy {WS}/reproduce_error.py 2>&1 | tail")},
        obs("execute_bash", "AssertionError"),
        {"role": "assistant", "content": call("str_replace_editor", command="view", path=f"{WS}/mypy/subtypes.py",
                                              view_range="[500, 700]")},
        obs("str_replace_editor", cat_n("mypy/subtypes.py", SUBTYPES)),
        {"role": "assistant", "content": call("str_replace_editor", command="view", path=f"{WS}/mypy/constraints.py",
                                              view_range="[350, 450]")},
        obs("str_replace_editor", cat_n("mypy/constraints.py", CONSTRAINTS)),
        {"role": "assistant", "content": "Summary of what I found.\n\n" + call(
            "str_replace_editor", command="str_replace", path=f"{WS}/mypy/constraints.py",
            old_str="assert inst is not None and temp is not None",
            new_str="if inst is None or temp is None:\n    continue")},
        obs("str_replace_editor", "The file has been edited. " + cat_n("mypy/constraints.py", {437: "if inst..."})),
        {"role": "assistant", "content": call("str_replace_editor", command="view", path=f"{WS}/mypy/constraints.py",
                                              view_range="[430, 445]")},
        obs("str_replace_editor", cat_n("mypy/constraints.py", {437: "            if inst is None or temp is None:"})),
        {"role": "assistant", "content": call("execute_bash", command=f"mypy {WS}/reproduce_error.py")},
        obs("execute_bash", "Success: no issues found in 1 source file"),
        {"role": "assistant", "content": "Done.\n\n" + call("finish")},
    ]


# --------------------------------------------------------------------------- labeling

@pytest.mark.parametrize("command, expected", [
    ("mypy /workspace/x/reproduce.py 2>&1 | tail", rs.RUN),
    ("python reproduce.py > out.txt", rs.RUN),
    ("echo hi >&2", rs.OTHER),
    ("find . -name '*.py' > /dev/null", rs.SEARCH),
    ("sed -i 's/a/b/' /workspace/x/pkg/mod.py", rs.EDIT),
    ("cd /workspace/x && sed -i 's/a/b/' pkg/mod.py", rs.EDIT),
    ("cat > /workspace/x/pkg/new_mod.py <<'EOF'\nprint(1)\nEOF", rs.EDIT),
    ("cat > /workspace/x/reproduce.py <<'EOF'\nprint(1)\nEOF", rs.SCRATCH),
    ("git apply fix.patch", rs.EDIT),
    ("cat /workspace/x/pkg/mod.py", rs.VIEW),
    ("grep -n 'def f' /workspace/x/pkg/mod.py", rs.SEARCH),
])
def test_bash_labels(command, expected):
    label, _ = rs.classify(rs.Action("execute_bash", {"command": command}))
    assert label == expected


def test_scratch_files_are_not_edits():
    assert rs.classify(rs.Action("str_replace_editor", {"command": "create", "path": "/workspace/x/reproduce.py"}))[0] == rs.SCRATCH
    assert rs.classify(rs.Action("str_replace_editor", {"command": "create", "path": "/workspace/x/pkg/debug_it.py"}))[0] == rs.SCRATCH
    assert rs.classify(rs.Action("str_replace_editor", {"command": "create", "path": "/workspace/x/pkg/util.py"}))[0] == rs.EDIT


def test_expanded_tab_numbered_lines():
    assert rs.numbered_lines("   437              assert x") == {437: "            assert x"}
    assert rs.numbered_lines("   437\t            assert x") == {437: "            assert x"}


# --------------------------------------------------------------------------- the split

def test_mypy_handoff_points_at_the_edited_file():
    rows, stats = rs.split_trajectory(mypy_trajectory(), PROTOCOL, source="success")
    assert stats["dropped"] is None
    assert stats["cut_turn"] == 5            # grep, create reproduce, run, view, view | edit
    assert stats["coder_inspection_turns"] == 1
    nav, coder = rows
    payload = rs.PARAM_RE.search(nav["messages"][-1]["content"]).group(2)
    files = json.loads(payload)["files"]
    assert [f["path"] for f in files] == ["mypy/constraints.py"]
    assert files[0]["line_ranges"] == [[437, 437]]
    assert files[0]["functions"] == [{"name": "infer_constraints_from_protocol_members", "line": 425}]


def test_rows_share_one_conversation_with_one_switch():
    traj = mypy_trajectory()
    nav, coder = rs.split_trajectory(traj, PROTOCOL, source="success")[0]
    assert nav["role"] == "navigator" and coder["role"] == "coder"
    # Navigator row ends at the handoff; coder row continues with the fixed reply and the original turns.
    assert nav["messages"][-1]["content"].startswith("<function=handoff_to_coder>")
    k = len(nav["messages"])
    assert coder["messages"][: k - 1] == [dict(m, train=False) if m["role"] == "assistant" else m
                                          for m in nav["messages"][:-1]]
    assert coder["messages"][k - 1] == dict(nav["messages"][-1], train=False)
    assert coder["messages"][k]["content"].endswith(PROTOCOL["handoff_observation"])
    assert coder["messages"][k + 1]["content"] == traj[12]["content"]      # the first edit, unchanged
    assert coder["messages"][-1]["content"] == traj[-1]["content"]          # finish


def test_system_prompt_gets_handoff_tool_as_function_4():
    nav = rs.split_trajectory(mypy_trajectory(), PROTOCOL, source="success")[0][0]
    system = nav["messages"][0]["content"]
    assert "---- BEGIN FUNCTION #4: handoff_to_coder ----" in system
    assert system.index("END FUNCTION #3") < system.index("BEGIN FUNCTION #4") < system.index("If you choose")
    assert system.endswith(PROTOCOL["system_role_note"])


def test_coder_row_supervises_only_coder_turns():
    nav, coder = rs.split_trajectory(mypy_trajectory(), PROTOCOL, source="success")[0]
    tok = WhitespaceTokenizer()
    supervised = [m for m in coder["messages"] if m["role"] == "assistant" and m.get("train", True)]
    assert len(supervised) == 4                                  # edit, view, run, finish
    assert all("handoff_to_coder" not in m["content"] for m in supervised)
    ex = tokenize_messages(coder["messages"], tok, max_seq_len=100_000)
    expected = sum(len(tok.encode(f"<|im_start|>assistant\n{m['content']}<|im_end|>\n")) for m in supervised)
    assert ex.n_supervised == expected
    nav_ex = tokenize_messages(nav["messages"], tok, max_seq_len=100_000)
    assert nav_ex.n_supervised > 0 and IGNORE_INDEX in nav_ex.labels


def test_drop_when_first_edited_file_was_never_viewed():
    traj = mypy_trajectory()
    del traj[10:12]                                              # remove the constraints.py view
    rows, stats = rs.split_trajectory(traj, PROTOCOL, source="success")
    assert rows == [] and stats["dropped"] == "first_edit_file_not_viewed"


def test_drop_when_no_edit():
    traj = [m for i, m in enumerate(mypy_trajectory()) if i < 12] + [mypy_trajectory()[-1]]
    assert rs.split_trajectory(traj, PROTOCOL, source="success")[1]["dropped"] == "no_edit_found"


# --------------------------------------------------------------------------- failed runs

GOLD = """diff --git a/mypy/constraints.py b/mypy/constraints.py
--- a/mypy/constraints.py
+++ b/mypy/constraints.py
@@ -434,7 +434,8 @@ def infer_constraints_from_protocol_members(self, res, instance, template,
-            assert inst is not None and temp is not None
"""


def test_failure_rows_use_gold_files_and_navigator_only():
    rows, stats = rs.split_trajectory(mypy_trajectory(), PROTOCOL, source="failure", gold_patch=GOLD)
    assert [r["role"] for r in rows] == ["navigator"]
    files = json.loads(rs.PARAM_RE.search(rows[0]["messages"][-1]["content"]).group(2))["files"]
    assert files == [{"path": "mypy/constraints.py",
                      "functions": [{"name": "infer_constraints_from_protocol_members", "line": 434}],
                      "line_ranges": [[434, 440]]}]


def test_failure_dropped_when_navigator_missed_a_gold_file():
    gold = GOLD + "diff --git a/mypy/checker.py b/mypy/checker.py\n@@ -1805,3 +1805,4 @@ def check_protocol_variance\n"
    rows, stats = rs.split_trajectory(mypy_trajectory(), PROTOCOL, source="failure", gold_patch=gold)
    assert rows == [] and stats["dropped"] == "navigator_missed_gold_files"


def test_tool_call_format_is_converted():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "issue"},
            {"role": "assistant", "content": "look", "tool_calls": [
                {"id": "c1", "function": {"name": "execute_bash", "arguments": "{\"command\": \"ls\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.py"}]
    out = rs.to_text_format(msgs)
    assert out[2]["content"].endswith("<function=execute_bash>\n<parameter=command>ls</parameter>\n</function>")
    assert out[3] == {"role": "user", "content": "EXECUTION RESULT of [execute_bash]:\na.py"}


# --------------------------------------------------------------------------- CLI

def test_cli_writes_rows_stats_and_checksum(tmp_path: Path, capsys):
    src = tmp_path / "sft.jsonl"
    src.write_text(json.dumps({"messages": mypy_trajectory()}) + "\n" + json.dumps({"messages": mypy_trajectory()[:4]}) + "\n")
    out = tmp_path / "data" / "role_split_v1"
    assert rs.main(["--trajectories", str(src), "--source", "success", "--out", str(out)]) == 0
    rows = [json.loads(l) for l in out.with_suffix(".jsonl").read_text().splitlines()]
    stats = [json.loads(l) for l in out.with_suffix(".stats.jsonl").read_text().splitlines()]
    assert [r["role"] for r in rows] == ["navigator", "coder"]
    assert all(r["protocol"] == PROTOCOL["version"] for r in rows)
    assert [s["dropped"] for s in stats] == [None, "no_edit_found"]
    assert "sha256" in capsys.readouterr().out
