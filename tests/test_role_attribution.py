import json

import pytest

from src.evaluation.failure_audit import Interaction
from src.evaluation.role_attribution import attribute, localization_evidence, reference_regions


PATCH = "diff --git a/django/a.py b/django/a.py\n--- a/django/a.py\n+++ b/django/a.py\n@@ -10,3 +10,3 @@ def fix():\n context\n-bad\n+good\n tail\n"


def test_reference_anchors_use_old_lines():
    assert reference_regions(PATCH) == {"django/a.py": {"lines": [11], "functions": ["fix"]}}


def localization(monkeypatch, *, omitted=(), accepted=True, error_output=False):
    actions = [Interaction(1, "str_replace_editor", {"command": "view", "path": "/testbed/django/a.py"},
                           ("ERROR:\n" if error_output else "") + "11\tbad", "navigator")]
    if accepted:
        actions.append(Interaction(2, "handoff_to_coder", {"handoff": json.dumps({"files": []})},
                                   "Handoff accepted", "navigator"))
    actions.append(Interaction(3, "finish", {}, "", "coder" if accepted else "navigator"))
    monkeypatch.setattr("src.evaluation.role_attribution.role_interactions", lambda _: actions)
    messages = []
    for _ in actions: messages.extend([{"role": "assistant"}, {"role": "user"}])
    trace = {"messages": messages, "handoffs": int(accepted), "events": [
        {"phase": "coder" if accepted else "navigator", "turn": 3, "omitted_message_indices": list(omitted)}]}
    return localization_evidence(trace, {"patch": PATCH}, "/workspace/repo")


def test_visible_navigation_context_can_supply_localization(monkeypatch):
    evidence = localization(monkeypatch)
    assert evidence["all_reference_regions_available"]
    assert not evidence["all_reference_files_named"]


def test_compacted_observation_cannot_support_coder_localization(monkeypatch):
    assert not localization(monkeypatch, omitted=[1])["all_reference_regions_available"]


def test_failed_view_does_not_count_even_with_numbered_error_text(monkeypatch):
    evidence = localization(monkeypatch, error_output=True)
    assert not evidence["all_reference_regions_available"]
    assert evidence["visible_navigator_reference_files"] == []


def test_correct_localization_without_handoff_is_protocol_failure(monkeypatch):
    evidence = localization(monkeypatch, accepted=False)
    assert evidence["all_reference_regions_available"]
    assert attribute({"eligible": True, "unsuccessful": True}, evidence)["category"] == "protocol_failure"


def test_insufficient_localization_does_not_automatically_blame_navigator():
    assert attribute({"eligible": True, "unsuccessful": True},
                     {"accepted_handoff": True, "all_reference_regions_available": False})["category"] == "mixed_or_uncertain"


def test_complete_localization_supports_coder_side_attribution():
    assert attribute({"eligible": True, "unsuccessful": True},
                     {"accepted_handoff": True, "all_reference_regions_available": True})["category"] == "coder_failure"


def test_excluded_and_resolved_cases_cannot_be_overridden():
    assert attribute({"eligible": False, "primary_signature": "control-invalid"}, {})["category"] == "excluded"
    assert attribute({"eligible": True, "unsuccessful": False}, {})["category"] == "resolved"


def test_qualitative_override_requires_known_category():
    with pytest.raises(ValueError):
        attribute({"eligible": True, "unsuccessful": True}, {"accepted_handoff": True}, {"category": "guess"})
