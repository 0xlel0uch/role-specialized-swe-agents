from src.evaluation.failure_audit import (
    Interaction, audit_episode, controls_valid, editor_from_python,
    inspection_evidence, native_interactions, patch_files, test_evidence as grade_evidence,
)


PATCH = "diff --git a/django/a.py b/django/a.py\n--- a/django/a.py\n+++ b/django/a.py\n@@ -1 +1 @@\n-bad\n+good\n"
TASK = {"instance_id": "django__django-1", "patch": PATCH,
        "FAIL_TO_PASS": '["bug"]', "PASS_TO_PASS": '["existing"]'}


def detail(failed=True, regression=False):
    return {"patch_successfully_applied": True, "resolved": not failed and not regression,
        "tests_status": {"FAIL_TO_PASS": {"success": [] if failed else ["bug"], "failure": ["bug"] if failed else []},
                         "PASS_TO_PASS": {"success": [] if regression else ["existing"], "failure": ["existing"] if regression else []}}}


def episode(**kwargs):
    return {"run": "R3", "status": "unresolved", "trace_present": True,
            "root": "/workspace/repo", "patch": PATCH, "interactions": [],
            "controls": {"reference": detail(False), "unrelated": detail()},
            "detail": detail(), **kwargs}


def test_patch_paths_and_new_files_ignore_hunk_contents():
    patch = PATCH + "diff --git a/repro.py b/repro.py\nnew file mode 100644\n--- /dev/null\n+++ b/repro.py\n@@ -0,0 +1 @@\n+test\n"
    files, added = patch_files(patch)
    assert files == {"django/a.py", "repro.py"} and added == {"repro.py"}
    assert "invented.py" not in patch_files(PATCH + "--- a/invented.py\n+++ b/invented.py\n")[0]


def test_editor_literal_extraction_never_evaluates_calls():
    assert editor_from_python("print(file_editor(**{'command':'view','path':'/testbed/a.py'}))") == {"command":"view","path":"/testbed/a.py"}
    assert editor_from_python("file_editor(**make_arguments())") is None


def test_directory_and_failed_views_are_not_confirmed_reads():
    actions = [Interaction(1, "str_replace_editor", {"command":"view","path":"/workspace/repo"}, "Here's the files and directories"),
               Interaction(2, "str_replace_editor", {"command":"view","path":"/testbed/django/a.py"}, "ERROR:\n1\tfake output")]
    result = inspection_evidence(actions, "/workspace/repo", {"django/a.py"})
    assert result["confirmed_viewed_files"] == []


def test_alias_paths_and_navigation_phase_reads():
    action = Interaction(1,"str_replace_editor",{"command":"view","path":"/testbed/django/a.py"},"1\tdef f():", "navigator")
    result = inspection_evidence([action],"/workspace/repo",{"django/a.py"})
    assert result["reference_files_viewed"] == result["pre_handoff_viewed_files"] == ["django/a.py"]


def test_search_path_is_not_mislabeled_as_a_file_view():
    action = Interaction(1,"execute_bash",{"command":"grep -R function django"},"django/a.py:1:def function():",exit_code=0)
    result = inspection_evidence([action],"/workspace/repo",{"django/a.py"})
    assert result["reference_files_viewed"] == []
    assert result["reference_files_seen_via_search"] == ["django/a.py"]


def test_native_observations_link_by_cause_not_position():
    row={"history":[{"id":2,"source":"agent","action":"run","args":{"command":"pwd"}},
                    {"source":"environment","observation":"run","cause":2,"content":"/repo","extras":{"exit_code":0}}]}
    result=native_interactions(row)
    assert len(result)==1 and result[0].tool=="execute_bash" and result[0].exit_code==0


def test_target_and_regression_failures_are_observed_not_causal():
    result=audit_episode(episode(detail=detail(regression=True)),TASK)
    assert result["primary_signature"]=="target_and_existing_tests_failed"
    assert result["causal_failure_label"]=="not_assigned"


def test_unrelated_control_must_preserve_existing_tests():
    controls={"reference":detail(False),"unrelated":detail(regression=True)}
    assert controls_valid(controls,TASK)[0] is False
    result=audit_episode(episode(controls=controls),TASK)
    assert not result["eligible"] and result["primary_signature"]=="control_invalid_on_strict_reaudit"


def test_incomplete_test_coverage_does_not_prove_coding_failure():
    d=detail();d["tests_status"]["FAIL_TO_PASS"]={"success":[],"failure":[]}
    assert grade_evidence(d,TASK)["coverage_complete"] is False
    assert audit_episode(episode(detail=d),TASK)["primary_signature"]=="insufficient_grading_evidence"


def test_no_gold_overlap_is_only_a_review_candidate():
    actions=[Interaction(1,"str_replace_editor",{"command":"view","path":"/testbed/django/b.py"},"1\tdef f():")]
    result=audit_episode(episode(interactions=actions),TASK)
    assert result["candidate_navigation_miss"] and result["causal_failure_label"]=="not_assigned"
    assert result["review_flags"]


def test_valid_alternative_fix_must_not_be_called_navigation_failure():
    actions=[Interaction(1,"str_replace_editor",{"command":"view","path":"/testbed/django/b.py"},"1\tdef f():")]
    result=audit_episode(episode(status="resolved",interactions=actions,patch=PATCH.replace("a.py","b.py"),detail=detail(False)),TASK)
    assert not result["candidate_navigation_miss"] and result["primary_signature"]=="resolved"
    assert result["off_reference_source_edit"] and not result["candidate_off_reference_source_edit"]


def test_patch_rejection_takes_priority_over_unknown_patch_syntax():
    result=audit_episode(episode(patch="garbage",detail={"patch_successfully_applied":False,"resolved":False}),TASK)
    assert result["primary_signature"]=="patch_application_failed"


def test_scratch_only_patch_differs_from_empty_patch():
    result=audit_episode(episode(patch=PATCH.replace("django/a.py","reproduce_error.py")),TASK)
    assert result["primary_signature"]=="auxiliary_only_patch_candidate" and result["patch_nonempty"]
    assert audit_episode(episode(patch=""),TASK)["primary_signature"]=="empty_final_patch"


def test_test_passing_patch_with_protocol_violation_is_not_bad_code():
    result=audit_episode(episode(status="protocol-failed",handoffs=0,detail=detail(False)),TASK)
    assert result["primary_signature"]=="test_passing_patch_protocol_violation"


def test_transport_timeout_excluded_even_when_legacy_score_says_unresolved():
    result=audit_episode(episode(error="litellm.Timeout: APITimeoutError"),TASK)
    assert result["primary_signature"]=="infrastructure_failure" and not result["unsuccessful"]
