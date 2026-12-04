"""Read-only R4 training/window/prompt alignment audit; no model calls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.two_phase import parse_one, parse_with_repairs, validate_handoff
from src.data.role_split import DEFAULT_PROTOCOL, VIEW, augment_system, load_protocol, numbered_lines, parse_turns
from src.training.dataset import IGNORE_INDEX, format_turn
from src.training.phase_windows import phase_windows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(data, adapter, smoke, tokenizer_path):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    class Encoding:
        def encode(self, text, add_special_tokens=False):
            return tokenizer.encode(text, add_special_tokens=add_special_tokens).ids
    token = Encoding()
    provenance = json.loads((adapter / "provenance.json").read_text())
    trajectories = [json.loads(l) for l in (data / "trajectories.jsonl").read_text().splitlines()]
    manifests = [json.loads(l) for l in (data / "train.shared.jsonl").read_text().splitlines()]
    length = provenance["max_seq_len"]
    for row in manifests:
        row["window_policy"]["max_seq_len"] = length
    reconstructed = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in manifests).encode()
    manifest_sha = hashlib.sha256(reconstructed).hexdigest()
    if manifest_sha != provenance["data_sha256"]:
        raise ValueError("Cannot reproduce the adapter's training manifest; request the actual Delta export")
    if sha(data / "trajectories.jsonl") != provenance["trajectory_source_sha256"]:
        raise ValueError("Trajectory snapshot mismatch")
    system = augment_system((data / "base_system_prompt.txt").read_text(), load_protocol(DEFAULT_PROTOCOL))
    report = {"adapter_experiment": provenance["experiment_id"], "training_max_seq_len": length,
              "reconstructed_manifest_sha256": manifest_sha, "manifest_matches_provenance": True,
              "trajectory_snapshot_matches": True, "trajectories": len(trajectories),
              "system_prompt_matches_training": 0, "teacher_handoff_validation_failures": [],
              "handoff_supervision_failures": [], "roles_supervised_tokens": Counter(),
              "training_repositories": Counter(), "navigator_action_labels": Counter(),
              "teacher_tool_parse_failures": Counter(), "teacher_tool_parse_failure_examples": [],
              "teacher_free_text_targets": Counter(), "teacher_terminal_free_text_trajectories": 0,
              "windows": 0, "handoff_target_tokens": 0, "handoff_supervision_windows": 0,
              "training_navigator_turns": [], "smoke": []}
    for index, (trajectory, manifest) in enumerate(zip(trajectories, manifests)):
        messages = trajectory["messages"]
        handoff = trajectory["handoff_message_index"]
        report["system_prompt_matches_training"] += messages[0]["content"] == system
        owner, repo_issue = trajectory["instance_id"].split("__", 1)
        report["training_repositories"][owner + "/" + repo_issue.rsplit("-", 1)[0]] += 1
        seen = {}
        turns = parse_turns(messages[:handoff])
        report["training_navigator_turns"].append(len(turns))
        for turn in turns:
            report["navigator_action_labels"][turn.label] += 1
            if turn.label == VIEW and turn.path:
                seen.setdefault(turn.path, {}).update(numbered_lines(turn.observation))
        try:
            validate_handoff(parse_one(messages[handoff]["content"]).params["handoff"], seen)
        except Exception as error:
            report["teacher_handoff_validation_failures"].append({"trajectory_index": index, "error": str(error)})
        for message_index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            try:
                parse_with_repairs(message["content"])
            except (ValueError, TypeError, KeyError) as error:
                phase = trajectory["assistant_roles"][message_index]
                report["teacher_tool_parse_failures"][phase] += 1
                if "<function=" not in message["content"]:
                    report["teacher_free_text_targets"][phase] += 1
                if len(report["teacher_tool_parse_failure_examples"]) < 5:
                    report["teacher_tool_parse_failure_examples"].append({"trajectory_index": index,
                        "message_index": message_index, "error": str(error), "content": message["content"][:200]})
        terminal = next(m for m in reversed(messages) if m["role"] == "assistant")
        report["teacher_terminal_free_text_trajectories"] += "<function=" not in terminal["content"]
        row = {**manifest, **{k: trajectory[k] for k in ("messages", "assistant_roles", "handoff_message_index")}}
        target = token.encode(format_turn("assistant", messages[handoff]["content"]))
        target_windows = 0
        for window in phase_windows(row, token, length):
            report["windows"] += 1
            for role in ("navigator", "coder"):
                report["roles_supervised_tokens"][role] += sum(t != IGNORE_INDEX for t in getattr(window, role + "_labels"))
            # Find the entire handoff under navigator loss, not just visible as
            # pinned/overlapping masked context in subsequent coder windows.
            labels = window.navigator_labels
            positions = [i for i, value in enumerate(labels) if value == target[0]]
            target_windows += sum(labels[p:p + len(target)] == target for p in positions)
        if target_windows != 1:
            report["handoff_supervision_failures"].append({"trajectory_index": index, "supervised_copies": target_windows})
        report["handoff_supervision_windows"] += target_windows
        report["handoff_target_tokens"] += len(target) * target_windows
        if (index + 1) % 100 == 0:
            print(f"Audited {index + 1}/{len(trajectories)} trajectories", flush=True)
    report["roles_supervised_tokens_match_provenance"] = dict(report["roles_supervised_tokens"]) == provenance["metrics"]["role_tokens"]
    report["windows_match_provenance"] = report["windows"] == provenance["metrics"]["n_examples"]
    report["handoff_fraction_of_navigator_target_tokens"] = report["handoff_target_tokens"] / report["roles_supervised_tokens"]["navigator"]
    for path in sorted(smoke.glob("episodes/*/infer/result.json")):
        result = json.loads(path.read_text())
        train_task = next(m["content"] for m in trajectories[0]["messages"] if m["role"] == "user")
        training_suffix = train_task.split("</pr_description>", 1)[-1]
        evaluation_suffix = result["messages"][1]["content"].split("</pr_description>", 1)[-1]
        prompt_sizes = [(e["turn"], e.get("usage", {}).get("prompt_tokens", 0)) for e in result["events"]]
        report["smoke"].append({"instance_id": result["instance_id"], "status": result["status"],
            "turns": result["turns"], "handoffs": result["handoffs"],
            "system_prompt_identical_to_training": result["messages"][0]["content"] == system,
            "evaluation_max_context_tokens": result["declared_config"]["controller"]["max_context_tokens"],
            "peak_prompt_tokens": max((n for _, n in prompt_sizes), default=0),
            "first_prompt_exceeding_training_length": next((turn for turn, n in prompt_sizes if n > length), None),
            "prompts_exceeding_training_length": sum(n > length for _, n in prompt_sizes),
            "weights_sha256_match_local_adapter": result["adapter_artifacts"]["r4-shared"]["weights_sha256"] == sha(adapter / "adapter_model.safetensors"),
            "instruction_suffix_matches_after_repo_workspace_normalization": training_suffix.replace("/repo directory", "/workspace directory") == evaluation_suffix,
            "omitted_history_turns": sum(bool(e.get("omitted_message_indices")) for e in result["events"]),
            "controller_errors": dict(Counter(e["error"] for e in result["events"] if e.get("error")))})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/role_split_v3")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/aws_role_evidence/R4-alignment-audit-20261127.json")
    args = parser.parse_args()
    result = audit(args.data, args.adapter, args.smoke, ROOT / "data/tokenizers/qwen25-coder-7b-c03e6d/tokenizer.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "training_navigator_turns"}, indent=2))
