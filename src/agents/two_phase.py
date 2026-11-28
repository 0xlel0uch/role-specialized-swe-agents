"""Common text-tool controller for R3/R4/R5; no gold data enters this module."""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import PurePosixPath
import re
import time
import urllib.request

from src.data.role_split import Action, augment_system, classify, numbered_lines, repo_rel
from src.data.role_export import digest
from src.agents.loop_detection import LOOP_POLICY, LoopDetector


@dataclass(frozen=True)
class RunSpec:
    run: str
    base_model: str
    navigator_model: str
    coder_model: str
    max_turns: int = 30
    max_context_tokens: int = 32768
    max_output_tokens: int = 4096
    temperature: float = 0.0

    def __post_init__(self):
        if self.run not in {"R3", "R4", "R5"} or self.max_turns < 1:
            raise ValueError("Invalid run/budget")
        if self.max_context_tokens <= self.max_output_tokens or self.max_output_tokens < 1:
            raise ValueError("Invalid token budget")
        if self.run == "R3" and not self.navigator_model == self.coder_model == self.base_model:
            raise ValueError("R3 must use the base served model in both phases")
        if self.run == "R4" and (self.navigator_model != self.coder_model or self.navigator_model == self.base_model):
            raise ValueError("R4 must use one shared adapter served name")
        if self.run == "R5" and (self.navigator_model == self.coder_model or self.base_model in {self.navigator_model, self.coder_model}):
            raise ValueError("R5 requires separate adapter served names")

    def model(self, phase):
        return self.navigator_model if phase == "navigator" else self.coder_model


def parse_one(content):
    matches = list(re.finditer(r"<function=([\w-]+)>(.*?)</function>\s*", content, re.S))
    if len(matches) != 1 or content[matches[0].end():].strip() or len(re.findall(r"<function=", content)) != 1:
        raise ValueError("Emit exactly one complete function call")
    body = matches[0][2]
    params = re.findall(r"<parameter=([\w-]+)>(.*?)</parameter>", body, re.S)
    if len({k for k, _ in params}) != len(params):
        raise ValueError("Duplicate tool parameter")
    if re.sub(r"<parameter=[\w-]+>.*?</parameter>", "", body, flags=re.S).strip():
        raise ValueError(
            "Unexpected tool body. Put the parameter name inside the opening tag: "
            "<parameter=command>value</parameter>, NOT <parameter>command</parameter>value. "
            "Supply every required parameter. For example:\n"
            "<function=execute_bash>\n<parameter=command>pwd</parameter>\n</function>\n"
            "For str_replace_editor view, supply both command and path parameters."
        )
    return Action(matches[0][1], {k: v.strip("\n") for k, v in params})


PARAMETER_REPAIR_POLICY = "xml-parameter-tags-v1"


def parse_with_repairs(content):
    """Repair only two unambiguous parameter opening-tag spellings.

    Preserve value bytes, require an existing value closing tag, and never infer
    missing arguments or edit code. Strict parsing is retried after the repair.
    """
    try:
        return parse_one(content), content, []
    except ValueError as original:
        matches = list(re.finditer(r"<function=([\w-]+)>(.*?)</function>\s*", content, re.S))
        if len(matches) != 1 or len(re.findall(r"<function=", content)) != 1 or content[matches[0].end():].strip():
            raise original
        match = matches[0]
        allowed = {"execute_bash": {"command"}, "str_replace_editor": {
            "command", "path", "file_text", "old_str", "new_str", "insert_line", "view_range"},
            "handoff_to_coder": {"handoff"}}.get(match[1], set())
        body, cursor, chunks, repairs = match[2], 0, [], []
        opener = re.compile(r"\s*(<parameter=([\w-]+)>|<parameter>([\w-]+)</parameter>|<parameter>([\w-]+)>)")
        while body[cursor:].strip():
            opening = opener.match(body, cursor)
            if opening is None:
                raise original
            name = opening[2] or opening[3] or opening[4]
            if name not in allowed:
                raise original
            end = body.find("</parameter>", opening.end())
            if end < 0:
                raise original
            value = body[opening.end():end]
            if "<parameter" in value or "</parameter" in value:
                raise original  # ambiguous nesting, not a lexical tag repair
            canonical = f"<parameter={name}>"
            if opening[1] != canonical:
                repairs.append({"parameter": name, "original_opening": opening[1], "canonical_opening": canonical})
            chunks.append(canonical + value + "</parameter>\n")
            cursor = end + len("</parameter>")
        if not repairs:
            raise original
        normalized = content[:match.start(2)] + "".join(chunks) + content[match.end(2):]
        return parse_one(normalized), normalized, repairs


def validate_handoff(payload, inspected):
    value = json.loads(payload)
    if not isinstance(value, dict) or set(value) != {"files"} or not isinstance(value["files"], list):
        raise ValueError("Handoff must be an object with a files list")
    paths = set()
    for file in value["files"]:
        if not isinstance(file, dict) or set(file) != {"path", "functions", "line_ranges"}:
            raise ValueError("Invalid handoff file schema")
        path = file["path"]
        if not isinstance(path, str) or PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts or path in paths:
            raise ValueError("Handoff paths must be unique repository-relative paths")
        if path not in inspected or not inspected[path]:
            raise ValueError("Handoff file was not successfully inspected")
        paths.add(path)
        if not isinstance(file["functions"], list) or not isinstance(file["line_ranges"], list):
            raise ValueError("Functions and line_ranges must be lists")
        for bounds in file["line_ranges"]:
            if not isinstance(bounds, list) or len(bounds) != 2 or any(type(n) is not int for n in bounds):
                raise ValueError("Invalid line range")
            lo, hi = bounds
            if lo < 1 or hi < lo or hi - lo > len(inspected[path]) or any(n not in inspected[path] for n in range(lo, hi + 1)):
                raise ValueError("Handoff range was not observed")
        for fn in file["functions"]:
            if not isinstance(fn, dict) or set(fn) != {"name", "line"} or not isinstance(fn["name"], str) or type(fn["line"]) is not int:
                raise ValueError("Invalid function location")
            code = inspected[path].get(fn["line"], "")
            if not re.search(r"\b(?:def|class)\s+" + re.escape(fn["name"]) + r"\b", code):
                raise ValueError("Handoff function was not observed")
    return value


def compact_messages(messages, tokenizer, budget, handoff_index=None):
    """Request-only middle compaction; never discard task, handoff or latest pair."""
    sizes = [len(tokenizer.encode(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n", add_special_tokens=False)) for m in messages]
    reserve = len(tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False))
    if sum(sizes) + reserve <= budget:
        return deepcopy(messages), []
    anchors = {0, 1, len(messages) - 1}
    if len(messages) > 2:
        anchors.add(len(messages) - 2)
    if handoff_index is not None:
        anchors.update({handoff_index, handoff_index + 1})
    required = sum(sizes[i] for i in anchors) + reserve
    if required > budget:
        raise ValueError("Pinned system/task/handoff/latest interaction exceeds context budget")
    keep = set(anchors)
    for i in reversed(range(2, len(messages))):
        if i in keep:
            continue
        if required + sizes[i] > budget:
            break
        keep.add(i)
        required += sizes[i]
    return [deepcopy(messages[i]) for i in sorted(keep)], [i for i in range(len(messages)) if i not in keep]


class OpenAIClient:
    """No automatic retries: failed requests stay attributable to their episode."""
    def __init__(self, base_url, api_key="local-only-key", timeout=600):
        self.base_url, self.api_key, self.timeout = base_url.rstrip("/"), api_key, timeout

    def request(self, suffix, payload=None):
        request = urllib.request.Request(self.base_url + suffix,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def check_models(self, spec):
        catalog = self.request("/models")
        ids = {item["id"] for item in catalog["data"]}
        if not {spec.base_model, spec.navigator_model, spec.coder_model} <= ids:
            raise ValueError("Required base/adapter served names are unavailable")
        return catalog

    def complete(self, model, messages, spec):
        result = self.request("/chat/completions", {"model": model, "messages": messages,
            "temperature": spec.temperature, "top_p": 1.0,
            "max_tokens": spec.max_output_tokens, "stop": ["</function"]})
        content = result["choices"][0]["message"].get("content") or ""
        # vLLM omits the configured stop substring from its response.
        if result["choices"][0].get("finish_reason") == "stop" and "<function=" in content and "</function>" not in content:
            content += "</function>"
        return content, result.get("usage", {})


def run_episode(spec, protocol, system, instruction, executor, client, tokenizer, *, save=None):
    """Executor owns exactly one sandbox for the entire episode, including handoff."""
    started = time.monotonic()
    messages = [{"role": "system", "content": augment_system(system, protocol)}, {"role": "user", "content": instruction}]
    result = {"run": spec.run, "protocol_sha256": digest(protocol), "status": "running",
              "parameter_repair_policy": PARAMETER_REPAIR_POLICY,
              "messages": messages, "events": [], "handoffs": 0, "turns": 0,
              "prompt_tokens": 0, "completion_tokens": 0, "error": None}
    phase, handoff_index = "navigator", None
    inspected, scratch = {}, set()
    def persist():
        result["wall_seconds"] = time.monotonic() - started
        if save:
            save(deepcopy(result))
    try:
        loop_detector = LoopDetector() if spec.run in {"R4", "R5"} else None
        result["loop_detection"] = {"policy": LOOP_POLICY if loop_detector else "disabled-legacy-R3",
                                    "detected": False}
        result["model_catalog"] = client.check_models(spec)
        for turn in range(spec.max_turns):
            request, omitted = compact_messages(messages, tokenizer, spec.max_context_tokens - spec.max_output_tokens, handoff_index)
            event = {"turn": turn + 1, "phase": phase, "model": spec.model(phase), "omitted_message_indices": omitted}
            result["events"].append(event)
            result["turns"] += 1
            before = time.monotonic()
            content, usage = client.complete(event["model"], request, spec)
            event.update(usage=usage, model_seconds=time.monotonic() - before)
            for key in ("prompt_tokens", "completion_tokens"):
                result[key] += usage.get(key, 0) or 0
            messages.append({"role": "assistant", "content": content})
            action = None
            try:
                action, canonical, repairs = parse_with_repairs(content)
                if repairs:
                    event.update(raw_content=content, parameter_tag_repairs=repairs)
                    messages[-1]["content"] = canonical
                event["tool"] = action.fn
                if action.fn == protocol["handoff_function"]:
                    if phase != "navigator" or set(action.params) != {protocol["handoff_parameter"]}:
                        raise ValueError("Exactly one handoff is allowed, from navigator only")
                    validate_handoff(action.params[protocol["handoff_parameter"]], inspected)
                    handoff_index = len(messages) - 1
                    messages.append({"role": "user", "content": "EXECUTION RESULT of [" + action.fn + "]:\n" + protocol["handoff_observation"]})
                    result["handoffs"] = 1
                    phase = "coder"
                    if loop_detector:
                        loop_detector.reset()
                elif action.fn == "finish":
                    result["status"] = "agent-finished" if phase == "coder" else "navigator-finished-without-handoff"
                    break
                else:
                    if action.fn not in {"execute_bash", "str_replace_editor"}:
                        raise ValueError("Unsupported tool")
                    label, path = classify(action, root=executor.repo_root, scratch_paths=scratch)
                    if phase == "navigator" and label == "EDIT":
                        raise ValueError("Navigator must hand off before editing source")
                    fingerprint = executor.source_fingerprint() if phase == "navigator" else None
                    observation = executor.execute(action)
                    if loop_detector:
                        loop_detector.record_execution(executor.last_native_event_pair)
                    if phase == "navigator" and executor.source_fingerprint() != fingerprint:
                        result["status"] = "navigation-source-edit-violation"
                        event["error"] = "Runtime source changed before handoff; episode stopped, changes preserved for audit"
                        messages.append({"role": "user", "content": observation})
                        break
                    if phase == "navigator" and label == "SCRATCH" and path and action.params.get("command") == "create":
                        scratch.add(path)
                    if phase == "navigator" and label == "VIEW" and path:
                        inspected.setdefault(path, {}).update(numbered_lines(observation))
                    messages.append({"role": "user", "content": "EXECUTION RESULT of [" + action.fn + "]:\n" + observation})
            except (ValueError, TypeError, KeyError) as error:
                event["error"] = str(error)
                messages.append({"role": "user", "content": "Tool error: " + str(error)})
                if loop_detector:
                    loop_detector.record_error(action, content, error)
            if loop_detector and loop_detector.is_stuck():
                result["status"] = "stuck-in-loop"
                result["loop_detection"].update(detected=True, after_turn=turn + 1, phase=phase)
                event["loop_detected"] = True
                persist()
                break
            persist()
        else:
            result["status"] = "turn-limit"
    except Exception as error:
        result["status"], result["error"] = "infrastructure-failed", f"{type(error).__name__}: {error}"
    finally:
        result["final_phase"] = phase
        try:
            result["git_patch"] = executor.collect_patch()
        except Exception as error:
            result["patch_collection_error"] = str(error)
            result["status"] = "infrastructure-failed"
        persist()
    return result
