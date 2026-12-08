"""Run one common R3/R4/R5 episode using an existing vLLM and prepared runtime."""
import argparse
import hashlib
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.two_phase import OpenAIClient, RunSpec, run_episode
from src.agents.openhands_runtime import OpenHandsExecutor, validate_public_task
from src.agents.artifacts import validate_adapters
from src.data.role_split import DEFAULT_PROTOCOL, load_protocol
from src.data.role_export import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--task", type=Path, required=True, help="Public task fields only; no gold patch or tests")
    p.add_argument("--system-template", type=Path, required=True)
    p.add_argument("--tokenizer-json", type=Path, required=True)
    p.add_argument("--openhands-checkout", type=Path, default=Path("replication/OpenHands"))
    p.add_argument("--runtime-image", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true", help="Without this, validate inputs and print a plan only")
    args = p.parse_args()
    config = json.loads(args.config.read_text())
    spec = RunSpec(**config["controller"])
    if digest(load_protocol(DEFAULT_PROTOCOL)) != config["protocol_sha256"]:
        p.error("Protocol changed since this run plan; freeze a new plan")
    system = args.system_template.read_text()
    if hashlib.sha256(system.encode()).hexdigest() != config["base_system_sha256"]:
        p.error("System template differs from the frozen training/evaluation protocol")
    task = json.loads(args.task.read_text())
    validate_public_task(task)
    if args.output.exists():
        p.error("Output already exists; preserve the old attempt and choose a new path")
    if not args.execute:
        print(json.dumps({"plan": asdict(spec), "task": task["instance_id"], "execute": False}, indent=2))
        return 0
    from tokenizers import Tokenizer
    artifacts = validate_adapters(spec, config)
    token = Tokenizer.from_file(str(args.tokenizer_json))
    class Adapter:
        def encode(self, text, add_special_tokens=False):
            return token.encode(text, add_special_tokens=add_special_tokens).ids
    args.output.mkdir(parents=True, exist_ok=False)
    def save(result):
        result["instance_id"] = task["instance_id"]
        result["declared_config"] = config
        result["adapter_artifacts"] = artifacts
        temporary = args.output / "result.tmp"
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(args.output / "result.json")
    client = OpenAIClient(config["base_url"], os.environ.get("VLLM_API_KEY", "local-only-key"))
    executor = None
    try:
        executor = OpenHandsExecutor(args.openhands_checkout, args.runtime_image, task)
        # Use the pinned scaffold's public instruction formatter, never its gold-
        # bearing instance initialization helper.
        import pandas as pd
        from types import SimpleNamespace
        os.environ["USE_HINT_TEXT"] = "false"
        from evaluation.swe_bench.run_infer import get_instruction
        instruction = get_instruction(pd.Series(task), SimpleNamespace(agent_class="CodeActAgent"))
        result = run_episode(spec, load_protocol(DEFAULT_PROTOCOL), system,
                             instruction, executor, client, Adapter(), save=save)
        (args.output / "model.patch").write_text(result.get("git_patch", ""))
        (args.output / "prediction.swebench.jsonl").write_text(json.dumps({"instance_id": task["instance_id"],
            "model_name_or_path": spec.run, "model_patch": result.get("git_patch", "")}) + "\n")
        print(json.dumps({k: result[k] for k in ("status", "turns", "handoffs", "wall_seconds")}, indent=2))
    except Exception as error:
        save({"status": "infrastructure-failed", "phase": "setup", "error": f"{type(error).__name__}: {error}"})
        raise
    finally:
        if executor:
            executor.close()
    return 0 if result["status"] == "agent-finished" else 1


if __name__ == "__main__":
    raise SystemExit(main())
