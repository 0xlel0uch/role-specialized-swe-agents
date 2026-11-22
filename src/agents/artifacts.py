"""Verify trained adapter provenance before an R4/R5 episode."""
import hashlib
import json
from pathlib import Path


def validate_adapters(spec, config):
    if spec.run == "R3":
        if config.get("adapter_artifacts"):
            raise ValueError("R3 cannot declare LoRA artifacts")
        return {}
    artifacts = config.get("adapter_artifacts", {})
    expected = {spec.navigator_model, spec.coder_model}
    if set(artifacts) != expected:
        raise ValueError("Adapter artifact paths must match the served adapter names")
    report = {}
    for name, path in artifacts.items():
        root = Path(path)
        adapter = json.loads((root / "adapter_config.json").read_text())
        provenance = json.loads((root / "provenance.json").read_text())
        if not provenance.get("trained"):
            raise ValueError("Adapter directory contains only a dry run, not trained weights")
        if provenance.get("model_id") != config["base_repository"] or provenance.get("model_revision") != config["base_revision"]:
            raise ValueError("Adapter backbone/revision differs from the experiment")
        if provenance.get("role_protocol_sha256") != config["protocol_sha256"]:
            raise ValueError("Adapter was trained with a different handoff protocol")
        roles = provenance.get("roles", [])
        if spec.run == "R4" and roles:
            raise ValueError("Shared R4 adapter must train the full shared target union")
        if spec.run == "R5" and roles != (["navigator"] if name == spec.navigator_model else ["coder"]):
            raise ValueError("R5 adapter role does not match its served name")
        weights = root / "adapter_model.safetensors"
        if not weights.is_file() or not adapter.get("peft_type") == "LORA":
            raise ValueError("Missing standard LoRA safetensors weights/config")
        report[name] = {"path": str(root), "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                        "provenance_sha256": hashlib.sha256((root / "provenance.json").read_bytes()).hexdigest(),
                        "trajectory_source_sha256": provenance.get("trajectory_source_sha256")}
    if len({r["trajectory_source_sha256"] for r in report.values()}) != 1 or any(not r["trajectory_source_sha256"] for r in report.values()):
        raise ValueError("Role adapters must use the same verified trajectory snapshot")
    return report
