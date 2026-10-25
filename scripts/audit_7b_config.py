"""Read-only YAML/source audit. Does not import torchtune or allocate a model."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import yaml
from omegaconf import OmegaConf

PIN = "c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de"
ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "replication/SWE-Gym/scripts/training/openhands/configs/policy/1116-sonnet-4o-491i-32k-qwen25_coder_32b_full-lr1e-4.yaml"
EXPECTED_ORIGINAL_SHA = "773801af555bfb48f55f5a885e9b7a3d93ccec81249eb748400bdc5f610893e4"


def differences(old, new, prefix=""):
    if isinstance(old, dict) and isinstance(new, dict):
        result = {}
        for key in sorted(old.keys() | new.keys()):
            result.update(differences(old.get(key), new.get(key), f"{prefix}.{key}" if prefix else key))
        return result
    return {} if old == new else {prefix: {"old": old, "new": new}}


def locate(source_root, module, name, visited=None):
    """Follow static re-exports to the named function/class definition."""
    visited = set() if visited is None else visited
    assert (module, name) not in visited, (module, name)
    visited.add((module, name))
    path = source_root.joinpath(*module.split("."))
    package = path.is_dir()
    path = path / "__init__.py" if package else path.with_suffix(".py")
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return {"file": str(path.relative_to(source_root)), "line": node.lineno}
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    parent = module if package else module.rsplit(".", 1)[0]
                    target = (importlib.util.resolve_name("." * node.level + (node.module or ""), parent)
                              if node.level else node.module)
                    return locate(source_root, target, alias.name, visited)
    raise AssertionError(f"Missing component: {module}.{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(f"/tmp/swegym-torchtune-compat/upstream/torchtune-{PIN}"))
    parser.add_argument("--report", type=Path, default=ROOT / "docs/replication/7b-config-audit.json")
    args = parser.parse_args()
    baseline_path = ROOT / "configs/replication/openhands-qwen25-coder-7b-full.yaml"
    original_sha = hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()
    assert original_sha == EXPECTED_ORIGINAL_SHA, "Upstream YAML changed"
    original = yaml.safe_load(ORIGINAL.read_text())
    baseline = yaml.safe_load(baseline_path.read_text())
    changed = differences(original, baseline)
    assert set(changed) == {
        "exp_name", "model._component_", "tokenizer.path", "tokenizer.merges_file",
        "checkpointer.checkpoint_dir", "checkpointer.checkpoint_files",
        "dataset.data_files", "batch_size"}
    resolved = OmegaConf.to_container(OmegaConf.load(baseline_path), resolve=True)
    assert resolved["checkpointer"]["output_dir"] == resolved["output_dir"]
    assert resolved["metric_logger"]["group"] == resolved["exp_name"]
    assert resolved["profiler"]["output_dir"] == resolved["output_dir"] + "/profiling_outputs"
    assert baseline["batch_size"] * 4 * baseline["gradient_accumulation_steps"] == 8
    assert baseline["optimizer_in_bwd"] and baseline["gradient_accumulation_steps"] == 1
    assert baseline["tokenizer"]["max_seq_len"] == 32768
    assert resolved["optimizer"]["lr"] == 1e-4
    components = {}
    for section, settings in baseline.items():
        if not isinstance(settings, dict) or "_component_" not in settings:
            continue
        component = settings["_component_"]
        module, name = component.rsplit(".", 1)
        if module.startswith("torchtune"):
            components[component] = locate(args.source_root, module, name)
        else:
            assert component == "torch.optim.AdamW"
            import torch
            assert callable(torch.optim.AdamW)
            components[component] = {"installed_torch": torch.__version__, "callable": True}
    smoke_path = ROOT / "configs/replication/openhands-qwen25-coder-7b-smoke.yaml"
    smoke = yaml.safe_load(smoke_path.read_text())
    smoke_changes = differences(baseline, smoke)
    assert set(smoke_changes) == {"exp_name", "epochs", "max_steps_per_epoch",
        "metric_logger._component_", "metric_logger.project", "metric_logger.group",
        "metric_logger.job_type", "metric_logger.log_dir"}
    assert smoke["epochs"] == 1 and smoke["max_steps_per_epoch"] == 10
    smoke_logger = smoke["metric_logger"]["_component_"]
    module, name = smoke_logger.rsplit(".", 1)
    components[smoke_logger] = locate(args.source_root, module, name)
    OmegaConf.to_container(OmegaConf.load(smoke_path), resolve=True)
    # Verify architecture against the small official HF config already downloaded.
    builder_path = args.source_root / components[baseline["model"]["_component_"]]["file"]
    builder = next(n for n in ast.parse(builder_path.read_text()).body
                   if isinstance(n, ast.FunctionDef) and n.name == "qwen2_5_7b_instruct")
    call = next(n for n in ast.walk(builder) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "qwen2")
    architecture = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    hf = json.loads(Path("/tmp/swegym-torchtune-compat/qwen-tokenizer/config.json").read_text())
    for key, hf_key in dict(vocab_size="vocab_size", num_layers="num_hidden_layers",
                           num_heads="num_attention_heads", num_kv_heads="num_key_value_heads",
                           embed_dim="hidden_size", intermediate_dim="intermediate_size",
                           max_seq_len="max_position_embeddings", norm_eps="rms_norm_eps",
                           rope_base="rope_theta").items():
        assert architecture[key] == hf[hf_key], key
    index = json.loads(Path("/tmp/swegym-torchtune-compat/qwen-tokenizer/model.safetensors.index.json").read_text())
    assert sorted(set(index["weight_map"].values())) == baseline["checkpointer"]["checkpoint_files"]
    launcher = ROOT / "replication/SWE-Gym/scripts/training/openhands/train_torchtune_full.py"
    launcher_text = launcher.read_text()
    for fragment in ['N_GPUS = int(os.environ.get("N_GPUS", 2))',
                     'gpu=modal.gpu.H100(count=N_GPUS)', '--nproc_per_node {n_gpus}',
                     'n_gpus=N_GPUS']:
        assert fragment in launcher_text, fragment
    report = dict(torchtune_revision=PIN, original_sha256=original_sha,
                  baseline_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                  differences=changed, diagnostic_differences=smoke_changes,
                  components=components, model_architecture=architecture,
                  global_batch_size=8, launcher_four_gpu_support="source verified; not executed",
                  validation_scope="YAML/interpolation/static symbols/metadata; no training imports or model allocation")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("PASS: eight expected changes; YAML interpolation; component definitions; 7B metadata; launcher")


if __name__ == "__main__":
    main()
