"""Instrument the unmodified pinned single-device recipe; do not replace its loop.

Run only in the user's free Colab session. No cloud provisioning or downloads.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

PIN = "c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de"
MODEL_REVISION = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
DATA_SHA = "ba4c2b791a3a4f858edd41e0ee06fec686b7a35b7eccde892acc962169ea6254"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--torchtune-root", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    report_dir = args.config.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / ("preflight.json" if args.preflight else "training.json")
    report = dict(status="started", torchtune_revision=PIN,
                  model_revision=MODEL_REVISION, python=sys.version,
                  diagnostic_only=True, losses=[], optimizer_steps=[])
    recipe = None
    handles = []
    started = time.perf_counter()
    try:
        import torch
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(args.config)
        OmegaConf.resolve(cfg)
        assert cfg.dtype == "fp32" and cfg.device == "cuda"
        assert not cfg.optimizer_in_bwd and not cfg.compile and not cfg.dataset.packed
        assert cfg.max_steps_per_epoch == 2 and cfg.epochs == 1
        assert cfg.tokenizer.max_seq_len == 2048 and cfg.batch_size == 1
        assert cfg.gradient_accumulation_steps == 1
        assert cfg.model._component_ == "torchtune.models.qwen2_5.qwen2_5_0_5b"
        sha = subprocess.check_output(["git", "-C", str(args.torchtune_root), "rev-parse", "HEAD"], text=True).strip()
        assert sha == PIN, sha
        assert not subprocess.check_output(["git", "-C", str(args.torchtune_root), "diff", "--name-only"], text=True).strip()
        assert torch.cuda.is_available(), "No CUDA GPU in this Colab session"
        assert torch.cuda.get_device_capability() == (7, 5), "This diagnostic targets a T4 (SM75)"
        assert "T4" in torch.cuda.get_device_name()
        report["gpu"] = dict(name=torch.cuda.get_device_name(),
                             capability=list(torch.cuda.get_device_capability()),
                             total_bytes=torch.cuda.get_device_properties(0).total_memory,
                             cuda=torch.version.cuda)
        report["versions"] = {}
        for name in ["torch", "torchvision", "torchao", "datasets", "huggingface-hub",
                     "safetensors", "numpy", "pyarrow", "omegaconf", "triton"]:
            report["versions"][name] = importlib.metadata.version(name)
        report["pip_freeze"] = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
        # Import all components and the entire real recipe before weights download.
        for settings in cfg.values():
            if OmegaConf.is_dict(settings) and "_component_" in settings:
                module_name, attribute = settings._component_.rsplit(".", 1)
                assert callable(getattr(importlib.import_module(module_name), attribute))
        source = args.torchtune_root / "recipes/full_finetune_single_device.py"
        report["recipe_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        spec = importlib.util.spec_from_file_location("swegym_pinned_single_device", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls = module.FullFinetuneRecipeSingleDevice
        if args.preflight:
            report["status"] = "PASS_IMPORTS_ONLY"
            return

        data_path = Path(cfg.dataset.data_files)
        assert hashlib.sha256(data_path.read_bytes()).hexdigest() == DATA_SHA, "Dataset hash mismatch"
        report["dataset_sha256"] = DATA_SHA
        assert not Path(cfg.output_dir).exists(), "Output exists: preserve previous evidence; use a fresh session"
        # Model conversion/loading, dataset conversion and optimizer setup are upstream code.
        recipe = cls(cfg)
        recipe.setup(cfg)
        parameters = [(name, p) for name, p in recipe._model.named_parameters() if p.requires_grad]
        assert sum(p.numel() for _, p in parameters) == 494032768
        assert all(p.dtype == torch.float32 for _, p in parameters)
        report["trainable_parameters"] = sum(p.numel() for _, p in parameters)
        report["supervised_targets_per_example"] = []
        for item in recipe._dataloader.dataset:
            count = sum(int(label != -100) for label in item["labels"][1:])
            assert count > 0, "Truncation removed every assistant target"
            report["supervised_targets_per_example"].append(count)
        assert len(report["supervised_targets_per_example"]) == 2
        optimizer = recipe._optimizer
        assert isinstance(optimizer, torch.optim.AdamW)
        snapshots = {}

        def check_loss(_module, _inputs, output):
            value = float(output.detach())
            assert math.isfinite(value), f"Non-finite loss: {value}"
            report["losses"].append(value)

        def before_step(_optimizer, _args, _kwargs):
            norm_squared = 0.0
            nonzero = 0
            gradient_count = 0
            for name, parameter in parameters:
                gradient = parameter.grad
                assert gradient is not None, f"Missing gradient: {name}"
                assert torch.isfinite(gradient).all().item(), f"Invalid gradient: {name}"
                norm = float(torch.linalg.vector_norm(gradient))
                assert math.isfinite(norm), f"Invalid gradient norm: {name}"
                norm_squared += norm * norm
                nonzero += int(norm > 0)
                gradient_count += 1
                snapshots[name] = parameter.detach().reshape(-1)[:32].clone()
            assert nonzero > 0, "Every gradient is zero"
            report["optimizer_steps"].append(dict(
                step=len(report["optimizer_steps"]) + 1,
                gradient_tensors=gradient_count, nonzero_gradient_tensors=nonzero,
                gradient_l2=math.sqrt(norm_squared),
                learning_rate=_optimizer.param_groups[0]["lr"]))

        def after_step(_optimizer, _args, _kwargs):
            changed = 0
            for name, parameter in parameters:
                assert torch.isfinite(parameter).all().item(), f"Invalid parameter: {name}"
                changed += int(not torch.equal(snapshots[name], parameter.detach().reshape(-1)[:32]))
                state = _optimizer.state[parameter]
                for key in ["exp_avg", "exp_avg_sq"]:
                    assert torch.isfinite(state[key]).all().item(), f"Invalid Adam state: {name}/{key}"
                assert int(state["step"].item()) == len(report["optimizer_steps"])
            assert changed > 0, "No sampled parameter values changed"
            report["optimizer_steps"][-1]["changed_parameter_probes"] = changed
            snapshots.clear()

        handles = [recipe._loss_fn.register_forward_hook(check_loss),
                   optimizer.register_step_pre_hook(before_step),
                   optimizer.register_step_post_hook(after_step)]
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        training_started = time.perf_counter()
        # No custom training loop: upstream forward/loss/backward/step/save are intact.
        recipe.train()
        torch.cuda.synchronize()
        report["training_and_save_seconds"] = time.perf_counter() - training_started
        assert recipe.global_step == 2
        assert len(report["losses"]) == len(report["optimizer_steps"]) == 2
        assert list(Path(cfg.output_dir).rglob("*.safetensors")), "No final checkpoint saved"
        assert hashlib.sha256(data_path.read_bytes()).hexdigest() == DATA_SHA, "Dataset changed"
        report["global_step"] = recipe.global_step
        report["status"] = "PASS_TWO_REAL_OPTIMIZER_STEPS"
    except BaseException:
        report["status"] = "FAIL"
        report["error"] = traceback.format_exc()
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        torch_module = sys.modules.get("torch")
        if torch_module is not None and torch_module.cuda.is_available():
            report["cuda_memory"] = dict(
                peak_allocated_bytes=torch_module.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch_module.cuda.max_memory_reserved())
        try:
            if recipe is not None:
                recipe.cleanup()
        finally:
            for handle in handles:
                handle.remove()
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({key: value for key, value in report.items() if key != "pip_freeze"}, indent=2))
            print("Report:", report_path)


if __name__ == "__main__":
    main()
