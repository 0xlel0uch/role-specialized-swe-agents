"""APPROVAL REQUIRED before invoking: billed four-H100 diagnostic, not training baseline.

Uses the authors' image dependencies, pinned recipe, volumes and tune command.
Adds time/resource limits and local metrics; does not download model weights.
Modal is deliberately not installed by this script.
"""
import os
from pathlib import Path
import signal
import subprocess
import time

import modal
import yaml

PIN = "c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de"
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("torch", "torchvision", "torchao", "wandb",
                      f"torchtune@git+https://github.com/pytorch/torchtune.git@{PIN}")
         # Import failures are caught in the CPU image build, before GPU allocation.
         .run_commands("python -c 'import torch, torchtune; "
                       "from torch.distributed._composable.fsdp import fully_shard; "
                       "from torchtune.models.qwen2_5 import qwen2_5_7b_instruct; "
                       "from torchtune.training import FullModelHFCheckpointer'"))

app = modal.App("swegym-7b-diagnostic")
weights = modal.Volume.from_name("llm-weights", create_if_missing=False)
data = modal.Volume.from_name("dataset", create_if_missing=False)


@app.function(image=image, gpu="H100:4", cpu=(8.0, 8.0),
              memory=(131072, 196608), timeout=900, startup_timeout=60,
              retries=0, max_containers=1, scaledown_window=2,
              volumes={"/llm-weights": weights, "/dataset": data})
def run_smoke(config: dict):
    # The caller must stage all weights/data in a separately approved setup step.
    required = [Path(config["checkpointer"]["checkpoint_dir"]) / name
                for name in config["checkpointer"]["checkpoint_files"]]
    required += [Path(config["tokenizer"]["path"]),
                 Path(config["tokenizer"]["merges_file"]),
                 Path(config["checkpointer"]["checkpoint_dir"]) / "config.json",
                 Path(config["dataset"]["data_files"])]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Staged inputs missing; this check is inside the billed GPU container: {missing}"
        )
    output = Path("/llm-weights/outputs") / config["exp_name"]
    if output.exists():
        raise FileExistsError(f"Diagnostic output already exists: {output}")
    output.mkdir(parents=True)
    config_path = output / "diagnostic-config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    command = ["tune", "run", "--nnodes", "1", "--nproc_per_node", "4",
               "full_finetune_distributed", "--config", str(config_path)]
    # Offline operation makes accidental model downloads impossible in this task.
    environment = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    sampler = None
    process = None
    started = time.monotonic()
    try:
        with (output / "gpu-metrics.csv").open("w") as gpu_log:
            sampler = subprocess.Popen([
                "nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu",
                "--format=csv", "--loop=1"], stdout=gpu_log)
            with (output / "console.log").open("w") as log:
                process = subprocess.Popen(command, env=environment,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    returncode = process.wait(timeout=780)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise RuntimeError("Diagnostic stopped at the 780-second subprocess limit")
                if returncode:
                    raise RuntimeError(f"Diagnostic exited {returncode}; inspect {output}/console.log")
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait(timeout=10)
        (output / "elapsed-seconds.txt").write_text(str(time.monotonic() - started) + "\n")
        weights.commit()
    return str(output)


@app.local_entrypoint()
def main(config: str):
    cfg = yaml.safe_load(Path(config).read_text())
    assert cfg["exp_name"] == "diagnostic-only-swegym-7b-4xh100-10steps"
    assert cfg["epochs"] == 1 and cfg["max_steps_per_epoch"] == 10
    assert cfg["batch_size"] == 2 and cfg["gradient_accumulation_steps"] == 1
    assert cfg["optimizer_in_bwd"] and cfg["tokenizer"]["max_seq_len"] == 32768
    assert cfg["metric_logger"]["_component_"] == "torchtune.training.metric_logging.DiskLogger"
    print(run_smoke.remote(config=cfg))
