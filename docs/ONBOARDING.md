# Teammate onboarding

Updated October 25, 2026. Start here for the current replication work. Older
`setup_plan.md`, `upstream_dependencies.md`, and `decisions.md` contain useful
historical observations, but some paths, budgets and experiment plans are stale.

## 1. What is ready

We are reconstructing the SWE-Gym OpenHands full-parameter fine-tuning experiment
for `Qwen/Qwen2.5-Coder-7B-Instruct`. The intended baseline uses the 491 released
successful trajectories, 32768-token context, global batch 8, learning rate 1e-4
and up to five epochs. LoRA and role specialization are separate later experiments.

| Work | Status |
| --- | --- |
| Released data format and assistant-only masking | Inspected; CPU checks passed |
| 7B training configuration | Written; YAML/source/metadata checks passed |
| Actual packing and five-epoch step count | Counted: 343 packs, 215 steps for the proposed four-GPU allocation |
| Free 0.5B FP32 Colab T4 diagnostic | Passed two real optimizer updates and checkpoint saving |
| Four-GPU 7B memory/throughput diagnostic | Prepared for Modal; not run |
| AWS environment, staging and launcher | Not yet implemented/validated |
| Full 7B fine-tuning and OpenHands evaluation | Not run |

The published policy YAML is for 32B. Our separate 7B YAML is a documented
adaptation, not an original released 7B run manifest. The paper's CodeActAgent 2.1
also differs from the current pinned OpenHands checkout's 2.2. Evaluation revision
selection remains unresolved.

## 2. Clone this project

```bash
git clone https://github.com/0xlel0uch/role-specialized-swe-agents.git
cd role-specialized-swe-agents
git status --short
```

Use the team's agreed branch/commit if these changes have not reached the default
branch. Confirm `notebooks/colab_t4_torchtune_smoke.ipynb` and
`configs/replication/openhands-qwen25-coder-7b-full.yaml` exist.

Everything below assumes commands run from this project root. Do not use
`git add .`: datasets, dependency clones, weights and extracted logs do not belong
in the code commit.

## 3. Choose your first task

**To repeat the verified training diagnostic, go straight to section 5.** The
notebook is self-contained; no local Torch, Docker, AWS, Modal or upstream clone
is necessary. Prepare the JSONL in section 4 if you do not already have it.

**To inspect upstream code locally**, use these exact checkout locations and pins:

```bash
mkdir -p replication
git clone https://github.com/SWE-Gym/SWE-Gym.git replication/SWE-Gym
git -C replication/SWE-Gym checkout --detach b681068ca20628c6987b7416cc4cf03f06b77ba5
git clone https://github.com/SWE-Gym/OpenHands.git replication/OpenHands
git -C replication/OpenHands checkout --detach e644a2ca45c3623b27a7e6c169e3d479f0a87fbc
```

These commands are for missing directories. If a clone already exists, inspect
its status and SHA first; do not overwrite it or discard local changes. The
upstream clones are not submodules and are not included by cloning this project.
Do not commit the nested repositories. No upstream installation is required just
to read their files.

## 4. Get the original training data on CPU

Use Python 3.11 or 3.12. Example below uses an existing `python3.11`; if you do not
have it, use the Colab notebook's managed Python setup instead of replacing your
system Python. No local GPU or model download is needed.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "datasets==3.2.0" "huggingface-hub==0.27.1" \
  "numpy==1.26.4" "pyarrow==18.1.0" "fsspec==2024.9.0"
```

Dataset: `SWE-Gym/OpenHands-SFT-Trajectories`, split `train.success.oss`, revision
`4aaa5a4a4b5861f4799d2336908760c190ac3b17`. The compressed download is about 10 MB;
the exported JSONL is about 32 MiB. Use this pinned export command:

```bash
python - <<'PY'
from pathlib import Path
from datasets import load_dataset

root = Path("data")
jsonl = root / "openhands_sft.jsonl"
saved = root / "openhands-sft-trajectories"
if jsonl.exists() or saved.exists():
    raise SystemExit("Data already exists. Verify it below; do not overwrite it.")
root.mkdir(exist_ok=True)
dataset = load_dataset(
    "SWE-Gym/OpenHands-SFT-Trajectories",
    revision="4aaa5a4a4b5861f4799d2336908760c190ac3b17",
    split="train.success.oss",
)
assert len(dataset) == 491
assert dataset.column_names == ["messages"]
dataset.to_json(jsonl)
dataset.save_to_disk(saved)
print("Rows:", len(dataset))
print("JSONL:", jsonl)
PY
```

Expected: `Rows: 491`, plus JSON export/save progress. The existing convenience
script `scripts/load_data.py` performs a similar export but follows the Hub's
default revision and can overwrite existing data. Use the pinned command above
for this replication.

Verify the file without printing complete trajectories:

```bash
python - <<'PY'
from pathlib import Path
from collections import Counter
import hashlib, json

path = Path("data/openhands_sft.jsonl")
rows = [json.loads(line) for line in path.read_text().splitlines()]
assert len(rows) == 491
roles = Counter()
for row in rows:
    assert isinstance(row["messages"], list) and row["messages"]
    for message in row["messages"]:
        assert isinstance(message["content"], str)
        roles[message["role"]] += 1
digest = hashlib.sha256(path.read_bytes()).hexdigest()
print("Rows:", len(rows))
print("Roles:", dict(roles))
print("SHA256:", digest)
assert digest == "ba4c2b791a3a4f858edd41e0ee06fec686b7a35b7eccde892acc962169ea6254", \
    "Serialization/revision differs from validated input; stop and compare before training."
print("PASS: matches the validated training export")
PY
```

Expected roles: 491 system, 9630 user, 9630 assistant messages. The checksum is
over exact JSONL bytes, so serialization differences can affect it even when
parsed content matches. Investigate a mismatch; do not bypass the notebook's
checksum check or rewrite messages to force a match.

Tool calls are assistant text and execution results are user text. Preserve
that representation. Do not preapply a Hugging Face chat template; torchtune's
tokenizer formats messages. The Arrow copy is for convenience; training and the
Colab notebook use only the JSONL. `/data/` is ignored by Git.

## 5. Repeat the verified free Colab test

1. Open https://colab.research.google.com/ and upload
   `notebooks/colab_t4_torchtune_smoke.ipynb` through File > Upload notebook.
2. Choose Runtime > Change runtime type > T4 GPU on the free hosted tier.
3. Run Step 1 only and confirm T4 availability and free disk space.
4. Continue one section at a time. Do not use Run all; stop on an error and share
   the failed cell/log before changing versions or retrying.

The notebook writes its separate config/runner, creates an isolated Python 3.11
environment, installs the recorded dependency set, fetches the pinned torchtune
source, and import-tests it. It then asks you to upload the unchanged JSONL. Only
after import checks pass does it download the pinned 0.5B model (~0.99 GB).

CPU data checks confirm the selected rows retain targets. The GPU cell calls the
original single-device recipe for two full-parameter FP32 optimizer updates at
context 2048 and batch 1. It asserts finite losses/gradients/Adam state, nonzero
gradients, changed parameter probes, and checkpoint saving. The last cell downloads
a small report ZIP; disconnect/delete the runtime after saving the evidence.

Free GPU availability is not guaranteed. No paid service, AWS account, Modal
account, W&B secret or Drive mount is needed. The notebook does not download 7B
weights. Its small-model changes are explicit diagnostics, not baseline results.

The team's successful run is documented in
[colab-t4-diagnostic.md](replication/colab-t4-diagnostic.md). Evidence is in
[`colab-smoke-reports.zip`](../colab-smoke-reports.zip): reports, dependency freeze,
config and logs. The run used 5.92 GiB peak allocated and 10.23 GiB peak reserved
GPU memory. Preserve this original ZIP; give new runs distinct evidence filenames.

## 6. Find the implemented code and evidence

| File | Purpose |
| --- | --- |
| `configs/replication/openhands-qwen25-coder-7b-full.yaml` | Proposed four-GPU full-fine-tuning baseline |
| `configs/replication/openhands-qwen25-coder-7b-smoke.yaml` | Separate ten-step 7B diagnostic |
| `scripts/smoke_torchtune_7b.py` | Proposed bounded Modal diagnostic; not tested |
| `scripts/audit_7b_config.py` | Static YAML/component/checkpoint-metadata audit |
| `scripts/validate_torchtune_data.py` | CPU token/mask/packing checks and optional full census |
| `configs/diagnostics/colab-qwen25-coder-05b-fp32.yaml` | Successful T4 diagnostic settings |
| `configs/diagnostics/colab-requirements.txt` | Dependency versions used by the Colab setup |
| `scripts/colab_smoke_torchtune.py` | Assertions/hooks around the original single-device recipe |
| `docs/replication/7b-config-audit.json` | Component definitions, config differences and provenance |
| `docs/replication/7b-token-census.json` | Actual packing and five-epoch token/step totals |
| `docs/replication/7b-vs-upstream.diff` | Complete baseline diff against the released 32B config |

### Optional local audit setup

The two CPU audit scripts are developer tools, not necessary for running the
Colab notebook. They currently expect a downloaded source/tokenizer cache under
`/tmp/swegym-torchtune-compat`. Cloning this project does not supply that cache.
They also require a CPU-capable Torch installation and their Python dependencies;
the small data-only environment in section 4 is not sufficient. Reuse a suitable
environment rather than installing GPU packages on a laptop just for these checks.

To prepare the expected cache (source and small tokenizer/metadata files only):

```bash
mkdir -p /tmp/swegym-torchtune-compat/upstream
git clone https://github.com/pytorch/torchtune.git \
  /tmp/swegym-torchtune-compat/upstream/torchtune-c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de
git -C /tmp/swegym-torchtune-compat/upstream/torchtune-c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de \
  checkout --detach c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de
python - <<'PY'
from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download

cache = Path("/tmp/swegym-torchtune-compat")
source = cache / "upstream/torchtune-c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de"
shutil.copytree(source / "torchtune", cache / "torchtune", dirs_exist_ok=True)
for name in ["vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json",
             "config.json", "model.safetensors.index.json"]:
    hf_hub_download(
        "Qwen/Qwen2.5-Coder-7B-Instruct", filename=name,
        revision="c03e6d358207e414f1eca0bb1891e29f1db0e242",
        local_dir=cache / "qwen-tokenizer",
    )
print("Source and metadata cached; no model weights downloaded.")
PY
```

Use these clone commands only when the destination is absent. The config audit
also needs the pinned `replication/SWE-Gym` checkout from section 3. After cache
and dependencies are available:

```bash
python scripts/audit_7b_config.py
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 python scripts/validate_torchtune_data.py
```

Expected final lines start with `PASS`. The optional full census command is:

```bash
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 python scripts/validate_torchtune_data.py \
  --census-report /tmp/my-7b-token-census.json
```

It reads all 491 rows, tokenizes/packs on CPU and writes only the report/cache.
Use a temporary report path for comparison so existing evidence is preserved.
The config audit's default report path is the tracked JSON; inspect any resulting
diff rather than committing machine-specific changes automatically.

## 7. Before a 7B run

The detailed baseline is in [7b-training-config.md](replication/7b-training-config.md).
Staging requirements and the proposed paid diagnostic are in
[preflight-review.md](replication/preflight-review.md).

Required base model: `Qwen/Qwen2.5-Coder-7B-Instruct`, revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242`, approximately 14.19 GiB of weights.
The configuration names four checkpoint shards, config.json and tokenizer files.
These weights have not been staged by this project. Download them onto the
approved training host as a separate setup step, not onto a teammate's laptop.

The baseline paths currently refer to Modal mounts (`/llm-weights` and `/dataset`).
They are not local project paths. An AWS run needs an explicit mount/path setup
and launch procedure; those are still to be implemented and tested. The existing
Modal diagnostic is not an AWS launcher. AWS credits do not directly fund Modal.

Before spending money, agree on the platform, account access, hardware allocation
and quote. Then validate dependencies and staged inputs on CPU, run a short 7B
GPU diagnostic, measure memory/throughput/checkpointing, and estimate the full
run before starting it. Four-GPU BF16/FSDP, optimizer-in-backward, compiled 32k
packed attention and 7B checkpoint loading remain untested. Colab success does
not establish that those features work.

Do not change the baseline to LoRA, a shorter context or a different global batch
and call it the original replication. Keep experiments in separate configurations
and record each deviation. No OpenHands evaluation is required for this onboarding
step; its environment/runtime setup and agent-version discrepancy remain later work.

## 8. What to commit and share

Commit source, separate configs, notebooks, docs and the small verified evidence
ZIP. Keep datasets, nested dependency clones, model weights and checkpoints out
of commits. Root `config.yaml`, `reports/`, `output/` and console/installation logs
are extracted duplicates of the ZIP, not additional source files.

When reporting an error, share the command or notebook step, full traceback,
dependency freeze, GPU/driver information and config. Never include credentials.
When reporting success, distinguish the diagnostic from the full 7B baseline and
retain the corresponding report/archive and commit identifiers.
