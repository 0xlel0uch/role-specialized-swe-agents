# Delta paths for smemon1 / course account bjop-delta-gpu.
# Source from the repository root before preflight or sbatch.
# Override any variable in the environment; this file only fills defaults.

: "${DELTA_ACCOUNT:=bjop-delta-gpu}"
: "${DELTA_PARTITION:=gpuA40x4}"
: "${DELTA_WORK:=/work/hdd/bjop/${USER:-smemon1}}"
: "${DELTA_REPO:=${DELTA_WORK}/role-specialized-swe-agents}"
: "${DELTA_PYTHON:=${HOME}/envs/delta-env/bin/python}"
: "${LOCAL_MODEL_PATH:=${DELTA_WORK}/models/Qwen2.5-Coder-7B-Instruct}"
: "${HF_HOME:=${DELTA_WORK}/hf_cache}"
: "${XDG_CACHE_HOME:=${DELTA_WORK}/.cache}"
: "${TRANSFORMERS_CACHE:=${HF_HOME}/transformers}"
: "${R4_CONFIG:=configs/lora/R4-shared.yaml}"
: "${R4_DATA:=data/role_split_v3/train.shared.jsonl}"

export DELTA_ACCOUNT DELTA_PARTITION DELTA_WORK DELTA_REPO DELTA_PYTHON
export LOCAL_MODEL_PATH HF_HOME XDG_CACHE_HOME TRANSFORMERS_CACHE
export R4_CONFIG R4_DATA
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
