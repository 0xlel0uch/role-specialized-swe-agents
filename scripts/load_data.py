from datasets import load_dataset
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(parents=True, exist_ok=True)

dataset = load_dataset(
    "SWE-Gym/OpenHands-SFT-Trajectories",
    split="train.success.oss"
)

print(len(dataset))
print(dataset.column_names)
print(dataset[0])

# Export JSONL for training
dataset.to_json(data_dir / "openhands_sft.jsonl")

# Save Hugging Face Dataset for future use
dataset.save_to_disk(data_dir / "openhands-sft-trajectories")