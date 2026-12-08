"""Count real token exposure for an exported role split; no model weights needed."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.dataset import format_turn


def audit_phases(args, tok, summary):
    from src.training.dataset import iter_sft_rows, IGNORE_INDEX
    from src.training.phase_windows import phase_windows, as_example

    class Adapter:
        def encode(self, text, add_special_tokens=False):
            return tok.encode(text, add_special_tokens=add_special_tokens).ids

    adapter = Adapter()
    counts = {f'{partition}.{role}': Counter(windows=0, input_tokens=0, supervised_tokens=0)
              for partition in ('train', 'validation') for role in ('shared', 'navigator', 'coder')}
    largest = 0
    for partition in ("train", "validation"):
        for row in iter_sft_rows(args.split / f"{partition}.shared.jsonl"):
            expected = {role: sum(len(adapter.encode(format_turn(m["role"], m["content"])))
                                  for m, label in zip(row["messages"], row["assistant_roles"]) if label == role)
                        for role in ("navigator", "coder")}
            actual = Counter()
            for window in phase_windows(row, adapter, args.max_seq_len):
                largest = max(largest, len(window.input_ids))
                assert all(n == IGNORE_INDEX or c == IGNORE_INDEX for n, c in zip(window.navigator_labels, window.coder_labels))
                for role in ("shared", "navigator", "coder"):
                    ex = as_example(window, role)
                    if ex is None:
                        continue
                    c = counts.setdefault(partition + "." + role, Counter())
                    c["windows"] += 1
                    c["input_tokens"] += len(ex.input_ids)
                    c["supervised_tokens"] += ex.n_supervised
                    actual[role] += ex.n_supervised
            assert actual["navigator"] == expected["navigator"], row["trajectory_id"]
            assert actual["coder"] == expected["coder"], row["trajectory_id"]
            assert actual["shared"] == actual["navigator"] + actual["coder"]
    return {"policy": summary["policy"], "tokenizer_sha256": hashlib.sha256(args.tokenizer_json.read_bytes()).hexdigest(),
            "max_seq_len": args.max_seq_len, "largest_window_tokens": largest,
            "all_target_tokens_preserved_once": True, "shared_target_tokens_equal_role_union": True,
            "context_budget_gpu_benchmarked": False,
            "by_manifest": {key: dict(value) for key, value in counts.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("data/role_split_v3"))
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int)
    args = parser.parse_args()
    summary = json.loads((args.split / "summary.json").read_text())
    args.max_seq_len = args.max_seq_len or summary.get("window_policy", {}).get("max_seq_len", 4096)
    if args.max_seq_len < 2:
        parser.error("max-seq-len must leave room for context and target")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer_json))
    if summary.get("policy") != "role-phase-v3":
        raise ValueError("Historical prototype export: use the canonical role-phase-v3 dataset")
    report = audit_phases(args, tok, summary)
    (args.split / "token_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))



if __name__ == "__main__":
    main()
