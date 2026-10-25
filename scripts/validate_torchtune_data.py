"""CPU source-level smoke check; no installs, downloads, or dataset writes.

Runs selected, unmodified definitions from the pinned source cache, bypassing
torchtune's package imports (which require unrelated training dependencies).
This is not an installed-torchtune environment/integration check.
"""

import argparse
import ast
import collections
import copy
import hashlib
import json
import unicodedata
from functools import lru_cache
from pathlib import Path
import typing

PIN = "c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/swegym-torchtune-compat"))
    parser.add_argument("--data", type=Path, default=Path("data/openhands_sft.jsonl"))
    parser.add_argument("--census-report", type=Path,
                        help="Also tokenize/pack all rows and save five-epoch CPU counts")
    args = parser.parse_args()

    # These dependencies are already installed locally. Never install from here.
    import numpy as np
    import regex
    import torch
    from torch.nn import functional as F
    from torch.utils.data import Dataset
    from datasets import load_dataset
    from tqdm import tqdm
    from tokenizers import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    namespace = dict(vars(typing))
    namespace.update(json=json, unicodedata=unicodedata, lru_cache=lru_cache,
                     re=regex, np=np, torch=torch, F=F, Dataset=Dataset,
                     load_dataset=load_dataset, tqdm=tqdm,
                     CROSS_ENTROPY_IGNORE_IDX=-100)
    hashes = {}

    def definitions(relative, names):
        """Execute named source definitions verbatim, without package imports."""
        path = args.cache_dir / relative
        data = path.read_bytes()
        hashes[relative] = hashlib.sha256(data).hexdigest()
        tree = ast.parse(data, filename=str(path))
        selected = []
        found = set()
        for node in tree.body:
            node_names = {getattr(node, "name", "")}
            if isinstance(node, ast.Assign):
                node_names = {n.id for n in node.targets if isinstance(n, ast.Name)}
            if node_names & set(names):
                selected.append(node)
                found.update(node_names)
        assert set(names) <= found, (relative, set(names) - found)
        module = ast.Module(body=[ast.ImportFrom(module="__future__",
                            names=[ast.alias(name="annotations")], level=0)] + selected,
                            type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)

    definitions("torchtune/modules/transforms/_transforms.py", ["Transform"])
    definitions("torchtune/data/_utils.py", ["truncate"])
    definitions("torchtune/data/_messages.py", ["Message", "OpenAIToMessages", "validate_messages"])
    definitions("torchtune/modules/tokenizers/_utils.py", ["ModelTokenizer"])
    definitions("torchtune/data/_prompt_templates.py", ["PromptTemplateInterface", "PromptTemplate", "ChatMLTemplate"])
    definitions("torchtune/models/qwen2/_tokenizer.py", [
        "PRETOKENIZE_REGEX", "QWEN2_SPECIAL_TOKENS", "ENDOFTEXT", "IM_START", "IM_END",
        "DEFAULT_QWEN2_TOKENIZER_BPE_CACHE_SIZE", "bytes_to_unicode", "get_pairs", "Qwen2Tokenizer"])
    definitions("torchtune/models/qwen2_5/_tokenizer.py", ["QWEN2_5_SPECIAL_TOKENS", "Qwen2_5Tokenizer"])
    definitions("torchtune/models/qwen2_5/_model_builders.py", ["qwen2_5_tokenizer"])
    definitions("torchtune/datasets/_sft.py", ["SFTDataset"])
    definitions("torchtune/datasets/_packed.py", ["PackedDataset"])
    definitions("torchtune/datasets/_chat.py", ["chat_dataset"])

    before = hashlib.sha256(args.data.read_bytes()).hexdigest()
    with args.data.open() as stream:
        rows = [json.loads(line) for line in stream]
    transform = namespace["OpenAIToMessages"](train_on_input=False)
    roles = collections.Counter()
    execution_results = function_calls = 0
    for row in rows:
        converted = transform(copy.deepcopy(row))["messages"]
        namespace["validate_messages"](converted)
        for original, message in zip(row["messages"], converted):
            assert set(original) == {"role", "content"}, set(original)
            assert message.role in {"system", "user", "assistant"}, message.role
            assert message.text_content == original["content"]
            assert message.masked == (message.role != "assistant")
            roles[message.role] += 1
            if "EXECUTION RESULT" in message.text_content:
                assert message.role == "user" and message.masked
                execution_results += 1
            if "<function=" in message.text_content and message.role == "assistant":
                function_calls += 1

    tokenizer_dir = args.cache_dir / "qwen-tokenizer"
    tokenizer = namespace["qwen2_5_tokenizer"](
        path=str(tokenizer_dir / "vocab.json"),
        merges_file=str(tokenizer_dir / "merges.txt"), max_seq_len=32768)
    hf = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    for token, token_id in tokenizer.special_tokens.items():
        assert hf.token_to_id(token) == token_id, (token, token_id)

    # Exercise the real chat_dataset/SFTDataset code with only the first row.
    # A datasets slice selects a row; it does not rewrite the source JSONL.
    ds = namespace["chat_dataset"](
        tokenizer, source="json", data_files=str(args.data), split="train[:1]",
        cache_dir=str(args.cache_dir / "datasets-cache"),
        conversation_column="messages", conversation_style="openai",
        train_on_input=False, new_system_prompt=None, packed=False)
    sample = ds[0]
    messages = transform(copy.deepcopy(rows[0]))["messages"]
    tokenizer.max_seq_len = None
    full_tokens, full_mask = tokenizer.tokenize_messages(messages)
    offset = 0
    per_role = collections.Counter()
    for i, message in enumerate(messages):
        header = tokenizer._tokenize_header(messages, i)
        body = tokenizer.encode(message.text_content, add_bos=False, add_eos=False)
        assert body == hf.encode(unicodedata.normalize("NFC", message.text_content), add_special_tokens=False).ids
        chunk = header + body + tokenizer._tokenize_footer(messages, i)
        assert full_tokens[offset:offset + len(chunk)] == chunk
        assert full_mask[offset:offset + len(chunk)] == [message.masked] * len(chunk)
        per_role[message.role] += len(chunk)
        offset += len(chunk)
    assert full_tokens[offset:] == [tokenizer.eos_id]

    # The pinned tokenizer changes the final assistant ending relative to HF.
    config = json.loads((tokenizer_dir / "tokenizer_config.json").read_text())
    template = ImmutableSandboxedEnvironment().from_string(config["chat_template"])
    hf_text = template.render(messages=rows[0]["messages"], tools=None, add_generation_prompt=False)
    hf_text = unicodedata.normalize("NFC", hf_text)
    assert hf_text.endswith("<|im_end|>\n")
    expected = hf_text[:-len("<|im_end|>\n")] + "<|endoftext|>"
    assert full_tokens == hf.encode(expected, add_special_tokens=False).ids

    tokenizer.max_seq_len = 32768
    expected_tokens = namespace["truncate"](full_tokens, 32768, tokenizer.eos_id)
    expected_mask = namespace["truncate"](full_mask, 32768, True)
    assert sample["tokens"] == expected_tokens
    assert sample["mask"] == expected_mask
    assert list(sample["labels"]) == [
        -100 if masked else token for token, masked in zip(expected_tokens, expected_mask)]
    assert sample["tokens"][-1] == 151643 and sample["labels"][-1] == -100
    assert any(label != -100 for label in sample["labels"])

    packed = namespace["PackedDataset"](ds, max_seq_len=32768)[0]
    length = len(sample["tokens"])
    assert packed["tokens"][:length].tolist() == sample["tokens"]
    assert packed["labels"][:length].tolist() == list(sample["labels"])
    assert (packed["labels"][length:] == -100).all()
    assert packed["tokens"].device.type == "cpu"
    assert hashlib.sha256(args.data.read_bytes()).hexdigest() == before

    report = dict(
        torchtune_revision=PIN, scope="isolated source definitions, not package integration",
        rows_checked=len(rows), message_roles=dict(roles),
        masked_execution_result_messages=execution_results,
        assistant_function_messages=function_calls,
        first_trajectory_messages=len(messages), full_tokens=len(full_tokens),
        tokens_by_role_before_truncation=dict(per_role),
        training_tokens=len(sample["tokens"]),
        supervised_tokens=sum(int(label != -100) for label in sample["labels"]),
        masked_tokens=sum(sample["mask"]), packed_tokens=packed["tokens"].numel(),
        hf_template_difference="final <|im_end|> newline replaced by masked <|endoftext|>",
        dataset_sha256=before, source_sha256=hashes)
    print(json.dumps(report, indent=2))
    print("PASS: message conversion, token IDs, role masks, labels, and CPU packing")

    if args.census_report:
        # Match the baseline's four ranks, local batch 2, and accumulation 1.
        # Use the actual pinned packer, then the actual installed PyTorch sampler.
        full_lengths = []
        tokenizer.max_seq_len = None
        for row in tqdm(rows, desc="Counting full trajectory tokens"):
            tokens, _ = tokenizer.tokenize_messages(transform(copy.deepcopy(row))["messages"])
            full_lengths.append(len(tokens))
        tokenizer.max_seq_len = 32768
        all_ds = namespace["chat_dataset"](
            tokenizer, source="json", data_files=str(args.data), split="train",
            cache_dir=str(args.cache_dir / "datasets-cache"),
            conversation_column="messages", conversation_style="openai",
            train_on_input=False, new_system_prompt=None, packed=True)
        valid_counts, loss_counts = [], []
        for pack in all_ds:
            # Every source sample ends in EOS 151643; padding uses token 0.
            # Therefore the final nonzero position identifies padding exactly.
            length = int(torch.nonzero(pack["tokens"] != 0)[-1, 0]) + 1
            assert pack["tokens"][length - 1].item() == tokenizer.eos_id
            valid_counts.append(length)
            loss_counts.append(int((pack["labels"][1:] != -100).sum()))
        epoch_reports = []
        for epoch in range(5):
            consumed = []
            for rank in range(4):
                sampler = torch.utils.data.DistributedSampler(
                    all_ds, num_replicas=4, rank=rank, shuffle=True, seed=0)
                sampler.set_epoch(epoch)
                indices = list(sampler)
                consumed.extend(indices[:len(indices) // 2 * 2])  # DataLoader drop_last=True
            assert len(consumed) % 8 == 0
            epoch_reports.append(dict(
                epoch=epoch + 1, optimizer_steps=len(consumed) // 8,
                pack_presentations=len(consumed), unique_packs=len(set(consumed)),
                duplicated_presentations=len(consumed) - len(set(consumed)),
                omitted_packs=len(all_ds) - len(set(consumed)),
                input_token_positions=len(consumed) * 32768,
                nonpadding_tokens=sum(valid_counts[i] for i in consumed),
                supervised_targets=sum(loss_counts[i] for i in consumed)))
        census = dict(
            torchtune_revision=PIN, torch_version=torch.__version__,
            dataset_sha256=before, rows=len(rows), world_size=4,
            local_batch_size=2, gradient_accumulation_steps=1,
            full_trajectory_tokens=sum(full_lengths),
            truncated_trajectories=sum(n > 32768 for n in full_lengths),
            tokens_removed_by_truncation=sum(max(0, n - 32768) for n in full_lengths),
            post_truncation_tokens=sum(min(n, 32768) for n in full_lengths),
            packed_examples=len(all_ds), packed_token_positions=len(all_ds) * 32768,
            packed_nonpadding_tokens=sum(valid_counts),
            packed_padding_tokens=len(all_ds) * 32768 - sum(valid_counts),
            packed_supervised_targets=sum(loss_counts), epochs=epoch_reports,
            five_epoch_totals={key: sum(e[key] for e in epoch_reports) for key in [
                "optimizer_steps", "pack_presentations", "input_token_positions",
                "nonpadding_tokens", "supervised_targets"]})
        assert census["packed_nonpadding_tokens"] == census["post_truncation_tokens"]
        assert hashlib.sha256(args.data.read_bytes()).hexdigest() == before
        args.census_report.parent.mkdir(parents=True, exist_ok=True)
        args.census_report.write_text(json.dumps(census, indent=2) + "\n")
        print(json.dumps(census, indent=2))


if __name__ == "__main__":
    main()
