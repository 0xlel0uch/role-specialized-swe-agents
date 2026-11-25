from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from src.data.role_split import Action, classify, edit_range, Turn, repo_rel
from src.data.role_export import export_dataset
from src.training.config import load_lora_config
from src.training.dataset import IGNORE_INDEX, iter_sft_rows, load_tokenized_examples, format_turn, tokenize_messages
from src.training.phase_windows import phase_windows, as_example
from src.agents.smoke import call


class Characters:
    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))


def fixture():
    root = "/workspace/org__repo__1.0"
    messages = [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": f"<uploaded_files>{root}</uploaded_files><pr_description>issue</pr_description>"},
        {"role": "assistant", "content": call("str_replace_editor", command="create", path=root + "/reproduce_error.py", file_text="print(1)")},
        {"role": "user", "content": "EXECUTION RESULT of [str_replace_editor]:\nCreated"},
        {"role": "assistant", "content": call("str_replace_editor", command="str_replace", path=root + "/reproduce_error.py", old_str="1", new_str="2")},
        {"role": "user", "content": "EXECUTION RESULT of [str_replace_editor]:\nEdited"},
        {"role": "assistant", "content": call("str_replace_editor", command="view", path=root + "/src/a.py")},
        {"role": "user", "content": "EXECUTION RESULT of [str_replace_editor]:\n1\tdef add(a,b):\n2\t    return a-b"},
        {"role": "assistant", "content": call("str_replace_editor", command="str_replace", path=root + "/src/a.py", old_str="return a-b", new_str="return a+b")},
        {"role": "user", "content": "EXECUTION RESULT of [str_replace_editor]:\nEdited"},
        {"role": "assistant", "content": call("str_replace_editor", command="view", path=root + "/src/a.py")},
        {"role": "user", "content": "EXECUTION RESULT of [str_replace_editor]:\n1\tdef add(a,b):\n2\t    return a+b"},
        {"role": "assistant", "content": call("finish")},
    ]
    task = {"instance_id": "org__repo-1", "repo": "org/repo", "version": "1.0", "problem_statement": "issue", "patch": "GOLD_SECRET_NEVER_EXPORT"}
    return {"messages": messages}, task


def exported(tmp_path, *, rows=None, tasks=None):
    row, task = fixture()
    src, metadata, out = tmp_path / "source.jsonl", tmp_path / "tasks.jsonl", tmp_path / "split"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows or [row]))
    metadata.write_text("".join(json.dumps(r) + "\n" for r in tasks or [task]))
    report = export_dataset(src, metadata, out, max_seq_len=6000, overlap_tokens=100)
    return out, report


def test_scratch_edits_never_cut_navigation_but_production_repro_module_does():
    for command in ["create", "str_replace", "insert", "undo_edit"]:
        assert classify(Action("str_replace_editor", {"command": command, "path": "/workspace/x/reproduce_error.py"}))[0] == "SCRATCH"
    assert classify(Action("str_replace_editor", {"command": "str_replace", "path": "/workspace/x/dvc/command/repro.py"}))[0] == "EDIT"
    assert classify(Action("str_replace_editor", {"command": "create", "path": "/workspace/x/pyproject.toml"}))[0] == "EDIT"
    assert repo_rel("/testbed/mypy/checker.py") == "mypy/checker.py"
    assert repo_rel("../outside.py") is None


def test_real_boundary_shared_context_and_no_gold_export(tmp_path):
    out, report = exported(tmp_path)
    row = next(iter_sft_rows(out / "train.shared.jsonl"))
    assert row["assistant_roles"][4] == "navigator"  # modifying reproduction
    h = row["handoff_message_index"]
    assert h == 8
    assert row["assistant_roles"][h] == "navigator"
    assert row["assistant_roles"][h+2] == "coder"  # first real edit
    assert row["assistant_roles"][h+4] == "coder"  # later inspection
    handoff = row["messages"][h]["content"]
    assert '"path": "src/a.py"' in handoff and '"line_ranges": [[2, 2]]' in handoff
    assert "GOLD_SECRET" not in (out / "trajectories.jsonl").read_text()


def test_issue_rollouts_group_together_and_ambiguous_tasks_are_excluded(tmp_path):
    row, task = fixture()
    other = deepcopy(row)
    other["messages"][2]["content"] = "thought\n" + other["messages"][2]["content"]
    out, report = exported(tmp_path, rows=[row, other])
    assert report["included_issues"] == 1 and report["included_trajectories"] == 2
    assert report["validation_fraction"] == 0
    assert all(r['split'] == 'train' for r in map(json.loads,(out/'trajectories.jsonl').read_text().splitlines()))
    assert len(list(iter_sft_rows(out / "train.shared.jsonl"))) == 2
    assert list(iter_sft_rows(out / "validation.shared.jsonl")) == []
    # No arbitrary tie-break between two tasks with the same description.
    from src.data.role_split import match_task
    assert match_task(row["messages"][1]["content"], [task, {**task, "instance_id": "org__repo-2"}]) is None


def test_windows_keep_task_handoff_and_every_target_once(tmp_path):
    original, _ = fixture()
    original["messages"][9]["content"] += " observation" * 1500
    out, _ = exported(tmp_path, rows=[original])
    row = next(iter_sft_rows(out / "train.shared.jsonl"))
    windows = list(phase_windows(row, Characters(), 6000))
    assert len(windows) > 1
    expected = {role: sum(len(format_turn(m["role"], m["content"])) for m,r in zip(row["messages"],row["assistant_roles"]) if r == role) for role in ["navigator","coder"]}
    actual = {role: 0 for role in expected}
    header = "".join(format_turn(m["role"],m["content"]) for m in row["messages"][:2])
    handoff = format_turn("assistant", row["messages"][row["handoff_message_index"]]["content"])
    for w in windows:
        text = "".join(map(chr,w.input_ids))
        assert len(w.input_ids) <= 6000 and text.startswith(header)
        if any(x != IGNORE_INDEX for x in w.coder_labels): assert handoff in text
        shared = as_example(w,"shared")
        for n,c,s in zip(w.navigator_labels,w.coder_labels,shared.labels):
            assert n == IGNORE_INDEX or c == IGNORE_INDEX
            assert s == (n if n != IGNORE_INDEX else c)
        for role in actual:
            ex=as_example(w,role)
            if ex: actual[role]+=ex.n_supervised
    assert actual == expected
    for role in ["shared","navigator","coder"]:
        examples=load_tokenized_examples(out/f"train.{role}.jsonl",Characters(),max_seq_len=6000)
        assert sum(ex.n_supervised for ex in examples) == (sum(expected.values()) if role == "shared" else expected[role])
    with pytest.raises(ValueError,match="differs"):
        load_tokenized_examples(out/'train.shared.jsonl',Characters(),max_seq_len=100)


def test_source_and_protocol_tampering_are_rejected(tmp_path):
    out,_=exported(tmp_path)
    protocol=out/'protocol.json'
    protocol.write_text('{}')
    with pytest.raises(ValueError,match="Protocol"):
        list(iter_sft_rows(out/'train.shared.jsonl'))


def test_edit_ranges_do_not_use_future_observations_or_ambiguous_matches():
    turn=Turn(1,Action('str_replace_editor',{'command':'str_replace','old_str':'x'}),'EDIT','a.py','100\tx')
    assert edit_range(turn,{}) is None
    assert edit_range(turn,{1:'x',2:'x'}) is None


def test_head_preserving_never_discards_handoff_or_supervised_actions():
    from src.training.train import WhitespaceTokenizer
    t=WhitespaceTokenizer()
    messages=[{'role':'system','content':'sys'},{'role':'user','content':'issue'},
              {'role':'assistant','content':'<function=handoff_to_coder>x</function>','train':False},
              {'role':'user','content':'ack'}, {'role':'assistant','content':'word '*200}]
    with pytest.raises(ValueError,match='intact targets'):
        tokenize_messages(messages,t,max_seq_len=50,truncation='head_preserving')


def test_final_accumulation_group_and_token_weighted_gradient(monkeypatch):
    torch=pytest.importorskip('torch')
    from types import SimpleNamespace
    from src.training.config import load_lora_config
    from src.training.train import run_optimizer
    from src.training.dataset import TokenizedExample
    import random
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.weight=torch.nn.Parameter(torch.tensor(0.5))
        def forward(self,input_ids,labels,attention_mask):
            return SimpleNamespace(loss=(self.weight-input_ids.float().mean())**2)
    monkeypatch.setattr(torch.optim,'AdamW',torch.optim.SGD)
    monkeypatch.setattr(random.Random,'shuffle',lambda self,order: None)
    cfg=replace(load_lora_config(Path(__file__).parent/'fixtures/tiny_lora.yaml'),learning_rate=.1,weight_decay=0,gradient_accumulation_steps=2,max_steps=3,loss_normalization='supervised_tokens')
    examples=[TokenizedExample([v]*n,[v]*n,[1]*n,n,None) for v,n in [(1,1),(3,3),(2,2)]]
    model=Model(); result=run_optimizer(model,examples,cfg)
    assert result['optimizer_updates']==2 and model.weight.item()==pytest.approx(1.12)


@pytest.mark.parametrize('role', ['shared', 'navigator', 'coder'])
def test_role_logging_preserves_objective_and_logs_union(tmp_path, role):
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    from src.training.phase_windows import PhaseWindow
    from src.training.train import run_optimizer, role_loss_totals
    from src.training.config import load_lora_config

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor(
                [[[2., 0., 0.], [0., 2., 0.], [0., 0., 2.], [1., 0., 0.]]]))
        def forward(self, input_ids, labels, attention_mask):
            loss = torch.nn.functional.cross_entropy(
                self.logits[:, :-1].reshape(-1, 3), labels[:, 1:].reshape(-1))
            return SimpleNamespace(loss=loss, logits=self.logits)

    window = PhaseWindow([0, 1, 2, 0], [-100, 1, -100, -100], [-100, -100, 2, 0])
    example = as_example(window, role)
    model = Model()
    reference = Model()
    labels = torch.tensor([example.labels])
    reference(input_ids=None, labels=labels, attention_mask=None).loss.backward()
    totals = role_loss_totals(model.logits, example)
    assert totals['navigator'][1] == 1 and totals['coder'][1] == 2
    union = torch.nn.functional.cross_entropy(model.logits[:, :-1].reshape(-1, 3),
                                             torch.tensor([1, 2, 0])).item()
    assert sum(v[0] for v in totals.values()) / 3 == pytest.approx(union)
    assert model.logits.grad is None  # diagnostic loss is detached
    cfg = replace(load_lora_config(Path(__file__).parent / 'fixtures/tiny_lora.yaml'),
                  output_dir=tmp_path, max_steps=1, gradient_accumulation_steps=1,
                  loss_normalization='supervised_tokens')
    observed = {}
    model.logits.register_hook(lambda grad: observed.update(gradient=grad.clone()))
    result = run_optimizer(model, [example], cfg)
    assert torch.allclose(observed['gradient'], reference.logits.grad)
    record = json.loads((tmp_path / 'loss_metrics.jsonl').read_text())
    assert record['role_tokens'] == {'navigator': 1, 'coder': 2}
    assert record['combined_loss'] == pytest.approx(union)
    assert result['navigator_loss'] is not None and result['coder_loss'] is not None


def test_trial_windows_can_use_shorter_seq_than_frozen_policy(tmp_path):
    from src.training.role_smoke import load_role_windows
    original, _ = fixture()
    original["messages"][9]["content"] += " observation" * 1500
    out, _ = exported(tmp_path, rows=[original])
    examples, skipped = load_role_windows(out / "train.shared.jsonl", Characters(), 4500)
    assert not skipped
    assert examples and max(len(ex.input_ids) for ex in examples) <= 4500
    assert len(examples) > 1


@pytest.mark.parametrize(
    "name,steps,roles,output",
    [
        ("R4-shared-8k.yaml", 1642, (), "adapters/R4-shared-8k"),
        ("R5-navigator-8k.yaml", 1203, ("navigator",), "adapters/R5-navigator-8k"),
        ("R5-coder-8k.yaml", 876, ("coder",), "adapters/R5-coder-8k"),
    ],
)
def test_8k_configs_are_short_context_variants(name, steps, roles, output):
    cfg = load_lora_config(Path("configs/lora") / name)
    assert cfg.max_seq_len == 8192
    assert cfg.max_steps == steps
    assert cfg.roles == roles
    assert cfg.truncation == "head_preserving"
    assert str(cfg.output_dir) == output
    assert "role_split_v3_8k" in str(cfg.data_path)
