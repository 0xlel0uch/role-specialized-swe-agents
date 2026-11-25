from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.training.config import load_lora_config
from src.training.dataset import TokenizedExample
from src.training.train import run_optimizer

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tiny_lora.yaml"


def _model(torch):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, input_ids, labels, attention_mask):
            return SimpleNamespace(loss=(self.weight - input_ids.float().mean()) ** 2)

    return Model()


def test_resume_continues_from_saved_step(monkeypatch):
    torch = pytest.importorskip("torch")
    import random

    monkeypatch.setattr(torch.optim, "AdamW", torch.optim.SGD)
    monkeypatch.setattr(random.Random, "shuffle", lambda self, order: None)
    cfg = replace(
        load_lora_config(FIXTURE),
        learning_rate=0.1,
        weight_decay=0.0,
        gradient_accumulation_steps=1,
        max_steps=3,
        loss_normalization="examples",
    )
    examples = [TokenizedExample([v] * n, [v] * n, [1] * n, n, None) for v, n in [(1, 1), (3, 3), (2, 2)]]
    first = _model(torch)
    part = run_optimizer(first, examples, replace(cfg, max_steps=2))
    assert part["step"] == 2 and part["complete"] is True
    second = _model(torch)
    second.weight.data.copy_(first.weight.detach())
    done = run_optimizer(
        second,
        examples,
        cfg,
        resume={
            "step": part["step"],
            "updates": part["updates"],
            "order": part["order"],
            "last_loss": part["last_loss"],
        },
    )
    assert done["step"] == 3 and done["complete"] is True
    assert done["optimizer_updates"] == 3


def test_wall_budget_aborts_partial_accum_group(monkeypatch):
    torch = pytest.importorskip("torch")
    import random
    import time

    monkeypatch.setattr(torch.optim, "AdamW", torch.optim.SGD)
    monkeypatch.setattr(random.Random, "shuffle", lambda self, order: None)
    clock = {"t": 0.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])
    cfg = replace(
        load_lora_config(FIXTURE),
        gradient_accumulation_steps=2,
        max_steps=4,
        loss_normalization="examples",
    )
    examples = [TokenizedExample([1], [1], [1], 1, None)]

    def bump(phase, step, _example):
        if phase == "end" and step == 3:
            clock["t"] = 10.0

    result = run_optimizer(
        _model(torch), examples, cfg, max_wall_seconds=1, step_callback=bump
    )
    assert result["complete"] is False
    assert result["step"] == 2
    assert result["optimizer_updates"] == 1


def test_wall_budget_stops_between_updates(monkeypatch):
    torch = pytest.importorskip("torch")
    import random

    monkeypatch.setattr(torch.optim, "AdamW", torch.optim.SGD)
    monkeypatch.setattr(random.Random, "shuffle", lambda self, order: None)
    cfg = replace(
        load_lora_config(FIXTURE),
        gradient_accumulation_steps=1,
        max_steps=5,
        loss_normalization="examples",
    )
    examples = [TokenizedExample([1], [1], [1], 1, None)]
    result = run_optimizer(_model(torch), examples, cfg, max_wall_seconds=0)
    assert result["complete"] is False
    assert result["step"] == 0
