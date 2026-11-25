"""Tests for scripts/delta/make_run_config.py and the R5 config templates."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from src.data import role_split as rs
from src.training.config import load_lora_config
from src.training.train import main as train_main
from tests.test_role_split import mypy_trajectory

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("make_run_config", ROOT / "scripts/delta/make_run_config.py")
mrc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mrc)


@pytest.fixture
def split_root(tmp_path: Path) -> Path:
    rows, _ = rs.run([{"messages": mypy_trajectory()}] * 3, rs.load_protocol(rs.DEFAULT_PROTOCOL), source="success")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/role_split_v1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


@pytest.mark.parametrize("role", ["navigator", "coder"])
def test_templates_refuse_to_load_directly(role):
    with pytest.raises(ValueError):
        load_lora_config(ROOT / f"configs/lora/r5-{role}-qlora-7b.yaml")


def test_templates_match_r2_except_data_roles_truncation():
    r2 = yaml.safe_load((ROOT / "configs/lora/shared-qlora-7b.yaml").read_text())
    for role in ("navigator", "coder"):
        r5 = yaml.safe_load((ROOT / f"configs/lora/r5-{role}-qlora-7b.yaml").read_text())
        allowed = {"experiment_id", "description", "data_path", "output_dir", "max_steps", "roles",
                   "truncation", "max_seq_len"}
        diff = {k for k in set(r2) | set(r5) if r2.get(k) != r5.get(k)} - allowed
        assert diff == set(), diff
        assert r5["roles"] == [role] and r5["truncation"] == "head_preserving"
        assert r5["max_seq_len"] == 8192


@pytest.mark.parametrize("role", ["navigator", "coder"])
def test_run_config_sets_one_pass_and_dry_runs(split_root: Path, role: str, monkeypatch, capsys):
    out = split_root / f"runs/r5-{role}-123/config.yaml"
    assert mrc.main([str(ROOT / f"configs/lora/r5-{role}-qlora-7b.yaml"), "--run-tag", "123",
                     "--out", str(out), "--root", str(split_root)]) == 0
    cfg = load_lora_config(out)
    assert cfg.max_steps == 3                       # 3 trajectories -> 3 rows of each role
    assert cfg.roles == (role,) and cfg.truncation == "head_preserving"
    assert str(cfg.output_dir) == f"adapters/r5-{role}-qlora-123"
    raw = yaml.safe_load(out.read_text())
    assert raw["data_rows"] == 3 and len(raw["data_sha256"]) == 64
    monkeypatch.chdir(split_root)
    assert train_main(["--config", str(out), "--dry-run"]) == 0
    report = capsys.readouterr().out
    assert "'n_examples': 3" in report and f"'experiment_id': 'r5-{role}-qlora'" in report


def test_missing_data_is_a_clear_error(tmp_path: Path):
    with pytest.raises(SystemExit, match="setup_delta.sh"):
        mrc.build(ROOT / "configs/lora/r5-coder-qlora-7b.yaml", "1", tmp_path)
