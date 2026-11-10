from pathlib import Path

from src.training.train import main

CONFIG = Path(__file__).resolve().parent / "fixtures" / "tiny_lora.yaml"


def test_cli_dry_run(tmp_path: Path, capsys):
    code = main(["--config", str(CONFIG), "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "tiny-cpu-lora" in out
    assert "n_examples" in out


def test_cli_refuses_optimizer_without_flag(capsys):
    code = main(["--config", str(CONFIG)])
    assert code == 0
    assert "refusing to load 7B weights" in capsys.readouterr().out
