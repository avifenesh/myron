"""CPU checks for the Tether package: imports, CLI dispatch, and a tiny model forward."""

import pytest

torch = pytest.importorskip("torch")


def test_cli_help(capsys):
    from myron.tether.cli import main
    assert main(["--help"]) == 0
    assert "train" in capsys.readouterr().out


def test_cli_unknown():
    from myron.tether.cli import main
    assert main(["nope"]) == 2


def test_model_module_exports():
    from myron.tether import model
    for name in ("Qwen4TetherConfig", "Qwen4TetherModel", "compute_dpace_tether_loss",
                 "compute_qwen4_ple_ngram_ids"):
        assert hasattr(model, name)


def test_config_roundtrip(tmp_path):
    from myron.tether.model import Qwen4TetherConfig
    cfg = Qwen4TetherConfig()
    d = cfg.to_dict()
    assert Qwen4TetherConfig.from_dict(d).to_dict() == d


def test_device_helpers_are_noops_on_one_device():
    from myron.tether.train import _sdev, _to_dev
    cpu = torch.device("cpu")
    t = torch.ones(3)
    b = {"a": t, "b": [t, (t, 1)], "c": "x"}
    out = _to_dev(b, cpu)
    assert out["a"] is t and out["b"][0] is t and out["b"][1][0] is t and out["c"] == "x"
    assert _sdev(t, cpu) is t
