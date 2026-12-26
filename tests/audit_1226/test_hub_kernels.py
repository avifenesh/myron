"""transformers 5.27 loads Hub kernels by default when the `kernels` package is installed (it is a
hard dependency on Linux). The training-mode kernels are fetched at the first model.train(), which
the runner calls after data preparation; offline with an empty cache that raised deep inside the run.
Myron now kernelizes at load, fails there with a clear message, and records whether kernels are on.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("kernels")
transformers = pytest.importorskip("transformers")


def _tiny_qwen3(path: Path) -> None:
    import torch

    cfg = transformers.Qwen3Config(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    transformers.Qwen3ForCausalLM(cfg).save_pretrained(path)


def _run_wrap(model_dir: Path, hf_home: Path, extra: str = "") -> subprocess.CompletedProcess:
    code = textwrap.dedent(
        f"""
        import torch
        from myron.hf import wrap_hf_causal_lm
        w = wrap_hf_causal_lm({str(model_dir)!r}, dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu",
                              load_tokenizer=False, gradient_checkpointing=False{extra})
        print("HUB_KERNELS", w.hub_kernels)
        """
    )
    env = dict(os.environ, HF_HOME=str(hf_home), HF_HUB_OFFLINE="1")
    env.pop("USE_HUB_KERNELS", None)
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="Hub kernels are CUDA-only")
def test_offline_missing_hub_kernels_fail_at_load(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny"
    _tiny_qwen3(model_dir)
    res = _run_wrap(model_dir, tmp_path / "empty_hf_home")
    assert res.returncode != 0, res.stdout
    assert "Hub kernels could not be loaded" in res.stderr, res.stderr[-2000:]


def test_hub_kernels_off_is_recorded(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny"
    _tiny_qwen3(model_dir)
    res = _run_wrap(model_dir, tmp_path / "empty_hf_home", extra=", from_pretrained_kwargs={'use_kernels': False}")
    assert res.returncode == 0, res.stderr[-2000:]
    assert "HUB_KERNELS False" in res.stdout
