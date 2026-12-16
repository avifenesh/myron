"""Strict restart of separately writable views on a common allocation."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda import runner
from myron.backends.torch_cuda.partial_resume import PartialResume
from myron.protocol import ParityReport, RunConfig


@torch.no_grad()
def _pack(model):
    # Model the flat cuDNN layout on CPU. Leave sentinels at both ends.
    params = list(model.parameters())
    flat = params[0].new_full((2 + sum(p.numel() for p in params),), -32)
    offset = 1
    for p in params:
        view = flat.narrow(0, offset, p.numel()).view_as(p)
        view.copy_(p)
        p.set_(view)
        offset += p.numel()
    return flat


def _freeze_first_layer(model):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.endswith("_l0"))


def _round_trip(model, partial):
    _freeze_first_layer(model)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    contract = PartialResume.capture(model, partial)
    payload, flag = contract.export(model)
    assert flag is partial
    assert set(payload) == {k for k in before if not partial or k.endswith("_l1")}
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad or not partial:
                p.zero_()
    contract.check_live(model)
    contract.validate(payload, flag)
    model.load_state_dict(payload, strict=not flag)
    torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)
    contract.check_live(model)
    if partial:
        with torch.no_grad():
            model.bias_ih_l0.add_(1)
        with pytest.raises(ValueError, match="Frozen parameters"):
            contract.check_live(model)


@pytest.mark.parametrize("partial", [False, True])
def test_packed_lstm_preserves_identity_and_bytes(partial):
    model = nn.LSTM(3, 4, 2)
    _freeze_first_layer(model)
    plain = PartialResume.capture(model, partial)
    flat = _pack(model)
    assert len({p.untyped_storage().data_ptr() for p in model.parameters()}) == 1
    plain.check_live(model)
    _round_trip(model, partial)
    assert flat[0] == flat[-1] == -32


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.backends.cudnn.is_available(),
    reason="CUDA with cuDNN required",
)
def test_cudnn_flat_lstm():
    model = nn.LSTM(16, 16, 2).cuda()
    model.flatten_parameters()
    if len({p.untyped_storage().data_ptr() for p in model.parameters()}) != 1:
        pytest.skip("LSTM flattening unavailable on this backend")
    _round_trip(model, True)


def test_disjoint_strided_mixed_dtype_and_tied_views():
    flat = torch.arange(12, dtype=torch.float32)
    net = nn.Module()
    net.weight = nn.Parameter(flat[1:7].reshape(2, 3).t())
    net.tie = net.weight
    net.register_buffer("bytes_after", flat.view(torch.uint8)[28:32])
    net.frozen = nn.Parameter(flat[8:], requires_grad=False)
    net.register_buffer("empty", flat[:0])
    contract = PartialResume.capture(net, True)
    saved, flag = contract.export(net)
    assert flag and saved["weight"] is saved["tie"]
    assert saved["bytes_after"].untyped_storage().nbytes() == 4
    assert saved["weight"].untyped_storage().nbytes() == 24
    flat[1:8].fill_(0)
    net.load_state_dict(saved, strict=False)
    assert torch.equal(flat, torch.arange(12, dtype=torch.float32))
    net.bytes_after = flat.view(torch.uint8)[27:31]
    with pytest.raises(ValueError, match="shared"):
        contract.check_live(net)


@pytest.mark.parametrize("trainable", [True, False])
def test_intersecting_addresses_across_distinct_storage_bases(trainable):
    raw = bytearray(32)
    model = nn.Module()
    model.parameter = nn.Parameter(torch.frombuffer(raw, dtype=torch.float32, count=4), trainable)
    model.register_buffer("view", torch.frombuffer(raw, dtype=torch.uint8, offset=15))
    with pytest.raises(ValueError, match="shared"):
        PartialResume.capture(model, True)


@pytest.mark.parametrize("offset", [0, 2])
def test_overlapping_omissions_cannot_hide_a_restored_value(offset):
    flat = torch.zeros(16)
    model = nn.Module()
    model.first = nn.Parameter(flat[:14], requires_grad=False)
    model.second = nn.Parameter(flat[1:2], requires_grad=False)
    PartialResume.capture(model, True)
    model.write = nn.Parameter(flat[offset : offset + 3])
    with pytest.raises(ValueError, match="shared"):
        PartialResume.capture(model, True)


def test_ambiguous_strides_and_mixed_role_aliases_stay_closed():
    flat = torch.zeros(8)
    model = nn.Module()
    model.a = nn.Parameter(flat[::2])
    model.b = nn.Parameter(flat[1::2])
    with pytest.raises(ValueError, match="shared"):
        PartialResume.capture(model, False)
    del model.b
    model.a.requires_grad_(False)
    model.register_buffer("same", model.a)
    with pytest.raises(ValueError, match="shared"):
        PartialResume.capture(model, True)


class _Recurrent:
    def __init__(self, packed):
        self.packed = packed

    def resume_identity(self):
        return "synthetic-lstm"

    def build_state(self, cfg):
        self.net = nn.LSTM(3, 4, 2)
        _freeze_first_layer(self.net)
        if self.packed:
            _pack(self.net)
        return runner.TorchTrainState(self.net)

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return range(4), {}

    def forward_and_loss(self, state, batch):
        y, _ = self.net(torch.randn(3, 2, 3))
        return (y - batch / 10).square().mean(), {}

    def evaluate_slice(self, *args):
        raise AssertionError("No evaluation stream")


def test_trainer_resumes_into_packed_destination(tmp_path):
    cfg = RunConfig(
        tmp_path / "split",
        total_steps=4,
        eval_every=0,
        ckpt_every=2,
        lr=0.01,
        warmup_steps=1,
        save_trainable_only=True,
        torch_strict_optimizer_resume=True,
        torch_strict_partial_resume=True,
        torch_device_ema_floor=0.1,
    )
    single = replace(cfg, run_dir=tmp_path / "single")
    reference = _Recurrent(packed=False)
    resumed = _Recurrent(packed=True)
    runner.CudaEngineRunner(single).run(reference)
    runner.CudaEngineRunner(replace(cfg, stop_at_step=2)).run(_Recurrent(packed=False))
    runner.CudaEngineRunner(cfg).run(resumed)
    torch.testing.assert_close(reference.net.state_dict(), resumed.net.state_dict(), rtol=0, atol=0)
    assert (single.run_dir / "log.jsonl").read_bytes() == (cfg.run_dir / "log.jsonl").read_bytes()
    path = "ckpt/latest/trainer_state.pt"
    saved = torch.load(cfg.run_dir / path, map_location="cpu", weights_only=False)
    expected = torch.load(single.run_dir / path, map_location="cpu", weights_only=False)
    assert saved["step"] == 4 and saved["is_partial"] is True
    torch.testing.assert_close(saved["optimizer"], expected["optimizer"], rtol=0, atol=0)
