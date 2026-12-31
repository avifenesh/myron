"""Exercise the real Flash converters with a tiny local source and CPU latents."""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from myron.quant import flash_pack as v1
from myron.quant import flash_probe
from myron.quant import flash_v2 as v2
from myron.quant.artifacts import sha
from myron.quant.flash import _pack, compact, select


def _bank(seed=5, width=512, dead=0, overflow=False):
    generator = torch.Generator().manual_seed(seed)

    def rand(lo, hi, *shape):
        return torch.randint(lo, hi, shape, generator=generator, dtype=torch.uint8)

    up = rand(0, 256, width, 768)
    su = rand(118, 126, width, 48)
    down = rand(1, 8, 1536, width)
    down[:, torch.randperm(width, generator=generator)[:dead]] = 8
    sd = rand(118, 126, 1536, width // 32)
    if overflow:
        su[17, 1] = 100
        sd[123, 2] = 100
    return up, su, _pack(down), sd


class _Source:
    def __init__(self, path, stack):
        self.layers = [5]
        self.mapping = {"output.weight": "a", "mtp.x.weight": "a", "vision_encoder.x.weight": "a"}
        self.pins = SimpleNamespace(check_unchanged=lambda: None)

    def get(self, key):
        if key.startswith("layers."):
            _, layer, _, expert, name, _ = key.split(".")
            return self.bank(int(layer), int(expert))[1 if name == "w1" else 3]
        return torch.ones(4, 8, dtype=torch.bfloat16)

    def bank(self, layer, expert):
        return _bank(seed=1000 * layer + expert)


class _CPU:
    def __getattr__(self, name):
        return getattr(torch, name)

    def Generator(self, device):
        return torch.Generator()

    def randn(self, size, *, device, generator):
        return torch.randn(size, generator=generator)

    def set_num_threads(self, value):
        pass


@pytest.fixture
def convert(tmp_path, monkeypatch):
    src = tmp_path / "source"
    src.mkdir()
    for name in ("params.json", "tekken.json", "LICENSE.md"):
        (src / name).write_text("{}")
    precision = torch.get_float32_matmul_precision()
    for mod in (v1, v2):
        monkeypatch.setattr(mod, "torch", _CPU())
        monkeypatch.setattr(mod, "Source", _Source)
        monkeypatch.setattr(mod, "limit_cuda", lambda gib: None)
        monkeypatch.setattr(mod, "check_memory", lambda *args, **kwargs: None)
        monkeypatch.setattr(mod, "EXPERTS", 8)
        monkeypatch.setattr(mod, "WIDTH", 512)
        monkeypatch.setattr(mod, "environment", lambda: {"gpu": "first", "driver": "a"})

    def run(out, mod=v2, **options):
        if mod is v1:
            return v1.convert(src, out, 100.0)
        return v2.convert_and_export_tp2_v2(src, out, policy=v2.DensePolicy(), **options)

    yield run
    torch.set_float32_matmul_precision(precision)


@pytest.mark.parametrize("mod", [v1, v2])
def test_resume_preserves_manifest_and_finishes_publication(convert, tmp_path, monkeypatch, mod):
    out = tmp_path / "pack"
    manifest = out / ("myron-flash.json" if mod is v1 else "myron-flash-v2.json")
    convert(out, mod)
    checks = [manifest, out / "params.json", out / "experts-05.safetensors"]
    if mod is v2:
        checks.append(out / "SHA256SUMS")
    before = [sha(p) for p in checks]
    monkeypatch.setattr(mod, "environment", lambda: {"gpu": "second", "driver": "b"})
    if mod is v2:
        for name in ("params.json", "consolidated.safetensors.index.json", "SHA256SUMS"):
            (out / name).unlink()
    convert(out, mod)
    assert before == [sha(p) for p in checks]
    convert(out, mod)
    assert before == [sha(p) for p in checks]
    # A change outside the run metadata is never a valid resume.
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), model="other")))
    altered = sha(manifest)
    with pytest.raises(ValueError, match="manifest"):
        convert(out, mod)
    assert sha(manifest) == altered


@pytest.mark.parametrize("mod", [v1, v2])
def test_resume_never_recopies_unchanged_metadata(convert, tmp_path, monkeypatch, mod):
    out = tmp_path / "pack"
    convert(out, mod)

    def unexpected(*args, **kwargs):
        pytest.fail("overwriting finished metadata")

    monkeypatch.setattr(shutil, "copyfile", unexpected)
    convert(out, mod)


def test_shard_drift_cannot_enter_checksums(convert, tmp_path, monkeypatch):
    out = tmp_path / "pack"
    convert(out)
    before = sha(out / "SHA256SUMS")
    write = v2._write

    def drift(path, data):
        write(path, data)
        if path.name == "params.json":
            with (out / "experts-05.safetensors").open("ab") as shard:
                shard.write(b"x")

    monkeypatch.setattr(v2, "_write", drift)
    with pytest.raises(ValueError, match="SHA-256|Changed"):
        convert(out)
    assert sha(out / "SHA256SUMS") == before


def test_refuse_changed_plan_before_touching_finished_pack(convert, tmp_path):
    out = tmp_path / "pack"
    convert(out)
    before = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
    for change in ({"max_energy_loss": 1.0}, {"max_energy_loss": 1e-10}, {"percent": 56}):
        with pytest.raises(ValueError):
            convert(out, **change)
        assert {p.name: sha(p) for p in out.iterdir() if p.is_file()} == before


def test_converter_checks_the_written_partitions(convert, tmp_path, monkeypatch):
    partition = v2.partition_v2

    def broken(*args, **kwargs):
        result = partition(*args, **kwargs)
        result[1]["down"].zero_()
        return result

    monkeypatch.setattr(v2, "partition_v2", broken)
    with pytest.raises(ValueError, match="expert"):
        convert(tmp_path / "pack")
    assert not (tmp_path / "pack" / "myron-flash-v2.json").exists()


def test_decode_both_ranks_including_experts_after_eight():
    bank = _bank(7, width=768, dead=230, overflow=True)
    narrowed = compact(bank, select(v2.energy_v2(bank), 512))
    banks = [bank, narrowed] * 5
    pieces = v2.partition_v2(banks, percent=56)
    x = torch.randn((7, 1536), generator=torch.Generator().manual_seed(11))
    assert max(v2.verify_partitions(banks, pieces, x)) < 0.002
    pieces[1]["down"][-1, 0, 0] ^= 1
    with pytest.raises(ValueError, match="expert 9"):
        v2.verify_partitions(banks, pieces, x)


def test_lossy_plan_still_checks_the_full_source():
    bank = _bank()
    pieces = v2.partition_v2([bank])
    x = torch.randn((7, 1536), generator=torch.Generator().manual_seed(43))
    wrong = -v2.project(x, bank)
    with pytest.raises(ValueError, match="source relative L2"):
        v2.verify_partitions([bank], pieces, x, {0: (wrong, 1e-7)}, max_energy_loss=1e-6)


@pytest.mark.parametrize("percent", [50, 56])
@pytest.mark.parametrize("dead", [0, 2100])
def test_v2_rate_bounds_padded_tp2_payload(percent, dead):
    bank = _bank(width=7168, dead=dead, overflow=True)
    loss, sizes = v2.curve_v2(bank)
    i = int(sizes.masked_fill(loss > 0, torch.iinfo(torch.int64).max).argmin())
    width = 256 * (i + 1)
    cand = compact(bank, select(v2.energy_v2(bank), width))
    pieces = v2.partition_v2([cand] * 2, percent=percent)
    written = sum(t.nbytes for p in pieces for t in p.values())
    price = 2 * int(sizes[i])
    assert written <= price <= 1.01 * written


@pytest.mark.parametrize("percent", [50, 56])
def test_mixed_layer_price_bounds_both_padded_ranks(monkeypatch, percent):
    counts = [0, 149, 250, 429, 515, 768]
    monkeypatch.setattr(v2, "EXPERTS", len(counts))
    monkeypatch.setattr(v2, "WIDTH", 1024)
    banks = [_bank(i, width=1024, dead=dead, overflow=True) for i, dead in enumerate(counts)]
    loss, variable = v2._curve_terms(tuple(torch.stack(v) for v in zip(*banks, strict=True)), 256)
    sizes = v2._layer_prices(loss, variable, 0.0, percent)
    plan, _ = v2.plan_widths(loss, sizes, 0.0, None)
    selected = [compact(b, select(v2.energy_v2(b), w)) for b, w in zip(banks, plan.tolist(), strict=True)]
    pieces = v2.partition_v2(selected, percent)
    widths = pieces[0]["offsets"].diff() + pieces[1]["offsets"].diff()
    assert len(widths.unique()) > 1 and (widths % 256 != 0).any()
    selected_cols = plan[:, None] // 256 - 1
    bound = int(sizes.gather(1, selected_cols).sum())
    # A 128-channel trim can conceal a missing scale table in the total.
    charged = (sizes - variable).gather(1, selected_cols).flatten()
    scale_tables = sum(p["down_scale"].nbytes for p in pieces)
    group_bytes = banks[0][2].shape[-2] // 128 * 65
    assert scale_tables > len(counts) * (v2.WIDTH // 32) * group_bytes
    assert int(charged.min()) * len(counts) >= scale_tables
    assert sum(t.nbytes for r in pieces for t in r.values()) <= bound


def test_real_planner_honors_loss_cap_and_checks_actual_bytes():
    loss = torch.tensor([[5e-4, 5e-6, 0.0], [8e-4, 4e-6, 0.0]])
    sizes = torch.tensor([[100, 200, 300], [100, 200, 300]], dtype=torch.int64)
    with pytest.raises(ValueError, match="worst expert energy loss"):
        v2.plan_widths(loss, sizes, 1e-5, 250 / v1.GIB)
    widths, worst = v2.plan_widths(loss, sizes, 1e-5, 450 / v1.GIB)
    assert widths.tolist() == [512, 512] and worst <= 1e-5
    with pytest.raises(ValueError, match="budget"):
        v2.check_routed_bytes(451, 450)


def test_external_curves_must_match_source_and_digest(convert, tmp_path):
    out = tmp_path / "pack"
    with pytest.raises(ValueError, match="directory"):
        convert(out, existing_curves=tmp_path / "missing")
    convert(out)
    curves = out / "curves"
    path = curves / "experts-05.safetensors"
    meta = path.with_suffix(".json")
    data = json.loads(meta.read_text())
    for key in ("revision", "source_sha256", "codec"):
        meta.write_text(json.dumps(dict(data, identity=dict(data["identity"], **{key: "other"}))))
        with pytest.raises(ValueError, match=key):
            convert(tmp_path / "bad", existing_curves=curves)
    data["identity"].update(format=v1.FORMAT, converter="previous", policy={})
    meta.write_text(json.dumps(data))
    payload = path.read_bytes()
    path.write_bytes(payload[:-24] + b"\0" * 24)
    with pytest.raises(ValueError, match="SHA"):
        convert(tmp_path / "bad", existing_curves=curves)
    path.write_bytes(payload)
    report = convert(tmp_path / "valid", existing_curves=curves, routed_gib=1.0)
    assert report["curves_sha256"] == {"5": sha(path)}
    assert sum(report["routed_rank_bytes"]) <= report["routed_upper_bound_bytes"] <= v1.GIB
    assert report["routed_budget_bytes"] == v1.GIB
    profile = load_file(path)
    loss = profile["loss"]
    for invalid in (loss[:1], loss + 0.1, loss * float("nan"), -loss):
        save_file({"loss": invalid.contiguous(), "size": profile["size"]}, path)
        meta.write_text(json.dumps(dict(data, sha256=sha(path), file_bytes=path.stat().st_size)))
        with pytest.raises(ValueError, match="curve"):
            convert(tmp_path / "bad", existing_curves=curves)


def test_v1_profiles_are_repriced_for_v2(convert, tmp_path):
    legacy, fresh = tmp_path / "v1", tmp_path / "scan"
    convert(legacy, v1)
    a = convert(fresh, percent=56)
    b = convert(tmp_path / "v2", percent=56, existing_curves=legacy / "curves")
    assert a["routed_rank_bytes"] == b["routed_rank_bytes"]
    assert a["routed_upper_bound_bytes"] == b["routed_upper_bound_bytes"]
    assert a["routed_upper_bound_bytes"] >= sum(b["routed_rank_bytes"])
    assert b["curves_sha256"] == {"5": sha(legacy / "curves" / "experts-05.safetensors")}


def test_swapped_loss_values_cannot_hide_pruning(convert, tmp_path):
    # A valid digest cannot tell a mislabeled curve from the intended layer.
    source = tmp_path / "original"
    convert(source)
    path = source / "curves" / "experts-05.safetensors"
    data = load_file(path)
    data["loss"] = torch.zeros_like(data["loss"])
    changed = path.with_suffix(".changed")
    save_file(data, changed)
    changed.replace(path)
    meta = path.with_suffix(".json")
    info = json.loads(meta.read_text())
    info.update(sha256=sha(path), file_bytes=path.stat().st_size)
    meta.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="energy loss"):
        convert(tmp_path / "out", existing_curves=path.parent)
    assert not (tmp_path / "out" / "myron-flash-v2.json").exists()


def test_interrupted_pack_cannot_reuse_a_looser_source_gate(convert, tmp_path):
    out = tmp_path / "pack"
    convert(out, max_energy_loss=1e-4)
    (out / "myron-flash-v2.json").unlink()
    before = sha(out / "widths.json")
    # Identical widths do not prove that the tighter source L2 check ran.
    with pytest.raises(ValueError, match="conversion changed"):
        convert(out, max_energy_loss=1e-6)
    assert sha(out / "widths.json") == before
    assert not (out / "myron-flash-v2.json").exists()


def test_reject_missing_shard_record_on_a_completed_pack(convert, tmp_path):
    out = tmp_path / "pack"
    convert(out)
    (out / "experts-05.json").unlink()
    before = sha(out / "myron-flash-v2.json")
    with pytest.raises(ValueError, match="manifest"):
        convert(out)
    assert sha(out / "myron-flash-v2.json") == before
    assert not (out / "experts-05.json").exists()


@pytest.mark.parametrize("version", ["600.1", None])
def test_environment_survives_missing_driver_file(monkeypatch, version):
    def missing(path):
        raise FileNotFoundError(path)

    def query(cmd, **kwargs):
        assert "nvidia-smi" in cmd and kwargs["timeout"] > 0
        if version is None:
            raise subprocess.TimeoutExpired(cmd, 1)
        return SimpleNamespace(stdout=f"{version}\n{version}\n")

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    monkeypatch.setattr(Path, "read_text", missing)
    monkeypatch.setattr(subprocess, "run", query)
    assert flash_probe.environment()["driver"] == version


@pytest.mark.parametrize("percent", [50, 56])
def test_budget_accepts_the_exact_trimmed_payload(convert, tmp_path, monkeypatch, percent):
    # Equal 256-aligned choices can occupy different numbers of 128-channel
    # tiles. Count the actual groups on both sides of that cut.
    def mixed(self, layer, expert):
        dead = [0, 1, 96, 129, 142, 255, 258, 340][expert]
        return _bank(seed=layer * 1000 + expert, dead=dead, overflow=True)

    monkeypatch.setattr(_Source, "bank", mixed)
    plain = tmp_path / "plain"
    convert(plain, percent=percent, max_energy_loss=0.0)
    original = json.loads((plain / "myron-flash-v2.json").read_text())
    actual = sum(original["routed_rank_bytes"])
    opts = {"percent": percent, "max_energy_loss": 0.0, "existing_curves": plain / "curves"}
    tight = tmp_path / "tight"
    convert(tight, routed_gib=actual / v1.GIB, **opts)
    data = json.loads((tight / "myron-flash-v2.json").read_text())
    assert data["routed_budget_bytes"] == data["routed_upper_bound_bytes"] == actual
    assert data["routed_rank_bytes"] == original["routed_rank_bytes"]
    # The limit counts tensors, not file headers. A one-byte miss must be
    # caught before publishing a plan or touching any packed outputs.
    short = tmp_path / "short"
    with pytest.raises(ValueError, match="budget"):
        convert(short, routed_gib=(actual - 1) / v1.GIB, **opts)
    assert not (short / "widths.json").exists()
    assert not (short / "experts-05.safetensors").exists()


def test_budgeted_converter_cannot_relax_the_requested_energy_cap(convert, tmp_path, monkeypatch):
    def graded(self, layer, expert):
        bank = _bank(seed=layer * 1000 + expert)
        bank[1][256:] -= 4
        return bank

    monkeypatch.setattr(_Source, "bank", graded)
    out = tmp_path / "pruned"
    convert(out, max_energy_loss=1e-3)
    manifest = json.loads((out / "myron-flash-v2.json").read_text())
    budget = sum(manifest["routed_rank_bytes"]) / v1.GIB
    tight = tmp_path / "tight"
    convert(tight, max_energy_loss=1e-3, routed_gib=budget)
    packed = json.loads((tight / "myron-flash-v2.json").read_text())
    assert 1e-6 < packed["planned_energy_fraction"] <= 1e-3
    assert packed["routed_rank_bytes"] == manifest["routed_rank_bytes"]
    with pytest.raises(ValueError, match="budget"):
        convert(tmp_path / "reject", max_energy_loss=1e-6, routed_gib=budget)
    wide = tmp_path / "wide"
    convert(wide, max_energy_loss=1e-3, routed_gib=1.0, existing_curves=tight / "curves")
    assert json.loads((wide / "myron-flash-v2.json").read_text())["planned_energy_fraction"] == 0


def test_lossless_layer_can_fit_when_narrowing_adds_padding(monkeypatch):
    monkeypatch.setattr(v2, "WIDTH", 512)
    # The first 256 channels in expert zero span 4 + 8 groups. Its 128
    # additional active columns move the cut to 12 + 4 groups. Every other
    # expert needs 12 + 4, so retaining those columns shrinks the layer.
    channels = torch.ones(512, 16, 32, dtype=torch.uint8)
    channels[0, :4] = 32
    channels[0, 4:12, :16] = 32
    channels[0, 12:] = 33
    channels[1:, :8, :11] = 32
    channels[1:, 8:12, :10] = 32
    channels[1:, 12:] = 32
    layout = (channels.flatten(1), torch.zeros(512, 16, dtype=torch.uint8))
    loss = torch.zeros(512, 2)
    loss[0, 0] = 1e-5
    exact = (512 * 256 + 128) * 1562 + 16 * 780 * 512 + 8 * 513
    widths, worst, prices = v2._budget_plan(loss, [layout], 1e-4, exact, 50)
    assert widths.tolist() == [512] + [256] * 511
    assert worst == 0 and prices.tolist() == [exact]

    # Even within one layer an early narrower expert can keep the costs
    # high while the next expert still needs a looser cap.
    same = channels.clone()
    same[1][same[1] == 1] = 33
    mixed = loss.clone()
    mixed[1, 0] = 2e-5
    widths, _, prices = v2._budget_plan(mixed, [(same.flatten(1), layout[1])], 1e-4, exact, 50)
    assert widths.tolist() == [512] + [256] * 511 and prices.tolist() == [exact]

    # A second layer has to narrow. Keep the cheaper, wider layout in
    # this layer even after crossing a second cutoff.
    second = torch.ones(512, 512, dtype=torch.uint8)
    second[:, :256] = 32
    second[0, 256:] = 33
    later = torch.zeros_like(loss)
    later[0, 0] = 2e-5
    cheap = 512 * (256 * 1562 + 8 * 780) + 8 * 513
    layouts = [layout, (second, torch.zeros_like(layout[1]))]
    widths, worst, prices = v2._budget_plan(torch.cat((loss, later)), layouts, 1e-4, exact + cheap, 50)
    assert widths.tolist() == [512] + [256] * 1023
    assert worst <= 2e-5 and prices.tolist() == [exact, cheap]

    # No third cutoff is needed if the cheaper first layer was saved.
    expensive = (512 * 256 + 256) * 1562 + 16 * 780 * 512 + 8 * 513
    loss3 = torch.cat((loss, later, later * 1.5))
    _, worst, prices = v2._budget_plan(loss3, [*layouts, layouts[1]], 1e-4, exact + cheap + expensive, 50)
    assert worst <= 2e-5 and prices.tolist() == [exact, cheap, expensive]


def test_equal_tails_spend_the_last_tile_in_expert_order(monkeypatch):
    monkeypatch.setattr(v2, "EXPERTS", 3)
    monkeypatch.setattr(v2, "WIDTH", 512)
    layout = (torch.arange(512).div(256, rounding_mode="floor").byte().repeat(3, 1) | 32,
              torch.zeros(3, 16, dtype=torch.uint8))
    loss = torch.tensor([[1e-5, 0.0]] * 3)
    budget = 1024 * 1562 + 16 * 780 * 3 + 8 * 4
    widths, worst, prices = v2._budget_plan(loss, [layout], 1e-4, budget, 50)
    assert widths.tolist() == [512, 256, 256]
    assert worst <= 1e-4 and prices.tolist() == [budget]
