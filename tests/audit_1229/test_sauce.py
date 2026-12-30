"""Audit 2026-12-29, group `sauce`: kill tests, sauce ablations, wavefront kernels and bit allocation.

The tests call the real code on CPU with small synthetic inputs. Every finding has at least one test that
fails on the code before its fix. References written out here:
- Unit conversion (Q1-1): one factor default / measured at one shared rate pair.
- Tile layout (Q2-1): numpy's row-major index of a tile in the tensor that wavefront() builds.
- Kendall tau-a (Q3-5): (concordant - discordant) / (n * (n - 1) / 2), Kendall 1938.
- Data mass of an expert (Q3-6, Q2-3): fit tokens routed to it times their domain-balanced weight.
- Storage-limited allocation (Q1-2): one hull step at a time, best gain per unit first.
- Allocation with a traffic cap (Q1-2): the Lagrangian dual bound over both prices.
"""

from __future__ import annotations

import heapq
import importlib.util
import itertools
import json
import math
import random
import subprocess
import sys
import textwrap
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from myron.quant import allocator as alloc
from myron.quant import killtests, multi_depth_sauce, secret_sauce
from myron.quant.cli import main as quant_cli
from myron.quant.contracts import ExpertLayerStats
from myron.quant.doors import DOORS, MODELS
from myron.quant.solver import RecursiveQuantSolver, seed_candidates_for_door

QWEN = MODELS["qwen4-35b-a3b"]
MEASURED = alloc.QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE
K5_PLUS = {p: v for p, v in MEASURED.items() if min(p) >= 5}


# ------------------------------------------------------------------------------------------------
# Q1-1: a measured table without 4/4, 3/3 or 2/2 was merged into the proxy-unit defaults unscaled
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sauce", [True, False])
@pytest.mark.parametrize("pairs, anchor", [
    (tuple(MEASURED), (4, 4)),
    (((3, 3), (3, 4), (3.5, 3.5)), (3, 3)),
    (tuple(K5_PLUS), (5, 5)),
    (((6, 6), (7, 7), (8, 8)), (6, 6)),
    (((3, 4), (3.5, 3.5), (3.5, 4)), (3.5, 3.5)),
    (((4, 5), (5, 6), (6, 7)), (4, 5)),
])
def test_q1_1_measured_table_takes_the_planner_unit_at_a_shared_pair(pairs, anchor, sauce):
    default = alloc.DEFAULT_2D_EPS_SAUCE if sauce else alloc.DEFAULT_2D_EPS_STOCK
    raw = {p: MEASURED[p] for p in pairs}
    scale = default[anchor] / raw[anchor]
    table = alloc.normalize_empirical_eps_2d(raw, sauce=sauce)
    for pair in default.keys() | raw.keys():
        assert table[pair] == pytest.approx(raw[pair] * scale if pair in raw else default[pair])


def test_q1_1_values_already_in_proxy_units_are_not_rescaled():
    raw = {(5, 5): 0.0002, (6, 6): 0.00005}
    table = alloc.normalize_empirical_eps_2d(raw)
    assert (table[5, 5], table[6, 6]) == (0.0002, 0.00005)


def test_q1_1_high_rate_measurements_give_the_plan_of_the_full_table():
    def plan(table):
        return RecursiveQuantSolver(DOORS["rtx5090-32g"], QWEN, eps_2d=table).solve(1).recommended

    (full, full_ledger), (part, part_ledger) = plan(MEASURED), plan(K5_PLUS)
    assert part_ledger.routed_code_bpw == full_ledger.routed_code_bpw > 5.5
    assert (part.per_layer_k, part.per_layer_k_down) == (full.per_layer_k, full.per_layer_k_down)
    assert part_ledger.est_kl_proxy == pytest.approx(full_ledger.est_kl_proxy, rel=0.05)


def test_q1_1_table_without_a_shared_pair_is_refused(tmp_path, capsys):
    raw = {(2.5, 2.5): 0.05, (2.5, 3.5): 0.03}
    with pytest.raises(ValueError, match="4/4"):
        RecursiveQuantSolver(DOORS["rtx5090-32g"], QWEN, eps_2d=raw).solve(1)
    path, out = tmp_path / "eps.json", tmp_path / "plan.json"
    path.write_text(json.dumps({"eps_2d": {f"{gu}/{down}": v for (gu, down), v in raw.items()}}))
    out.write_text("existing plan")
    assert quant_cli(["solve", "--door", "rtx5090-32g", "--model", QWEN.id, "--rounds", "1",
                      "--eps2d-json", str(path), "-o", str(out)]) == 2
    assert "Cannot load calibration" in capsys.readouterr().err
    assert out.read_text() == "existing plan"


# ------------------------------------------------------------------------------------------------
# Q2-1: the wavefront kernels built tensor offsets in int32, which wraps past 2**31 elements
# ------------------------------------------------------------------------------------------------


class _Int:
    """Triton's integer typing: int32 arithmetic wraps, int64 wins, a Python int takes the other operand's type."""

    def __init__(self, value, dtype=np.int32):
        self.v = np.asarray(value).astype(dtype)

    def to(self, dtype):
        return _Int(self.v, dtype)

    def __getitem__(self, key):
        return _Int(self.v[key], self.v.dtype)

    def __index__(self):
        return int(self.v)

    def _apply(self, op, other):
        other = other.v if isinstance(other, _Int) else np.asarray(other, dtype=self.v.dtype)
        dtype = np.promote_types(self.v.dtype, other.dtype)
        with np.errstate(over="ignore"):
            return _Int(op(self.v.astype(dtype), other.astype(dtype)), dtype)

    def __add__(self, other):
        return self._apply(np.add, other)

    def __sub__(self, other):
        return self._apply(np.subtract, other)

    def __mul__(self, other):
        return self._apply(np.multiply, other)


class _Ptr:
    """A tensor name and a signed element offset. Loads and stores only record the offsets they touch."""

    def __init__(self, name, offset=0):
        self.name, self.offset = name, offset

    def __add__(self, other):
        return _Ptr(self.name, self.offset + other.v.astype(np.int64))


def _run_kernel(monkeypatch, name, program, grid, args):
    """Run the body of one program of a real wavefront kernel and return the tiles it touches per tensor."""
    touched = {}

    def access(ptr, value=None):
        tiles, inside = np.divmod(np.asarray(ptr.offset), 256)
        assert sorted(set(inside.ravel().tolist())) == list(range(256))
        touched.setdefault(ptr.name, set()).update(tiles.ravel().tolist())
        return _Int(inside) if ptr.name == "P" else np.zeros(tiles.shape, np.float32)

    tl = types.ModuleType("triton.language")
    tl.constexpr, tl.int64, tl.float32 = int, np.int64, np.float32
    tl.program_id = lambda axis: _Int(program[axis])
    tl.num_programs = lambda axis: _Int(grid[axis])
    tl.arange = lambda start, end: _Int(np.arange(start, end))
    tl.full = np.full
    tl.dot = lambda a, b, acc, input_precision: acc + a @ b
    tl.load = tl.store = access
    triton = types.ModuleType("triton")
    triton.jit, triton.language = (lambda **options: lambda fn: fn), tl
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", tl)
    path = Path(alloc.__file__).with_name("sauce_wavefront.py")
    spec = importlib.util.spec_from_file_location("wavefront_with_recorded_offsets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    getattr(module, name)(*args)
    return touched


@pytest.mark.parametrize("hidden, intermediate, experts", [(4608, 2304, 64), (8192, 8192, 40)])
def test_q2_1_kernel_offsets_stay_inside_their_tensors_in_a_large_batch(monkeypatch, hidden, intermediate, experts):
    # Gate and up are stacked, so a batch of experts makes twice as many projections.
    batch, K, N = 2 * experts, hidden // 16, intermediate // 16
    assert batch * hidden**2 > 2**31
    diag, i, last = 200, 3, batch - 1
    first = max(0, diag + 1 - N)
    count = min(K, diag + 1) - first
    a, c = first + i, diag - first - i

    def tiles(rows, cols, *index):
        return {int(np.ravel_multi_index((last, *index), (batch, rows, cols)))}

    def run(name, tensors):
        args = [_Ptr(t) for t in tensors] + [_Int(diag), _Int(first), K, N]
        return _run_kernel(monkeypatch, name, (i, last, 0), (count, batch, 1), args)

    step = {last * count + i}
    assert run("_feedback", ("W", "LK", "LN", "E", "R", "T")) == {
        "W": tiles(K, N, a, c),
        "LK": set().union(*(tiles(K, K, a, b) for b in range(a + 1, K))),
        "LN": set().union(*(tiles(N, N, c, d) for d in range(c + 1, N))),
        "E": set().union(*(tiles(K, N, a, d) for d in range(c + 1, N))),
        "R": set().union(*(tiles(N, K, c, b) for b in range(a, K))),
        "T": step,
    }
    assert run("_commit", ("W", "Q", "I", "P", "E", "R", "Enc")) == {
        **{t: tiles(K, N, a, c) for t in ("W", "E", "Enc")},
        "R": tiles(N, K, c, a), "Q": step, "I": step, "P": {0},
    }


_LARGE_BATCH = textwrap.dedent(
    """
    import sys, types
    import torch

    sys.path.insert(0, {repo!r})
    batch, k, n, device = {batch}, {k}, {n}, {device!r}
    torch.manual_seed(3)
    order = torch.randperm(256, device=device)
    for name in ("exllamav3", "exllamav3.modules", "exllamav3.modules.quant", "exllamav3.modules.quant.exl3_lib"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules[name].quantize = types.SimpleNamespace(
        tensor_core_perm=lambda device: order, tensor_core_perm_i=lambda device: order.argsort())
    from myron.quant.sauce_wavefront import wavefront

    def grid(tiles, args):
        codes = (tiles * 8).round()
        return codes / 8, codes.short()

    w = torch.randn(k, n, device=device)
    lk, ln = [(torch.randn(d, d, device=device) * 0.004).tril(-16) for d in (k, n)]
    one, one_codes = wavefront(w[None], lk[None], ln[None], None, quantize_tiles=grid)
    many, codes = wavefront(*(x.expand(batch, *x.shape) for x in (w, lk, ln)), None, quantize_tiles=grid)
    same = torch.equal(many[-1], one[0]) and torch.equal(codes[-1], one_codes[0])
    print("last projection equals the single run:", same)
    sys.exit(0 if same else 3)
    """
)


@pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")), reason="needs CUDA and Triton")
def test_q2_1_last_projection_of_a_large_batch_matches_a_single_run(tmp_path):
    """104 stacked projections of 4608 x 4608 factors: LK holds 2.2e9 elements, about 10 GB of GPU memory.

    Runs in a subprocess, because an illegal memory access poisons the CUDA context.
    """
    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        pytest.skip("needs 12 GB of free GPU memory")
    script = tmp_path / "large_batch.py"
    repo = str(Path(alloc.__file__).resolve().parents[2])
    script.write_text(_LARGE_BATCH.format(repo=repo, batch=104, k=4608, n=128, device="cuda"))
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-800:]


# ------------------------------------------------------------------------------------------------
# Q3-5: Kill Test 2 left tied and NaN pairs out of the denominator of tau-a
# ------------------------------------------------------------------------------------------------


def _tau_a(xs, ys):
    pairs = list(itertools.combinations(range(len(xs)), 2))
    return sum(np.sign(xs[i] - xs[j]) * np.sign(ys[i] - ys[j]) for i, j in pairs) / len(pairs)


def test_q3_5_tied_pairs_count_against_the_proxy():
    # The proxy separates one candidate and ties the other four: 4 concordant pairs of 10.
    verdict = killtests.eval_proxy_rank_killtest([0, 0, 0, 0, 1], [5, 3, 4, 1, 9])
    assert verdict.measured_value == pytest.approx(0.4)
    assert not verdict.passed and verdict.action_on_result.startswith("KILL")


def test_q3_5_kendall_tau_is_tau_a_with_and_without_ties():
    rng = np.random.default_rng(5)
    for levels in (2, 3, 5, 1000):
        for n in (2, 3, 8, 15):
            xs, ys = rng.integers(levels, size=(2, n)) / 7
            assert killtests.kendall_tau(xs, ys) == pytest.approx(_tau_a(xs, ys))
    assert killtests.kendall_tau([1, 1, 1], [1, 2, 3]) == 0
    # Differences whose product underflows to zero are still ordered pairs.
    assert killtests.kendall_tau([0, 1e-200], [0, 1e-200]) == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_q3_5_a_missing_score_is_an_error_not_a_skipped_pair(bad):
    for proxy, truth in (([bad] * 5 + [1, 2, 3], [9, 1, 5, 3, 7, 1, 2, 3]), ([1, 2, 3], [1, 2, bad])):
        with pytest.raises(ValueError, match="finite"):
            killtests.eval_proxy_rank_killtest(proxy, truth)


# ------------------------------------------------------------------------------------------------
# Q3-7: the Kill Test 1 record paired the larger metric with the smaller threshold
# ------------------------------------------------------------------------------------------------


def test_q3_7_headroom_record_carries_its_decision():
    values = (-4.0, 0.0, 3.0, 4.0, 7.9, 8.0, 8.5, 11.0, 11.5, 12.0, 13.0)
    verdicts = {p: killtests.eval_headroom_killtest(*p) for p in itertools.product(values, repeat=2)}
    for (goodput, kl), v in verdicts.items():
        assert v.passed == (goodput >= 8.0 or kl >= 12.0)
        assert v.passed == (v.measured_value >= v.threshold), (goodput, kl)
    for (goodput, kl), v in verdicts.items():
        assert (v.metric_name, v.measured_value, v.threshold) in (
            ("goodput_gain_%", goodput, 8.0), ("kl_reduction_%", kl, 12.0))
    near_miss = verdicts[3.0, 11.0]
    assert (near_miss.metric_name, near_miss.measured_value, near_miss.threshold) == ("kl_reduction_%", 11.0, 12.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_q3_7_gates_refuse_a_missing_measurement(bad):
    for gate, args in ((killtests.eval_headroom_killtest, (bad, 13.0)), (killtests.eval_headroom_killtest, (9.0, bad)),
                       (killtests.eval_fusion_tax_killtest, (bad, 30.8)), (killtests.eval_fusion_tax_killtest, (31.2, bad))):
        with pytest.raises(ValueError, match="finite"):
            gate(*args)


# ------------------------------------------------------------------------------------------------
# Q3-6 and Q2-3: the decision-token boost changed an expert's data mass against the tau prior
# ------------------------------------------------------------------------------------------------

HIDDEN, INTER, TAU = 24, 12, 512.0
# 64 sequences of domain "big" and 16 of "small", 50 tokens each, half of each domain used for fitting.
# A big sequence sends 30 tokens to expert 0, the decision window among them, and 20 to expert 2.
# A small sequence sends all its tokens to expert 1, again with a decision window.
# Domain-balanced weights with mean 1 are 2000 / (2 * 1600) and 2000 / (2 * 400) per fit token.
DATA_MASS = {0: 32 * 30 * 0.625, 1: 8 * 50 * 2.5, 2: 32 * 20 * 0.625}


class _CudaOnCpu(torch.overrides.TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.cuda:
            return args[0]
        kwargs = dict(kwargs or {})
        if "cuda" in str(kwargs.get("device", "")):
            kwargs["device"] = "cpu"
        return func(*("cpu" if isinstance(a, torch.device) else a for a in args), **kwargs)


@pytest.fixture
def ablation(monkeypatch, tmp_path):
    """Calibration files and stand-ins for ExLlamaV3 and the external DeepSeek scripts.

    Every input row has unit norm and every router weight is 1, so the trace of a gate/up Hessian is the
    expert's data mass plus tau. The quantizer records that trace and returns the weight unchanged.
    """
    domains = ["small" if i % 5 == 4 else "big" for i in range(80)]
    tokens = [1 if pos == 10 else 5 for _ in domains for pos in range(50)]
    save_file({"tokens": torch.tensor(tokens), "offsets": torch.arange(0, 4001, 50)}, tmp_path / "cal.safetensors")
    (tmp_path / "index.json").write_text(json.dumps([{"domain": d, "length": 50} for d in domains]))
    route = [1 if d == "small" else 0 if pos < 30 else 2 for d in domains for pos in range(50)]

    rng = torch.Generator().manual_seed(7)
    rows = torch.nn.functional.normalize(torch.randn(4000, HIDDEN, generator=rng, dtype=torch.float32), dim=1)

    def linear(out, inp):
        return types.SimpleNamespace(weight=torch.randn(out, inp, generator=rng, dtype=torch.float32) * 0.3, scale=None)

    ffn = types.SimpleNamespace(
        n_routed_experts=3, gate=lambda x, _: (torch.ones(4000, 1), torch.tensor(route)[:, None]),
        experts=[types.SimpleNamespace(w1=linear(INTER, HIDDEN), w3=linear(INTER, HIDDEN), w2=linear(HIDDEN, INTER))
                 for _ in range(3)])

    class Ffn(types.SimpleNamespace):
        def __call__(self, x):
            return x

        shared_experts = __call__

    class Streamer:
        def __init__(self, ckpt_dir, seqs):
            assert len(seqs) == 80
            self.args = types.SimpleNamespace(swiglu_limit=10.0)

        def load(self, layer):
            return types.SimpleNamespace(ffn=Ffn(**vars(ffn)))

        def run_layer(self, blk, moe=None):
            moe(rows.half(), blk)

    def forward(x, g, w1, w3, w2, limit):
        gate = torch.nn.functional.silu((x.float() @ w1.float().T).clamp(max=limit))
        return (gate * (x.float() @ w3.float().T).clamp(-limit, limit) * g.float()[:, None]) @ w2.float().T

    seen = []

    def quantize_exl3(w, h, args, return_weight_q=False):
        if len(h["H"]) == HIDDEN and h["H"].count_nonzero() > HIDDEN:  # gate/up, not the identity control
            seen.append((int(h["first_key"].split(".")[1][1:]), float(h["H"].trace()), h["count"]))
        scales = dict(suh=torch.ones(w.shape[0]), svh=torch.ones(w.shape[1]))
        return w.float().clone(), None, dict(trellis=w.float().clone(), **scales)

    class LinearEXL3:
        def __init__(self, config, inp, out, trellis, **scales):
            self.weight = trellis.half()

        def get_weight_tensor(self):
            return self.weight

    for name, attrs in {
        "exllamav3": {}, "exllamav3.modules": {}, "exllamav3.modules.quant": {}, "dsv41q": {},
        "exllamav3.modules.quant.exl3_lib": {}, "exllamav3.modules.quant.exl3": dict(LinearEXL3=LinearEXL3),
        "exllamav3.modules.quant.exl3_lib.quantize": dict(
            quantize_exl3=quantize_exl3,
            quantize_exl3_batch=lambda ws, hs, args: [quantize_exl3(*x)[1:] for x in zip(ws, hs, args, strict=True)]),
        "dsv41q.exl3": dict(expert_forward_dense=forward, mxfp4_dequant=lambda w, scale: w.float()),
        "dsv41q.stream": dict(Streamer=Streamer), "p4_pass0": dict(coarse=lambda domain: domain),
    }.items():
        module = types.ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    dtype = torch.get_default_dtype()

    def run(function, **kwargs):
        with _CudaOnCpu():
            function("ckpt", str(tmp_path / "cal.safetensors"), str(tmp_path / "index.json"), str(tmp_path), "",
                     frac_seqs=1.0, tau=TAU, **kwargs)
        return seen

    yield run
    torch.set_default_dtype(dtype)


def test_q3_6_every_multi_depth_arm_weighs_the_data_alike_against_the_prior(ablation):
    seen = ablation(multi_depth_sauce.run_multi_depth, layers=[0])
    assert {expert for expert, _, _ in seen} == set(DATA_MASS)
    for expert, trace, _ in seen:
        assert trace == pytest.approx(DATA_MASS[expert] + TAU, rel=2e-3)
    assert all(count == DATA_MASS[expert] + TAU for expert, _, count in seen)


def test_q2_3_every_ablation_arm_weighs_the_data_alike_against_the_prior(ablation):
    seen = ablation(secret_sauce.run_ablation, target_layer=0)
    assert {expert for expert, _, _ in seen} == set(DATA_MASS)
    for expert, trace, _ in seen:
        assert trace == pytest.approx(DATA_MASS[expert] + TAU, rel=2e-3)


def test_q2_3_decision_boost_only_moves_weight_between_tokens():
    weights = torch.tensor([0.625, 0.625, 2.5, 2.5, 0.625])
    decision = torch.tensor([True, False, True, False, False])
    boosted = secret_sauce.boost_decision_tokens(weights, decision, 2.0)
    assert float(boosted.sum()) == pytest.approx(float(weights.sum()))
    relative = boosted / weights
    torch.testing.assert_close(relative, relative[1] * torch.tensor([2.0, 1.0, 2.0, 1.0, 1.0]))
    assert torch.equal(secret_sauce.boost_decision_tokens(weights, torch.zeros(5, dtype=torch.bool), 2.0), weights)


# ------------------------------------------------------------------------------------------------
# Q1-2: a fixed 22-step bisection left budget unspent when expert weights span more than 2**22
# ------------------------------------------------------------------------------------------------


def _heavy_tailed_stats(model):
    """Lognormal routing (sigma 2) with one expert per layer that holds half of the token share."""
    rng, tokens, stats = random.Random(7), 131072, {}
    for layer in range(model.num_layers):
        traffic = [max(1, int(1e6 * math.exp(rng.gauss(0, 2.0)))) for _ in range(model.num_routed_experts)]
        counts = alloc._slot_counts(traffic, tokens, model.top_k_experts)
        share = [c * rng.uniform(0.5, 2.0) * 0.06 for c in counts]
        share[(layer * 17 + 3) % model.num_routed_experts] = 0.5 * tokens
        stats[layer] = ExpertLayerStats(layer, tokens, counts, share, share, share)
    return stats


def _greedy_fill(weights, hull, capacity):
    """Buy hull steps one at a time, best gain per unit first, until none that still pays fits."""
    level, spare = [0] * len(weights), capacity - len(weights) * hull[0][0]

    def offer(i):
        if level[i] + 1 < len(hull) and weights[i] > 0:
            (cost, loss), (next_cost, next_loss) = hull[level[i]:level[i] + 2]
            heapq.heappush(offers, (weights[i] * (next_loss - loss) / (next_cost - cost), -i, next_cost - cost))

    offers = []
    for i in range(len(weights)):
        offer(i)
    while offers:
        _, i, extra = heapq.heappop(offers)
        if extra <= spare:
            spare -= extra
            level[-i] += 1
            offer(-i)
    return spare, math.fsum(w * hull[j][1] for w, j in zip(weights, level, strict=True))


@pytest.mark.parametrize("model_id, target, pairs", [
    ("dsv41-flash-1214", 4.7, ((2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (4, 5), (5, 5))),
    ("qwen4-35b-a3b", 7.93, ((4, 4), (4, 5), (5, 5), (5, 6), (6, 6), (7, 7), (7, 8), (8, 8))),
])
def test_q1_2_heavy_tailed_experts_use_the_storage_target(model_id, target, pairs):
    model = MODELS[model_id]
    stats, alpha = _heavy_tailed_stats(model), alloc.default_v41_alpha(model.num_layers)
    recipe = replace(seed_candidates_for_door(DOORS["2x-spark-1m"], model)[0], allowed_2d_pairs=pairs,
                     routed_target_bpw=target, decode_bpw_cap=0, encoder_sauce="swiglu_2hess_gptaq",
                     super_expert_energy_share=0, rtaq_top_fraction=0, k_bucket_penalty=0, include_drafter=False)
    gate_up, down = alloc.allocate_routed_experts_2d(recipe, model, stats, alpha)

    table = alloc.DEFAULT_2D_EPS_SAUCE
    hull = [(alloc.projection_units(*p), table[p]) for p in alloc.lower_convex_hull_2d(pairs, table)]
    weights = [w for layer in range(model.num_layers)
               for w in alloc.expert_importance(recipe, alpha[layer], stats[layer], model.num_routed_experts)]
    assert max(weights) / min(w for w in weights if w) > 2**22
    bank = [p for layer in range(model.num_layers) for p in zip(gate_up[layer], down[layer], strict=True)]
    capacity = math.floor(target * 6 * len(bank))
    spare = capacity - sum(alloc.projection_units(*p) for p in bank)
    best_spare, best_loss = _greedy_fill(weights, hull, capacity)
    assert spare == best_spare < 6
    assert math.fsum(w * table[p] for w, p in zip(weights, bank, strict=True)) == pytest.approx(best_loss, rel=1e-12)


def _dual_bound(loss, units, traffic, storage, heat):
    """Largest Lagrangian dual value over both prices: no bank within both budgets has a smaller loss."""

    def dual(store_price, heat_price):
        cost = loss + (store_price + heat_price * traffic[:, None]) * units
        pick = units[cost.argmin(1)]
        return cost.min(1).sum() - store_price * storage - heat_price * heat, pick.sum(), (traffic * pick).sum()

    def best(heat_price):
        # The dual is concave in each price and its slope is the excess over that budget.
        lo, hi = 1e-20, 1.0
        for _ in range(50):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if dual(mid, heat_price)[1] > storage else (lo, mid)
        return max(dual(price, heat_price) for price in (0.0, lo, hi)), dual(hi, heat_price)[2]

    lo, hi, bound = 1e-20, 1.0, best(0.0)[0][0]
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        (value, *_), used = best(mid)
        bound = max(bound, value)
        lo, hi = (mid, hi) if used > heat else (lo, mid)
    return bound


# The first two caps need a traffic price above 32. No price meets the third at full storage.
@pytest.mark.parametrize("target, cap", [(2.566, 2.616), (2.801, 2.851), (2.801, 2.751)])
def test_q1_2_heavy_tailed_traffic_under_a_decode_cap_stays_near_the_optimum(target, cap):
    model = MODELS["dsv41-flash-1214"]
    stats, alpha = _heavy_tailed_stats(model), alloc.default_v41_alpha(model.num_layers)
    pairs = ((2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (4, 5), (5, 5))
    recipe = replace(seed_candidates_for_door(DOORS["2x-spark-1m"], model)[0], allowed_2d_pairs=pairs,
                     routed_target_bpw=target, decode_bpw_cap=cap, encoder_sauce="swiglu_2hess_gptaq",
                     super_expert_energy_share=0, rtaq_top_fraction=0, k_bucket_penalty=0, include_drafter=False)
    gate_up, down = alloc.allocate_routed_experts_2d(recipe, model, stats, alpha)

    rows = [(w, c) for layer in range(model.num_layers) for w, c in zip(
        alloc.expert_importance(recipe, alpha[layer], stats[layer], model.num_routed_experts), stats[layer].counts)]
    weights, traffic = np.array(rows).T
    units = np.array([alloc.projection_units(*p) for p in pairs], dtype=float)
    table = np.array([alloc.DEFAULT_2D_EPS_SAUCE[p] for p in pairs])
    chosen = np.array([pairs.index(p) for layer in range(model.num_layers)
                       for p in zip(gate_up[layer], down[layer], strict=True)])
    storage, heat = target * 6 * len(weights), cap * 6 * traffic.sum()
    assert units[chosen].sum() <= storage and (traffic * units[chosen]).sum() <= heat
    bound = _dual_bound(weights[:, None] * table, units, traffic, storage, heat)
    assert (weights * table[chosen]).sum() <= 1.005 * bound


def test_q1_2_no_step_that_pays_and_fits_both_budgets_is_left():
    rng = random.Random(1229)
    pairs, table = ((2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (5, 5)), alloc.DEFAULT_2D_EPS_SAUCE
    hull = [alloc.projection_units(*p) for p in alloc.lower_convex_hull_2d(pairs, table)]
    base = replace(seed_candidates_for_door(DOORS["2x-spark-1m"], QWEN)[0], allowed_2d_pairs=pairs,
                   encoder_sauce="swiglu_2hess_gptaq", super_expert_energy_share=0, rtaq_top_fraction=0,
                   k_bucket_penalty=0, include_drafter=False)
    for _ in range(300):
        experts, tokens = rng.randint(4, 24), 1000
        model = replace(QWEN, num_layers=1, num_routed_experts=experts, top_k_experts=2, drafter_reads_layers=())
        counts = alloc._slot_counts([math.ceil(1e6 * math.exp(rng.gauss(0, 2))) for _ in range(experts)], tokens, 2)
        share = [math.exp(-12 * rng.random()) for _ in range(experts)]
        stats = {0: ExpertLayerStats(0, tokens, counts, share, share, share)}
        recipe = replace(base, routed_target_bpw=rng.uniform(2, 5), decode_bpw_cap=rng.choice((0, rng.uniform(2, 5))))
        gate_up, down = alloc.allocate_routed_experts_2d(recipe, model, stats, {0: 1.0})
        units = [alloc.projection_units(*p) for p in zip(gate_up[0], down[0], strict=True)]
        spare = recipe.routed_target_bpw * 6 * experts - sum(units)
        room = (recipe.decode_bpw_cap or math.inf) * 6 * 2 * tokens - sum(u * c for u, c in zip(units, counts, strict=True))
        assert spare >= 0 and room >= 0
        for unit, count in zip(units, counts, strict=True):
            step = min((u for u in hull if u > unit), default=math.inf) - unit
            assert step > spare or step * count > room
