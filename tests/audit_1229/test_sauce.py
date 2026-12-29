"""Audit 2026-12-29, group `sauce`: kill tests, sauce ablations, wavefront kernels and bit allocation.

The tests call the real code on CPU with small synthetic inputs. Every finding has at least one test that
fails on the code before its fix. References written out here:
- Unit conversion (Q1-1): one factor default / measured at one shared rate pair.
- Tile layout (Q2-1): numpy's row-major index of a tile in the tensor that wavefront() builds.
- Kendall tau-a (Q3-5): (concordant - discordant) / (n * (n - 1) / 2), Kendall 1938.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from myron.quant import allocator as alloc
from myron.quant import killtests
from myron.quant.cli import main as quant_cli
from myron.quant.doors import DOORS, MODELS
from myron.quant.solver import RecursiveQuantSolver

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
