"""Audit 2026-12-29, group `sauce`: kill tests, sauce ablations, wavefront kernels and bit allocation.

Each test calls the real code on CPU with small synthetic inputs and fails on the code before the fix.
References written out here:
- Unit conversion (Q1-1): one factor default / measured at one shared rate pair.
"""

from __future__ import annotations

import json

import pytest

from myron.quant import allocator as alloc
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
