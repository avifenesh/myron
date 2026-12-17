"""Tie the planner to physical Qwen4 load and verifier allocations."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from drinkme.adapters import memra
from drinkme.allocator import export_exl3_moe_plan
from drinkme.cli import main
from drinkme.doors import DOORS, MODELS, qwen4_dflash2, qwen4_tether
from drinkme.ledger import evaluate_recipe
from drinkme.solver import RecursiveQuantSolver, estimate_cliff_routed_bpw, seed_candidates_for_door


ADA = replace(DOORS["rtx4090-24g"], executor="memra")
QWEN = MODELS["qwen4-35b-a3b"]
DOCS = Path(__file__).resolve().parents[2] / "docs/quant"


def allocation(door, model, candidate=False):
    # Ordered pairs in quantization_config.json, cross-checked against the
    # physical gate, up and down tile widths of both checkpoints.
    if candidate:
        gu = [5 if i in (0, 1, 2, 3, 4, 6) else 4 for i in range(40)]
        down = [5] * 40
    else:
        gu = [4] * 16 + [3.5] * 24
        down = [5 if i < 21 or i == 24 else 4 for i in range(40)]
    return replace(seed_candidates_for_door(door, model)[0], head_k=8 if candidate else 6,
                   routed_target_bpw=133/30 if candidate else 239/60, decode_bpw_cap=0,
                   allowed_2d_pairs=tuple(sorted(set(zip(gu, down, strict=True)))),
                   per_layer_k={i: [k] * 256 for i, k in enumerate(gu)},
                   per_layer_k_down={i: [k] * 256 for i, k in enumerate(down)})


@pytest.mark.parametrize("candidate", [False, True])
def test_ada_load_matches_physical_sweeps(candidate):
    ref = json.loads((DOCS / ("tether-4090-candidate.json" if candidate else "tether-4090.json")).read_text())
    door = replace(ADA, verify_tokens=4)
    model = qwen4_tether()
    recipe = allocation(door, model, candidate)
    ledger = evaluate_recipe(recipe, door, model)
    view = ledger.execution_layout
    assert view["allocated"] and view["mtp_loaded"] is False
    assert type(view["total_load_bytes"]) is int
    assert view["target_load_bytes"] == ref["target_live_bytes"]
    assert view["draft_load_bytes"] == ref["draft_live_bytes"]
    assert view["total_load_bytes"] == ref["target_live_bytes"] + ref["draft_live_bytes"]
    assert ledger.routed_gib_per_rank * 2**30 == (18_009_227_264 if candidate else 16_197_287_936)
    assert ledger.head_embed_gib_per_rank * 2**30 == (509_060_096 if candidate else 381_920_256)
    assert ledger.kv_gib_per_rank == 1.77362060546875
    # Loading was measured with short requests. It cannot establish a fit for
    # two 64K sessions with the full scratch and safety margins.
    assert not ledger.feasible and any("ceiling" in why for why in ledger.prune_reasons)


def test_laptop_initial_state_and_rollback_match_live_allocations():
    ref = json.loads((DOCS / "tether-pool.json").read_text())
    for row in ref["rollback"]:
        door = replace(DOORS["rtx5090-24g"], context_tokens=row["capacity"], verify_tokens=row["width"],
                       max_concurrent_seqs=1, kv_pool_gib_per_rank=None)
        model = qwen4_tether()
        ledger = evaluate_recipe(allocation(door, model), door, model)
        view = ledger.execution_layout
        state = view["state_per_sequence"]
        assert view["target_load_bytes"] == ref["target_used"]
        assert view["total_load_bytes"] == ref["loaded_used"]
        assert state["initial_target_bytes"] + ref["target_used"] == row["before"]
        assert row["before"] + state["rollback_bytes"] == row["after"]
        assert state["ring_rows"] == row["ring"]
        assert state["raw_indexer_bytes"] == 2_785_280 and state["pooled_indexer_bytes"] == 0
        assert state["max_prompt_plus_output"] == 1100 - row["width"] - 3


def test_mtp_dflash_and_plain_memory_do_not_overlap():
    mtp = replace(ADA, verify_tokens=4)
    assert evaluate_recipe(allocation(ADA, QWEN), ADA, QWEN).execution_layout["total_load_bytes"] == 20_291_052_168
    for model, delta in ((QWEN, 723_920_896), (qwen4_dflash2(), 151_131_136), (qwen4_tether(), 787_128_960)):
        recipe = allocation(mtp, model)
        ledger = evaluate_recipe(recipe, mtp, model)
        view = ledger.execution_layout
        assert view["total_load_bytes"] == 20_291_052_168 + delta
        assert view["mtp_loaded"] is (model == QWEN)
        state = view["state_per_sequence"]
        assert state["initial_mtp_bytes"] == (71_303_168 if model == QWEN else 0)
        assert state["mtp_indexer_bytes"] == (17_301_504 if model == QWEN else 0)
        assert state["block_kv_bytes"] == (42_188_800 if model == qwen4_dflash2() else 0)
        assert state["tap_bytes"] == (5_242_880 if model == qwen4_dflash2() else 0)
        assert state["ring_rows"] == (512 if model == QWEN else 256)
        assert ledger.kv_gib_per_rank == 1.77362060546875 + 2 * (
            state["block_kv_bytes"] + state["initial_mtp_bytes"] + state["mtp_indexer_bytes"]) / 2**30
        assert ("drafter" in export_exl3_moe_plan(recipe, model, door=mtp)) == (model == QWEN)
    pre = replace(mtp, mtp_prefix_rollback=True)
    full, prefix = [evaluate_recipe(allocation(d, QWEN), d, QWEN) for d in (mtp, pre)]
    assert (full.runtime_scratch_gib_per_rank - prefix.runtime_scratch_gib_per_rank) * 2**30 == pytest.approx(
        2 * 62_914_560)


def test_indexer_growth_and_minimum_request_geometry():
    for n, expected in ((0, (0, 0)), (1, (8704, 0)), (64, (8704, 0)), (65, (17408, 0)),
                        (2051, (557056, 0)), (2052, (557056, 524288)), (4099, (1114112, 524288)),
                        (4100, (1114112, 1048576))):
        assert memra.indexer_bytes(n) == expected
    for n in (-1, False, 1_048_577):
        with pytest.raises(ValueError):
            memra.indexer_bytes(n)
    for model, width, minimum in ((QWEN, 1, 6), (QWEN, 3, 9), (qwen4_tether(), 9, 14),
                                   (qwen4_dflash2(), 2, 7)):
        door = replace(ADA, verify_tokens=width, context_tokens=minimum)
        with pytest.raises(ValueError, match="capacity"):
            memra.resolve(replace(door, context_tokens=minimum-1), model)
        state = evaluate_recipe(allocation(door, model), door, model).execution_layout["state_per_sequence"]
        assert state["max_prompt_plus_output"] == (3 if width == 3 else 2)
        if model.block_draft:
            assert state["ring_rows"] == width + 2


def test_native_layout_rejects_bad_geometry_and_bad_placements():
    model = qwen4_tether()
    door = replace(ADA, verify_tokens=4)
    for changes in (dict(tp_ranks=2), dict(arch="metal4"), dict(verify_tokens=10), dict(verify_tokens=1),
                    dict(mtp_prefix_rollback=True), dict(nvme_mmap_allowed=False), dict(resident_dense_bits=32)):
        with pytest.raises(ValueError):
            RecursiveQuantSolver(replace(door, **changes), model)
    for changed in (replace(model, num_layers=39), replace(model, revision="unverified"),
                    replace(model, block_draft=replace(model.block_draft, host_weight_bytes=0))):
        with pytest.raises(ValueError):
            RecursiveQuantSolver(door, changed)
        with pytest.raises(ValueError):
            export_exl3_moe_plan(allocation(door, model), changed)
    recipe = allocation(door, model)
    low = evaluate_recipe(recipe, replace(door, host_ram_offload_gib=2), model)
    assert low.host_pinned_gib * 2**30 == 2_288_517_120 and not low.feasible
    assert any("host RAM" in why for why in low.prune_reasons)
    uma = evaluate_recipe(recipe, DOORS["1x-spark-128g"], model)
    assert uma.host_pinned_gib == uma.nvme_mmap_gib == 0
    assert uma.head_embed_gib_per_rank * 2**30 == 381_920_256 + 2_288_517_120 + 20_800_491_544
    assert uma.execution_layout["shared_lookup_bytes"] == 2_288_517_120 + 20_800_491_544


def test_native_banks_require_both_the_runtime_and_compact_codec():
    model = qwen4_tether()
    door = replace(ADA, verify_tokens=5)
    recipe = allocation(door, model)
    for changes in (dict(head_k=3.5), dict(head_k=2), dict(dense_k=7.5), dict(offload_embed_host=False),
                    dict(include_drafter=False), dict(drop_vision_tower=False), dict(scheme="oq4e"),
                    dict(per_layer_k={**recipe.per_layer_k, 39: [2]*256}),
                    dict(per_layer_k_down={**recipe.per_layer_k_down, 10: [4.5]*256}),
                    dict(per_layer_k={**recipe.per_layer_k, 9: [4]*255+[5]})):
        bad = replace(recipe, **changes)
        with pytest.raises(ValueError):
            evaluate_recipe(bad, door, model)
        with pytest.raises(ValueError):
            export_exl3_moe_plan(bad, model)
    estimate = seed_candidates_for_door(door, model)[-1]
    for changes in (dict(allowed_k_grid=(2, 4)), dict(allowed_2d_pairs=((4, 4.5),)),
                    dict(routed_target_bpw=2.99), dict(routed_target_bpw=float("nan"))):
        with pytest.raises(ValueError):
            evaluate_recipe(replace(estimate, **changes), door, model)
    for changes in (dict(drafter_expert_k=4.5), dict(drafter_dense_k=2)):
        with pytest.raises(ValueError):
            estimate_cliff_routed_bpw(door, QWEN, **changes)


def test_memra_cli_rejects_unusable_inputs_without_overwriting(tmp_path, capsys):
    out = tmp_path / "plan.json"
    args = ["solve", "--door", ADA.id, "--model", QWEN.id, "--memra", "--rounds", "1", "-o", str(out)]
    out.write_text("previous")
    assert main(args + ["--verify-tokens", "10"]) == 2
    assert main(args + ["--context-tokens", "9", "--verify-tokens", "4"]) == 2
    assert main(args + ["--context-tokens", "1048576", "--sequences", "3"]) == 1
    assert "ceiling" in capsys.readouterr().out
    assert out.read_text() == "previous"
    assert main(args + ["--context-tokens", "16384", "--sequences", "1", "--verify-tokens", "4",
                        "--prefix-rollback"]) == 0
    info = json.loads(out.read_bytes())
    view = info["ledger"]["execution_layout"]
    assert info["executor"] == "memra" and view["sequences"] == 1 and view["mtp_loaded"]
    assert view["state_per_sequence"]["capacity"] == 16384 and view["state_per_sequence"]["prefix_only"]
    for row in info["exl3_moe_plan"]["layers"].values():
        for codes in row.values():
            assert len(codes) == 256 and len(set(codes)) == 1 and codes[0] in "3c45678"
