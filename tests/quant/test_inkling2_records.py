"""Layer retirement and receipt generation must see exactly the same experts."""
import json

import pytest

from drinkme import inkling2_records as records
from drinkme.inkling2_records import packed_layer


def test_retry_with_smaller_groups_preserves_order_and_rejects_mixed_prefixes(tmp_path):
    nat = dict(layer=3, inputs="inputs", prefix="kd-exl3", calibration_sha256="prefix")
    groups = [
        dict(first=a, end=b, plan="plan", prefix="kd-exl3", calibration_sha256="prefix")
        for a, b in [(0, 32), (32, 48), (48, 64)]
    ]
    q = dict(layer=3, experts=64, kd_teacher="kd-exl3", kd_batches=313, kd_tokens=100,
             calibration_sha256="prefix", batches=groups)

    def collect():
        return packed_layer(tmp_path, 3, q, nat, experts=64, batches=313, tokens=100,
                            teacher="kd-exl3", plan_sha="plan", inputs_sha="inputs")

    assert [p.name for p, _ in collect()] == [f"exl-3-{a}.safetensors" for a in (0, 32, 48)]
    for key, value in [("first", 31), ("first", 33), ("first", 32.0), ("end", 48.0),
                       ("end", 32), ("prefix", "nat"),
                       ("plan", "other"), ("calibration_sha256", "other")]:
        saved = groups[1][key]
        groups[1][key] = value
        with pytest.raises(ValueError):
            collect()
        groups[1][key] = saved
    groups.pop()
    with pytest.raises(ValueError, match="Incomplete"):
        collect()


def write_json(path, data):
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("name", ["config.json", "model.safetensors.index.json"])
def test_resumed_prefix_cannot_acquire_new_source_metadata(tmp_path, name):
    raw = tmp_path / "raw"
    raw.mkdir()
    for key in ("config.json", "model.safetensors.index.json"):
        write_json(raw / key, {"revision": "original"})
    path = tmp_path / "plan.json"
    recipe = {"input_sha256": "inputs", "k_gu": 4}
    records.bind_plan(path, recipe, raw, write_json)
    original = path.read_bytes()
    records.bind_plan(path, recipe, raw, write_json)
    write_json(raw / name, {"revision": "other"})
    with pytest.raises(ValueError, match="source"):
        records.bind_plan(path, recipe, raw, write_json)
    with pytest.raises(ValueError, match="source"):
        records.check_source(json.loads(original), raw)
    assert path.read_bytes() == original


def test_failed_rerun_never_leaves_a_completion_marker(tmp_path):
    done = tmp_path / "DONE.json"
    receipt = tmp_path / "receipt.json"
    write_json(done, {"receipt": "previous"})

    def fail_readback():
        assert not done.exists()
        write_json(receipt, {"receipt": "replaced"})
        raise ValueError("changed during final read")

    with pytest.raises(ValueError, match="final read"):
        records.publish_verified(done, fail_readback, write_json)
    assert not done.exists()
    records.publish_verified(done, lambda: {"receipt": "checked"}, write_json)
    assert json.loads(done.read_text()) == {"receipt": "checked"}
