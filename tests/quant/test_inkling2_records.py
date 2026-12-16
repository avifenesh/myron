"""Layer retirement and receipt generation must see exactly the same experts."""
import pytest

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
