"""Host-table digests used by --verify-updates."""

import hashlib

import pytest

torch = pytest.importorskip("torch")
from myron.recipes.qwen_style import verify  # noqa: E402


def _items():
    g = torch.Generator().manual_seed(0)
    return [
        ("steps", torch.arange(7)),
        ("table.0", torch.randint(-128, 127, (300, 17), generator=g, dtype=torch.int8)),
        ("table.1", torch.randn(40, 33, generator=g).to(torch.bfloat16)),
    ]


def test_v1_is_one_stream_over_headers_and_bytes():
    items = _items()
    expected = hashlib.sha256()
    for name, value in items:
        expected.update(f"{name}:{value.dtype}:{tuple(value.shape)}\n".encode())
        expected.update(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    assert verify._digest_v1(items) == (expected.hexdigest(), sum(v.numel() * v.element_size() for _, v in items))


@pytest.mark.parametrize("chunk", [64, 1000, 1 << 20])
def test_v2_does_not_depend_on_worker_count(chunk):
    items = _items()
    serial = verify._digest_v2(items, 1, chunk)
    assert verify._digest_v2(items, 6, chunk) == serial
    assert serial[0] != verify._digest_v1(items)[0]


def test_v2_detects_a_changed_byte_and_a_reshape():
    items = _items()
    before = verify._digest_v2(items, 4, 64)[0]
    changed = [(n, v.clone()) for n, v in items]
    changed[1][1][-1, -1] += 1
    assert verify._digest_v2(changed, 4, 64)[0] != before
    reshaped = [(n, v.reshape(-1) if n == "table.0" else v) for n, v in items]
    assert verify._digest_v2(reshaped, 4, 64)[0] != before


def test_v2_binds_the_chunk_size():
    items = _items()
    assert verify._digest_v2(items, 2, 64)[0] != verify._digest_v2(items, 2, 128)[0]


def test_trainable_tensor_is_rejected():
    with pytest.raises(ValueError, match="Trainable"):
        verify._digest_v2([("w", torch.nn.Parameter(torch.ones(3)))], 2, 64)
