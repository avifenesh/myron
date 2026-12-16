"""Exact span exclusions require a supported signal and matching sample bytes."""

import hashlib
import struct
from collections import deque

import numpy as np
import pytest

from myron.contracts import pcm_overlap as check
from myron.contracts.leak_guard import pcm16_from_normalized, pcm16_md5

RATE = 16_000


def signal(n, seed=1823):
    return np.random.default_rng(seed).integers(-32768, 32768, size=n, dtype=np.int16)


def marks(x):
    return check.pcm16_landmarks(x, sample_rate=RATE)


def shifts(left, right):
    return check.pcm16_overlap_offsets(left, right, sample_rate=RATE)


def reference(x):
    # A monotonic queue and explicit little-endian packing are independent
    # of the blocked NumPy extrema and raw byte handling under test.
    candidates = deque()
    result = {}
    for pos in range(len(x) - 7999):
        step = abs(int(x[pos + 4000]) - int(x[pos + 3999]))
        while candidates and candidates[-1][0] <= step:
            candidates.pop()
        candidates.append((step, pos))
        if pos < 8000:
            continue
        while candidates[0][1] < pos - 8000:
            candidates.popleft()
        peak, at = candidates[0]
        if peak and at not in result:
            raw = struct.pack("<8000h", *x[at : at + 8000])
            result[at] = hashlib.sha256(raw).digest()
    return tuple(result.items())


@pytest.mark.parametrize("n", [16000, 16001, 23999, 24000, 80006, 80007, 80008, 144018])
def test_every_position_and_digest_including_block_edges(n):
    x = signal(n)
    assert marks(x) == reference(x)


def test_latest_tie_signed_extremes_and_exact_boundary():
    x = np.full(RATE, 32767, np.int16)
    x[8101] = -32768
    assert marks(x) == reference(x)
    assert [p for p, _ in marks(x)] == [4102]
    x[:] = 0
    x[4000:12000] = -1
    assert [p for p, _ in marks(x)] == [8000]
    x[4000:] = 1
    assert [p for p, _ in marks(x)] == [0]


def test_crop_pad_join_and_repeated_locations_have_signed_offsets():
    x = signal(83071)
    y = signal(32533, 99)
    combined = np.concatenate((y, x, np.zeros(400, np.int16), x))
    assert pcm16_md5(x) != pcm16_md5(combined)
    assert shifts(x, combined) == (len(y), len(y) + len(x) + 400)
    assert shifts(combined, x) == (-len(y) - len(x) - 400, -len(y))
    assert shifts(y, combined) == (0,)
    assert shifts(x, x[40021:56021]) == (-40021,)
    assert shifts(x, np.pad(x, (5600, 24000))) == (5600,)
    assert shifts(x, x) == (0,)


def test_direct_comparison_keeps_byte_order_strides_and_original_samples():
    x = signal(54001)[::-2]
    original = x.copy()
    y = x.astype(">i2")
    z = pcm16_from_normalized(x.astype(np.float32) / 32768.0)
    x.flags.writeable = False
    assert marks(x) == marks(y) == marks(z) == reference(x)
    assert shifts(x, y) == (0,)
    assert np.array_equal(original, x)


def test_a_whole_second_is_sufficient_but_not_required():
    x = signal(16000)
    # A shared half-second span with aligned peaks, independent edges.
    y = x.copy()
    start = marks(x)[0][0]
    y[:start] = 0
    y[start + 8000 :] = 0
    assert marks(x) == marks(y)
    assert shifts(x, y) == (0,)


def test_exact_only_and_no_lone_digest_evidence(monkeypatch):
    x = signal(37013)
    y = signal(58004, 70)
    for z in (y, x[::-1], x // 2, np.bitwise_xor(x, 1)):
        assert shifts(x, z) == ()
    monkeypatch.setattr(check, "_digest", lambda *_: b"same" * 8)
    assert shifts(x, y) == ()
    assert shifts(x, np.pad(x, (456, 787))) == (456,)


@pytest.mark.parametrize(
    "reason,sample",
    [
        ("short", signal(15999)),
        ("inactive", np.zeros(RATE, np.int16)),
        ("inactive", np.full(81001, -1, np.int16)),
        ("inactive", np.r_[signal(3000), np.zeros(13000, np.int16)]),
        ("dense", np.resize(np.array([1, 2], np.int16), RATE + 128)),
    ],
)
def test_unsupported_is_distinct_from_no_matches(sample, reason):
    x = signal(RATE)
    for fn, args in [(marks, (sample,)), (shifts, (sample, x)), (shifts, (x, sample))]:
        with pytest.raises(check.UnsupportedPCMOverlap) as exc:
            fn(*args)
        assert exc.value.reason == reason


def test_exact_density_limit_and_pair_budget():
    wave = np.resize(np.array([32767, -32768], np.int16), RATE + 127)
    assert len(marks(wave)) == 128
    with pytest.raises(check.UnsupportedPCMOverlap) as exc:
        shifts(wave, wave)
    assert exc.value.reason == "budget"


@pytest.mark.parametrize("rate", [True, None, 8000, 16000.0, "16000", 48000])
def test_rate_required(rate):
    x = signal(16000)
    with pytest.raises(ValueError):
        check.pcm16_landmarks(x, sample_rate=rate)
    with pytest.raises(ValueError):
        check.pcm16_overlap_offsets(x, x, sample_rate=rate)
    with pytest.raises(TypeError):
        check.pcm16_landmarks(x)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([], np.int16),
        np.array(1, np.int16),
        [0, 1],
        np.zeros((16000, 1), np.int16),
        np.zeros((2, 16000), np.int16),
        np.ma.array(signal(RATE)),
        np.zeros(16000, dtype=bool),
        np.zeros(16000, np.uint16),
        np.zeros(16000, np.int32),
        np.zeros(16000, np.float32),
    ],
)
def test_malformed_or_wrong_units_are_invalid(bad):
    x = signal(RATE)
    for fn, args in [(marks, (bad,)), (shifts, (x, bad)), (shifts, (bad, x))]:
        with pytest.raises(ValueError) as exc:
            fn(*args)
        assert not isinstance(exc.value, check.UnsupportedPCMOverlap)
