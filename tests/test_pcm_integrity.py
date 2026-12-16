"""Exact sample identity at the boundary between decoded speech and PCM16."""

import hashlib
import struct

import numpy as np
import pytest

from myron.contracts import leak_guard as guard


def _reference(pcm):
    data = b"".join(struct.pack("<h", int(v)) for v in pcm.ravel(order="C"))
    return hashlib.md5(data).hexdigest()


def test_pcm_counts_and_endianness():
    original = np.array([[-32768, 32767], [0, 1], [-1, 42]], dtype=">i2")
    for pcm in (
        original,
        original.astype("<i2"),
        original.astype("i4"),
        np.asfortranarray(original),
    ):
        assert guard.pcm16_md5(pcm) == _reference(original)
    assert guard.pcm16_md5(original[::-1]) == _reference(original[::-1])
    counts = np.array([1, 2, 0, 32767], dtype=np.uint16)
    assert guard.pcm16_md5(counts) == _reference(counts)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([1 / 32768], dtype=np.float32),
        np.array([np.nan, np.inf]),
        np.array([1 + 2j]),
        np.array([True]),
        np.array([3], dtype=object),
        np.array([32768], dtype=np.int32),
        np.array([-32769], dtype=np.int64),
        np.array([65535], dtype=np.uint16),
        np.array([2**64 - 1], dtype=np.uint64),
        np.zeros((1, 2, 3), dtype=np.int16),
        np.zeros((1, 0), dtype=np.int16),
        np.zeros((0,), dtype=np.int16),
        np.array(5, dtype=np.int16),
        np.ma.array([1, 2], mask=[False, True], dtype=np.int16),
    ],
)
def test_invalid_registration_does_not_partially_ban(bad):
    audit = guard.LeakageGuard()
    with pytest.raises(ValueError):
        audit.register_held_out_audio(bad, "still_clean")
    assert audit.audit_rows([{"group_id": "still_clean"}]).passed
    invalid = audit.audit_rows([{"audio_id": "a"}], audio_lookup={"a": bad})
    assert not invalid.passed and invalid.invalid_audio_hashes == 1


def test_malformed_lookup_preserves_declared_hit():
    pcm = np.array([1734, -2222, 1], dtype=np.int16)
    normalized = pcm.astype(np.float32) / 32768
    audit = guard.LeakageGuard()
    audit.register_held_out_audio(pcm)
    row = {"audio_id": "s"}
    invalid = audit.audit_rows([row], audio_lookup={"s": normalized})
    assert not invalid.passed and invalid.invalid_audio_hashes == 1
    row["audio_md5"] = _reference(pcm)
    hit = audit.audit_rows([row], audio_lookup={"s": normalized})
    assert not hit.passed and hit.invalid_audio_hashes == hit.pcm_md5_hits == 1


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_explicit_decoding_recovers_every_sample_and_both_layouts(dtype):
    mono = np.arange(-32768, 32768, dtype=np.int16)
    stereo = np.stack((mono, np.roll(mono, 7)), axis=1)
    for x, first in [(mono, None), (stereo, False), (stereo, True)]:
        floats = (x.astype(np.float64) / 32768).astype(dtype)
        if first:
            floats = np.ascontiguousarray(floats.T)
        floats.flags.writeable = False
        out = guard.pcm16_from_normalized(floats, channels_first=first)
        assert out.dtype == np.int16 and out.flags.c_contiguous
        assert np.array_equal(out, x) and guard.pcm16_md5(out) == _reference(x)


@pytest.mark.parametrize(
    "invalid",
    [
        np.array([1.0]),
        np.array([np.nextafter(-1.0, -2.0)]),
        np.array([np.nextafter(1 / 32768, 1)]),
        np.array([np.nan]),
        np.array([-np.inf]),
        np.array([np.inf]),
        np.empty(0),
        np.array([0.5], dtype=np.float16),
        np.array([0], dtype=np.int16),
        np.ma.array([0.5], mask=[True]),
        np.zeros((2, 2, 1)),
    ],
)
def test_no_guessing_clipping_or_rounding(invalid):
    with pytest.raises(ValueError):
        guard.pcm16_from_normalized(invalid)


def test_requires_explicit_channel_axis_for_multichannel_floats():
    data = np.zeros((20, 2), dtype=np.float32)
    for choice in [None, 0, "true"]:
        with pytest.raises(ValueError):
            guard.pcm16_from_normalized(data, channels_first=choice)


def test_identical_clip_detected_and_equal_length_signals_separate():
    target = np.array([13, -2400, 38, 400], dtype="i2")
    other = np.array([-239, 817, -6, -300], dtype="i2")
    audit = guard.LeakageGuard()
    lookup = {
        "held": guard.pcm16_from_normalized(target / 32768),
        "other": guard.pcm16_from_normalized(other / 32768),
    }
    fit = {"role": "fit", "audio_id": "held"}
    dev = {"split": "dev", "pcm_md5": _reference(target)}
    mixed = audit.audit_rows([fit, dev], audio_lookup=lookup)
    assert not mixed.passed and mixed.pcm_md5_hits == 1
    audit.register_held_out_audio_md5(_reference(target))
    assert audit.audit_rows([fit], audio_lookup=lookup).pcm_md5_hits == 1
    assert audit.audit_rows([{"audio": "other"}], audio_lookup=lookup).passed
